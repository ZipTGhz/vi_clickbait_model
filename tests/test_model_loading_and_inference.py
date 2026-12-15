"""Regression tests for the packaged LR, explicit model failures and API validation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import shutil
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.lr_runtime_benchmark import no_fit
from src.inference import ClickbaitInferenceEngine, ENSEMBLE, LR_NAME, LEGACY_LR, PHOBERT, SVM
from src.lr_bundle import BUNDLE_DIR, InvalidInput, ModelUnavailable, load_production


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with no_fit():
            cls.engine = ClickbaitInferenceEngine()

    def test_missing_and_corrupt_bundle_do_not_fit(self):
        with TemporaryDirectory() as tmp,no_fit():
            path = Path(tmp)
            with self.assertRaisesRegex(ModelUnavailable,"metadata"):
                load_production(path)
            shutil.copy2(BUNDLE_DIR/"metadata.json",path/"metadata.json")
            with self.assertRaisesRegex(ModelUnavailable,"production.joblib"):
                load_production(path)
            (path/"production.joblib").write_bytes(b"invalid")
            with self.assertRaisesRegex(ModelUnavailable,"SHA-256"):
                load_production(path)

    def test_overrides_boundary_missing_sapo_and_xai(self):
        e = self.engine
        title = "Quỹ quý? Hoà nhịp một tuần mới"
        lead = "Quỹ đã công bố báo cáo kết quả năm nay."
        for value in ("",None,"\u00a0\u2003","\u200b"):
            result = e.predict_single(title,value)
            self.assertEqual((result["input_mode"],result["effective_threshold"]),("masked",.53))
        article = e.predict_single(title,lead)
        self.assertEqual((article["input_mode"],article["effective_threshold"]),("full",.4))
        xai = article["xai"]
        contribution = sum(x["contribution"] for x in xai["positive"]+xai["negative"])
        self.assertAlmostEqual(contribution+xai["intercept"],xai["logit"],places=10)
        self.assertTrue(all(x["contribution"]>0 for x in xai["positive"]))
        self.assertTrue(all(x["contribution"]<0 for x in xai["negative"]))
        self.assertEqual({x["branch"] for x in xai["positive"]+xai["negative"]},
                         {"shared_tfidf","title_tfidf","hc"})
        score = article["score"]
        self.assertTrue(.2<=score<=.9,score)
        self.assertTrue(e.predict_single(title,lead,sensitivity=score)["is_clickbait"])
        self.assertFalse(e.predict_single(title,lead,sensitivity=np.nextafter(score,1.))["is_clickbait"])
        result, = e.predict_batch([{"id":"x","title":title,"lead_paragraph":lead}],sensitivity=.5)
        self.assertEqual((result["threshold_source"],result["effective_threshold"]),("explicit_override",.5))
        self.assertAlmostEqual(result["score"],score,places=12)

    def test_missing_or_corrupt_svm_and_ensemble_never_switch_models(self):
        with TemporaryDirectory() as tmp:
            e = ClickbaitInferenceEngine(results_dir=tmp)
            production = Mock(side_effect=AssertionError("Unexpected fallback"))
            e.production["lr"].predict_proba = production
            with self.assertRaisesRegex(ModelUnavailable,"thiếu checkpoint") as missing:
                e.predict_single("Quỹ quý?",model_choice=SVM)
            self.assertEqual(missing.exception.requested_model,SVM)
            with self.assertRaises(ModelUnavailable) as missing:
                e.predict_single("Quỹ quý?",model_choice=ENSEMBLE)
            self.assertEqual(missing.exception.requested_model,ENSEMBLE)
            (Path(tmp)/"best_ml_linear_svm.joblib").write_bytes(b"not the baseline")
            with self.assertRaisesRegex(ModelUnavailable,"SHA-256"):
                e.predict_single("Quỹ quý?",model_choice=SVM)
            production.assert_not_called()

    def test_phobert_missing_dependency_and_local_only(self):
        e = ClickbaitInferenceEngine()
        with patch.dict(sys.modules,{"transformers":None}):
            with self.assertRaisesRegex(ModelUnavailable,"ModuleNotFoundError"):
                e.predict_single("Tin mới",model_choice=PHOBERT)
        mock_tokenizer = Mock()
        mock_tokenizer.from_pretrained.side_effect = OSError("Missing local backbone")
        mock_model = Mock()
        transformers = SimpleNamespace(AutoTokenizer=mock_tokenizer, AutoModel=mock_model)
        with patch.dict(sys.modules, {"transformers": transformers}), patch("src.phobert_assets.verify") as verify:
            with self.assertRaisesRegex(ModelUnavailable,"Missing local backbone") as error:
                e.predict_single("Tin mới",model_choice=PHOBERT)
            self.assertEqual(error.exception.requested_model,PHOBERT)
        verify.assert_called_once_with()
        mock_tokenizer.from_pretrained.assert_called_once_with(
            "vinai/phobert-base-v2", revision="86cd7fd4c148980922ac11a2cf5e257f2ba639e1", local_files_only=True)
        mock_model.from_pretrained.assert_not_called()

    def test_input_validation_without_coercion(self):
        e = self.engine
        for title in (None,17,"\u2003","\u200b","x"*501):
            with self.subTest(title=repr(title)[:25]),self.assertRaises(InvalidInput):
                e.predict_single(title)
        for override in (float("nan"),float("inf"),True,"0.50",.19,.91):
            with self.subTest(override=override),self.assertRaises(InvalidInput):
                e.predict_single("Tin Việt Nam",sensitivity=override)
        for items in ([],[None],[{"title":"x","id":" "}],[{"title":1}]):
            with self.subTest(items=items),self.assertRaises(InvalidInput):
                e.predict_batch(items)

    def test_legacy_lr_has_separate_score_path_and_no_xai(self):
        legacy = self.engine.predict_single("Quỹ quý?",model_choice=LEGACY_LR)
        prod = self.engine.predict_single("Quỹ quý?")
        self.assertEqual(legacy["effective_model"],LEGACY_LR)
        self.assertEqual(legacy["preprocessing"]["title_clean"],"Qũy qúy?")
        self.assertEqual(prod["preprocessing"]["title_clean"],"Quỹ quý?")
        self.assertIsNone(legacy["xai"])
        self.assertEqual(legacy["trigger_words"],[])
        self.assertEqual(legacy["effective_threshold"],.53)


class ApiTests(unittest.TestCase):
    def test_route_validation_and_explicit_unavailability(self):
        from fastapi.testclient import TestClient
        with no_fit():
            import app
            with TestClient(app.app) as http:
                for value in (None,5,"\u00a0\u2000","", "a"*501):
                    status = http.post("/api/predict",json={"title":value}).status_code
                    self.assertEqual(status,422)
                for bad in (.91,.19,True,"0.5"):
                    self.assertEqual(http.post("/api/predict",json={"title":"x","sensitivity":bad}).status_code,422)
                self.assertEqual(http.post("/api/predict_batch",json={"items":[]}).status_code,422)
                invalid = http.post("/api/predict",json={"title":"Quỹ quý?","model_choice":"Unknown"})
                self.assertEqual(invalid.status_code,503)
                self.assertEqual(invalid.json()["requested_model"],"Unknown")
                self.assertIsNone(invalid.json()["effective_model"])
                with patch.object(app,"extract_article_from_url",return_value={
                    "title":"Quỹ quý?","lead_paragraph":"","source":"fixture","url":"https://example.invalid"
                }):
                    response = http.post("/api/analyze_url",json={"url":"https://example.invalid"}).json()
                self.assertEqual(response["preprocessing"]["title_clean"],"Quỹ quý?")
                self.assertEqual(response["effective_threshold"],.53)
                self.assertEqual(response["effective_model"],LR_NAME)


if __name__=="__main__":
    unittest.main(verbosity=2)
