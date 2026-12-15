import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from experiments.lr_runtime_benchmark import no_fit
from src.inference import ClickbaitInferenceEngine, SVM, VALIDATION_THRESHOLDS
from src.web_presentation import build_verdict_card_html


class MultiModelRoutes(unittest.TestCase):
    def test_catalog_and_route_parity_with_missing_sapo_and_override(self):
        with no_fit():
            import app

            engine = ClickbaitInferenceEngine()
            with patch.object(app, "ENGINE", engine), TestClient(app.app) as http:
                before = http.get("/api/health").json()
                self.assertEqual(before["default_model_id"], "logistic-regression")
                self.assertEqual(before["models_loaded"], [before["default_model"]])
                self.assertEqual([m["id"] for m in before["models"]], [
                    "logistic-regression", "linear-svm", "bilstm", "textcnn", "phobert-base-v2"])
                for old_id in ("lr-h-legacy", "ensemble-4"):
                    rejected = http.post("/api/predict", json={"title":"Tin mới", "model_choice":old_id})
                    self.assertEqual(rejected.status_code, 422)
                self.assertFalse(engine.assets)
                for lead, override, expected in [("", None, .39), ("", .43, .43), ("Có sapo.", None, .29)]:
                    article = dict(title="Tin mới trong ngày", lead_paragraph=lead)
                    body = dict(model_choice="linear-svm", sensitivity=override)
                    single = http.post("/api/predict", json={**body, **article}).json()
                    batch = http.post("/api/predict_batch", json={**body, "items":[{"id":"a", **article}]}).json()
                    with patch.object(app, "extract_article_from_url", return_value={
                        **article, "url":"https://example.invalid/sample", "source":"fixture"
                    }):
                        url = http.post("/api/analyze_url", json={**body, "url":"https://example.invalid/sample"}).json()
                    for result in (batch["results"][0], url):
                        for key in ("score", "label", "effective_threshold", "model_id", "preprocessing_version"):
                            self.assertEqual(result[key], single[key])
                    self.assertEqual(single["effective_model"], SVM)
                    self.assertEqual(single["effective_threshold"], expected)
                    self.assertIsNone(single["xai"])
                    self.assertEqual(single["threshold_policy_reference"],"multi-model-threshold-20261214")
                with patch.dict(VALIDATION_THRESHOLDS["policies"],clear=True):
                    unverified = engine.predict_single("Tin mới trong ngày", model_choice=SVM)
                    self.assertIsNone(unverified["is_clickbait"])
                    self.assertIn("Chưa xác minh ngưỡng", build_verdict_card_html(unverified))
                self.assertIn(SVM, http.get("/api/health").json()["models_loaded"])

    def test_dual_policy_selects_preprocessed_mode_and_preserves_scores(self):
        import app

        title = "Tin mới trong ngày"
        leads = ("Ban tổ chức công bố lịch tiếp nhận.", "   ")
        items = [{"id":str(index),"title":title,"lead_paragraph":lead} for index,lead in enumerate(leads)]
        with no_fit(), TestClient(app.app) as http:
            batch = lambda body: http.post("/api/predict_batch", json={"items":items,**body}).json()["results"]
            initial = batch({})
            for policy, expected in [({"thresholds":{"full":.31,"masked":.72}}, [.31,.72]),
                                     ({"thresholds":{"masked":.72}}, [.40,.72]),
                                     ({"sensitivity":.47}, [.47,.47])]:
                rows = batch(policy)
                self.assertEqual([r["input_mode"] for r in rows],["full","masked"])
                self.assertEqual([r["effective_threshold"] for r in rows],expected)
                for item,base,row in zip(items,initial,rows,strict=True):
                    single = http.post("/api/predict",json={**item,**policy}).json()
                    with patch.object(app,"extract_article_from_url",return_value={
                        **item,"url":"https://example.invalid/article","source":"fixture"
                    }):
                        url = http.post("/api/analyze_url",json={"url":"https://example.invalid/article",**policy}).json()
                    for result in (row,single,url):
                        self.assertEqual(result["effective_threshold"],row["effective_threshold"])
                        self.assertEqual(result["score"],base["score"])
                        self.assertEqual(result["xai"],base["xai"])
                        self.assertEqual(result["is_clickbait"],base["score"] >= row["effective_threshold"])
            for bad in [{"sensitivity":.5,"thresholds":{"masked":.6}},{"thresholds":{"masked":"0.6"}},
                        {"thresholds":{"full":True}},{"thresholds":{"masked":.91}},{"thresholds":{"extra":.3}}]:
                self.assertEqual(http.post("/api/predict",json={"title":title,**bad}).status_code,422)

    def test_catalog_missing_checkpoint_and_explicit_503(self):
        import app

        with TemporaryDirectory() as directory, no_fit():
            engine = ClickbaitInferenceEngine(results_dir=directory)
            with patch.object(app, "ENGINE", engine), TestClient(app.app) as http:
                models = {model["id"]: model for model in http.get("/api/health").json()["models"]}
                self.assertEqual(models["linear-svm"]["status"], "unavailable")
                self.assertIn("best_ml_linear_svm.joblib", models["linear-svm"]["unavailable_reason"])
                response = http.post("/api/predict_batch", json={"model_choice":"linear-svm",
                    "items":[{"id":"a", "title":"Tin mới trong ngày"}]})
                self.assertEqual(response.status_code, 503)
                self.assertIsNone(response.json()["effective_model"])
                self.assertFalse(engine.assets)
