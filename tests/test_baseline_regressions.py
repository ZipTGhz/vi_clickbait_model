"""Run with python -B -m tests.test_baseline_regressions from the repository root."""

import ast
import csv
import itertools
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from tempfile import TemporaryDirectory
from src.research import Fitted, lock_selection, prediction_pair
from src.benchmark_val_selection import configuration
from pydantic import ValidationError
from scipy.sparse import csr_matrix

from src import statistical_evaluation as statistics
from src.evaluate import compute_metrics
from src.inference import ClickbaitInferenceEngine, LEGACY_LR
from src.api_inputs import SinglePredictRequest, BatchPredictRequest
from src.lr_bundle import ModelUnavailable
from src.preprocess import normalize_unicode_and_tone


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs/results"
ENSEMBLE = "Hybrid Ensemble (Title + Lead)"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics_from_matrix(matrix):
    (tn, fp), (fn, tp) = matrix
    positive_f1 = 2 * tp / (2 * tp + fp + fn)
    negative_f1 = 2 * tn / (2 * tn + fp + fn)
    return {
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "precision_clickbait": tp / (tp + fp) if tp + fp else 0,
        "recall_clickbait": tp / (tp + fn),
        "f1_clickbait": positive_f1,
        "f1_non_clickbait": negative_f1,
        "macro_f1": (positive_f1 + negative_f1) / 2,
    }


def source_tree(path):
    return ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


def execute_statements(path, statements, namespace):
    # Execute selected definitions or decisions without running the entry point.
    tree = ast.Module(body=statements, type_ignores=[])
    exec(compile(tree, str(path), "exec"), namespace)


class KnownBug(AssertionError):
    """An exact, documented reproduction of a baseline defect."""


class EvidenceResult(unittest.TextTestResult):
    def addExpectedFailure(self, test, err):
        # unittest normally accepts any exception under expectedFailure.
        if isinstance(err[1], KnownBug):
            super().addExpectedFailure(test, err)
            if self.showAll:
                self.stream.writeln(f"    {err[1]}")
        else:
            self.addError(test, err)


class DatasetTests(unittest.TestCase):
    def test_frozen_split_identity_groups_labels_and_union(self):
        directory = ROOT / "data/processed"
        split_names = ("train", "val", "test")
        data = {name: csv_rows(directory / f"{name}.csv") for name in split_names}
        expected = {
            "train": (2364, 2287, 1631, 733),
            "val": (505, 490, 348, 157),
            "test": (506, 491, 348, 158),
        }
        combined = []
        for name, rows in data.items():
            with self.subTest(split=name):
                counts = Counter(row["label_id"] for row in rows)
                groups = {row["group_id"] for row in rows}
                self.assertEqual((len(rows), len(groups), counts["0"], counts["1"]), expected[name])
                self.assertEqual(len({row["id"] for row in rows}), len(rows))
                for row in rows:
                    self.assertEqual(row["label_id"], {"clickbait": "1", "non-clickbait": "0"}[row["label"]])
                combined.extend(rows)
        for first, second in itertools.combinations(split_names, 2):
            for key in ("id", "url", "group_id", "title_norm"):
                with self.subTest(first=first, second=second, key=key):
                    a = {row[key] for row in data[first]}
                    b = {row[key] for row in data[second]}
                    self.assertFalse(a & b)
        sort_key = lambda row: row["id"]
        self.assertEqual(sorted(combined, key=sort_key), sorted(csv_rows(directory / "full_processed.csv"), key=sort_key))


class MetricTests(unittest.TestCase):
    def test_compute_metrics_asymmetric_manual_fixture(self):
        truth = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        predicted = np.array([0, 0, 0, 1, 0, 0, 1, 1])
        scores = np.where(predicted, 0.75, 0.25)
        computed = compute_metrics(truth, predicted, scores, "test", "fixture", "fixture")
        self.assertEqual(computed["confusion_matrix"], [[3, 1], [2, 2]])
        for key, expected in {
            "accuracy": 5 / 8,
            "precision_clickbait": 2 / 3,
            "recall_clickbait": 1 / 2,
            "f1_clickbait": 4 / 7,
            "f1_non_clickbait": 2 / 3,
            "macro_f1": (4 / 7 + 2 / 3) / 2,
        }.items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(computed[key], expected)

    def test_main_historical_model_table_consistency(self):
        records = json.loads((RESULTS / "all_metrics.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(len(records), 14)
        for record in records:
            with self.subTest(model=record["model"], input_type=record["input_type"]):
                matrix = record["confusion_matrix"]
                self.assertEqual([sum(row) for row in matrix], [348, 158])
                for key, value in metrics_from_matrix(matrix).items():
                    self.assertAlmostEqual(record[key], value)

    def test_threshold_boundary_is_inclusive(self):
        truth = np.array([0, 1, 1, 0])
        probabilities = np.array([0.49, 0.50, 0.51, 0.40])
        low = statistics._eval_binary(truth, probabilities, 0.50)
        high = statistics._eval_binary(truth, probabilities, 0.51)
        self.assertEqual(low["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertEqual(high["confusion_matrix"], [[2, 0], [1, 1]])

    def test_E03_characterize_frozen_historical_fold_mismatches(self):
        saved = json.loads((RESULTS / "statistical_tests.json").read_text(encoding="utf-8-sig"))
        inconsistent = {}
        for record in saved["cv_5fold_grouped"]:
            for fold, values in enumerate(record["folds"], 1):
                expected = metrics_from_matrix(values["confusion_matrix"])
                if any(abs(values[key] - value) > 1e-9 for key, value in expected.items()):
                    inconsistent.setdefault(record["model"], []).append(fold)
        self.assertEqual(inconsistent, {
            "BiLSTM (Title + Lead)": [1, 2, 3, 4, 5],
            "TextCNN (Title + Lead)": [1, 3, 4, 5],
        })

    def test_E03_cv_metrics_use_one_threshold(self):
        frame = pd.DataFrame(dict(id=["a", "b"], group_id=[1, 2], label_id=[0, 1]))
        for name in ("BiLSTM", "TextCNN"):
            with self.subTest(model=name), TemporaryDirectory() as tmp:
                key = f"{name} (Title + Lead)"
                models = {key: Fitted("DL", lambda _: np.array([.52, .60]), .60, {}, 0.)}
                digest = lock_selection(Path(tmp), configuration(models, 1., None))
                [row], preds = statistics.evaluate_locked(models, digest, Path(tmp), frame)
                self.assertEqual(preds[key]["y_pred"], [0, 1])
                self.assertEqual(row["threshold"], .60)
                self.assertEqual(row["confusion_matrix"], [[1, 0], [0, 1]])
                for metric, expected in metrics_from_matrix(row["confusion_matrix"]).items():
                    self.assertAlmostEqual(row[metric], expected)


class EnsembleTests(unittest.TestCase):
    def select_ensemble(self, predictions, lr_scores):
        frame = pd.DataFrame(dict(id=["a", "b"], label_id=[0, 1], group_id=[1, 2]))
        data = {"LR": dict(model="LR", ids=["a", "b"], y_true=[0, 1], threshold=.5,
                           y_prob=lr_scores, y_pred=[1, 0])}
        if predictions:
            data[ENSEMBLE] = dict(model=ENSEMBLE, ids=["a", "b"], y_true=[0, 1],
                                  threshold=.5, **predictions[ENSEMBLE])
        return prediction_pair(frame, data, ENSEMBLE)

    def test_present_ensemble_uses_its_own_predictions(self):
        expected_scores = np.array([0.2, 0.8])
        expected_labels = np.array([0, 1])
        predictions = {ENSEMBLE: {"y_prob": expected_scores, "y_pred": expected_labels}}
        actual_scores, actual_labels = self.select_ensemble(predictions, np.array([0.9, 0.1]))
        np.testing.assert_array_equal(actual_scores, expected_scores)
        np.testing.assert_array_equal(actual_labels, expected_labels)

    def test_E04_missing_ensemble_does_not_substitute_lr(self):
        with self.assertRaisesRegex(ValueError, "Ensemble"):
            self.select_ensemble(None, np.array([.9, .1]))


class InputTests(unittest.TestCase):
    single_request = SinglePredictRequest
    batch_request = BatchPredictRequest

    def test_api_schema_rejects_missing_long_or_wrong_type_title_and_invalid_threshold(self):
        for data, field in (
            ({}, "title"),
            ({"title": "a" * 501}, "title"),
            ({"title": 123}, "title"),
            ({"title": "Tin hom nay", "sensitivity": 0.91}, "sensitivity"),
        ):
            with self.subTest(field=field, keys=list(data)):
                with self.assertRaises(ValidationError) as error:
                    self.single_request.model_validate(data)
                self.assertEqual(error.exception.errors()[0]["loc"], (field,))
        with self.assertRaises(ValidationError) as error:
            self.batch_request.model_validate({"items": [{"id": "x", "title": "a" * 501}]})
        self.assertEqual(error.exception.errors()[0]["loc"], ("items", 0, "title"))

    def test_G02_api_rejects_whitespace_only_title(self):
        for value in ("  \t ", "\u00a0\u2003", ""):
            with self.subTest(value=value), self.assertRaises(ValidationError) as error:
                self.single_request.model_validate({"title":value})
            self.assertEqual(error.exception.errors()[0]["loc"],("title",))

    def test_normalization_converts_legacy_tone_and_nfc(self):
        self.assertEqual(normalize_unicode_and_tone("thuỷ"), "thủy")
        self.assertEqual(normalize_unicode_and_tone("Viê\u0323t"), "Việt")

    def test_D04_preserve_vietnamese_qu(self):
        observed = normalize_unicode_and_tone("quỹ, quý, quỵ và thuỷ")
        self.assertEqual(observed, "quỹ, quý, quỵ và thủy")


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.engine = ClickbaitInferenceEngine.__new__(ClickbaitInferenceEngine)
        self.engine.metadata = dict(preprocessing="d04-v2",model_version="fixture",
                                    legacy_lr_version="legacy-fixture",hc_order=[],
                                    threshold_policy={"name":"Balanced","full":.4,"masked":.53})
        self.engine.production = {"lr":Mock()}
        self.engine.production["lr"].predict_proba.return_value = np.array([[.5,.5]])
        self.engine._legacy_scores = Mock()

    def test_lr_inference_threshold_and_no_backbone(self):
        with (patch("src.inference.matrix",return_value=csr_matrix([[1.]])),
              patch("src.inference.contributions",return_value={"positive":[]})):
            self.assertEqual(self.engine.predict_single("Tiêu đề mẫu",sensitivity=.5)["label"],"clickbait")
            self.assertEqual(self.engine.predict_single("Tiêu đề mẫu",sensitivity=.51)["label"],"non-clickbait")
        self.engine._legacy_scores.assert_not_called()

    def test_D04_historical_single_and_production_batch_use_respective_text(self):
        self.engine._legacy_scores.return_value = np.array([.5])
        with (patch("src.preprocess.segment_vietnamese",side_effect=lambda text:text),
              patch("src.inference.matrix",return_value=csr_matrix([[1.]])) as matrix,
              patch("src.inference.contributions",return_value={"positive":[]})):
            result = self.engine.predict_single("Quỹ quý?",model_choice=LEGACY_LR)
            self.assertEqual(result["preprocessing"]["title_seg"],"Qũy qúy?")
            self.assertIsNone(result["xai"])
            result, = self.engine.predict_batch([{"title":"Quỹ quý?"}])
            self.assertEqual(result["preprocessing"]["title_seg"],"Quỹ quý?")
            self.assertEqual(matrix.call_args.args[1].input_option_b.tolist(),["Quỹ quý?"])

    def test_I03_missing_svm_does_not_claim_to_have_run_svm(self):
        svm = "TF-IDF + Linear SVM"
        self.engine._load_cached = Mock(side_effect=ModelUnavailable(svm,"thiếu checkpoint"))
        self.engine._legacy_scores = ClickbaitInferenceEngine._legacy_scores.__get__(self.engine)
        with self.assertRaisesRegex(ModelUnavailable,"thiếu checkpoint") as error:
            self.engine.predict_single("Tin hợp lệ",model_choice=svm)
        self.assertEqual(error.exception.requested_model,svm)
        self.engine.production["lr"].predict_proba.assert_not_called()


if __name__ == "__main__":
    sys.stderr.reconfigure(encoding="utf-8")
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2, resultclass=EvidenceResult))
