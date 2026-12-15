"""Hồi quy bằng dữ liệu tổng hợp. Không nạp backbone hay fit mạng."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

import run_pipeline
from src import benchmark_val_selection as selection
from src import evaluate_xai_diagnostics as xai
from src import models_dl, models_ml, statistical_evaluation as stats
from src.preprocess import HANDCRAFTED_FEATURE_COLS
from src.research import (
    BOTH, LR, PB, ENSEMBLE, COMPONENTS, Fitted, check_splits,
    lock_selection, prediction_pair, read_selection, score,
)


def fixture(n=36):
    rows = []
    for g in range(n):
        for y in (0, 1):
            text = f"tin nhom{g} lop{y}"
            rows.append(dict(id=f"{g}-{y}", group_id=g, label_id=y, source=f"S{g%3}",
                             title=text, title_seg=text, input_option_a=text, input_option_b=text,
                             **{col: g for col in HANDCRAFTED_FEATURE_COLS}))
    return pd.DataFrame(rows)


def record(frame, name, scores):
    return dict(model=name, ids=frame.id.tolist(), y_true=frame.label_id.tolist(), threshold=.5,
                y_prob=scores, y_pred=(np.asarray(scores) >= .5).astype(int).tolist())


class SelectionTests(unittest.TestCase):
    def test_E01_tuning_never_opens_or_evaluates_test_and_final_requires_lock(self):
        frame = fixture()
        train, val, held = frame.iloc[:48], frame.iloc[48:60], frame.iloc[60:]
        key = f"{PB} ({BOTH})"
        p = Mock(return_value=np.tile([.52, .6], 6))
        fitted = {key: Fitted("probe", p, .6, {"C": .01}, 0.)}
        config = selection.configuration(fitted, 1., None)
        with TemporaryDirectory() as tmp:
            for final in (False, True):
                folder = Path(tmp) / str(final)
                opened = []

                def read(path):
                    opened.append(path.name)
                    if path.name == "test.csv":
                        self.assertTrue((folder / "selection.lock.json").is_file())
                        return held
                    return {"train.csv": train, "val.csv": val}[path.name]

                def tune(a, b, **kwargs):
                    self.assertIs(a, train)
                    self.assertIs(b, val)
                    self.assertEqual(opened, ["train.csv", "val.csv"])
                    return fitted, config, {}

                with (patch.object(pd, "read_csv", side_effect=read),
                      patch.object(stats, "run_validation_selection_benchmarks", side_effect=tune),
                      patch.object(run_pipeline, "evaluate_locked", wraps=stats.evaluate_locked) as evaluate,
                      patch.object(run_pipeline, "generate_eda_figures"),
                      patch.object(run_pipeline, "plot_evaluation_charts"),
                      patch.object(run_pipeline, "perform_error_analysis")):
                    digest = run_pipeline.run(Path(tmp), folder, final=final)
                self.assertEqual(evaluate.call_count, int(final))
                self.assertEqual(p.call_count, int(final))
                self.assertEqual(opened.count("test.csv"), int(final))
                self.assertEqual(read_selection(folder, digest), config)
                with self.assertRaises(FileExistsError):
                    lock_selection(folder, config)
                (folder / "selection.lock.json").write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "khóa"):
                    stats.evaluate_locked(fitted, digest, folder, held)
                self.assertEqual(p.call_count, int(final))

    def test_E01_E06_real_selector_uses_val_only_and_named_weights(self):
        df = fixture()
        train, val = df.iloc[:48], df.iloc[48:]
        scores = np.tile([.2, .8], len(val)//2)

        def predict(frame):
            self.assertEqual(frame.id.tolist(), val.id.tolist())
            self.assertNotIn("label_id", frame)
            return scores

        models = {k: Fitted("fixture", predict, .55, {"alpha": 1.}, 0.) for k in COMPONENTS}
        with (patch.object(selection, "FrozenEmbeddings"),
              patch.object(selection, "fit_ml", return_value={}),
              patch.object(selection, "fit_dl", return_value=models),
              patch.object(selection, "fit_probe", return_value={}),
              patch.object(selection, "validation_ablation", return_value={}),
              patch.object(selection, "select_best_title_alpha_on_val", return_value=(1., [])),
              patch.object(pd, "read_csv", side_effect=AssertionError("split I/O")),
              patch.object(stats, "evaluate_locked", side_effect=AssertionError("final"))):
            _, config, evidence = selection.run_validation_selection_benchmarks(train, val)
        weights = config["models"][ENSEMBLE]["weights"]
        self.assertEqual(set(weights), set(COMPONENTS))
        self.assertAlmostEqual(sum(weights.values()), 1.)
        for key, minimum in zip(COMPONENTS, (.1, .1, .05, .05)):
            self.assertGreaterEqual(weights[key], minimum)
        self.assertEqual(config["alpha"], 1.)
        self.assertEqual(config["models"][COMPONENTS[2]]["threshold"], .55)
        self.assertEqual(len(evidence["weights_grid"]), 1771)
        self.assertNotIn("test", json.dumps(evidence))

    def test_E02_grouped_calibration_and_fold_local_features(self):
        frame = fixture()
        train, val = frame.iloc[:48], frame.iloc[48:]
        features = models_ml.Features().fit(train)
        features.transform(val)
        for vec in (features.shared, features.title):
            self.assertNotIn("nhom25", vec.vocabulary_)
        self.assertTrue(np.all(features.scaler.data_max_ == 23))
        svm = models_ml.calibrated_svm(train, models_ml.Features()).fit(train, train.label_id)
        for (a, b), calibrated in zip(svm.cv, svm.calibrated_classifiers_, strict=True):
            check_splits(train.iloc[a], train.iloc[b], val)
            fitted = calibrated.estimator.steps[0][1]
            for group in train.iloc[b].group_id:
                self.assertNotIn(f"nhom{group}", fitted.shared.vocabulary_)
            self.assertTrue(np.all(fitted.scaler.data_max_ == train.iloc[a].group_id.max()))
        with self.assertRaisesRegex(ValueError, "group_id"):
            check_splits(train, val.assign(group_id=0))

    def test_E01_E02_E06_local_ml_and_mock_probe_lock_roundtrip(self):
        df = fixture()
        train, val, held = df.iloc[:48], df.iloc[48:60], df.iloc[60:]
        visits = []

        def embeddings(frame, mode):
            visits.append(frame.id.tolist())
            return np.ones((len(frame), 2))

        # Chỉ LR và SVM trên fixture. Thay backbone và đầu probe bằng đối tượng giả.
        head = Mock(C=.001)
        head.predict_proba.side_effect = lambda x: np.tile([.6, .4], (len(x), 1))
        with (TemporaryDirectory() as tmp,
              patch.object(selection, "FrozenEmbeddings", return_value=embeddings),
              patch("src.models_bert.LogisticRegression", return_value=head),
              patch.object(selection, "select_best_title_alpha_on_val", return_value=(1., []))):
            folder = Path(tmp) / "run"
            models, digest = stats.select_and_lock(train, val, folder, "loso")
            self.assertEqual(visits, [train.id.tolist(), val.id.tolist()])
            config = read_selection(folder, digest)
            self.assertEqual(config["models"][f"{PB} ({BOTH})"]["features"]["C"], .001)
            self.assertEqual(config["models"][f"{LR} ({BOTH})"]["features"]["alpha"], 1.)
            with self.assertRaisesRegex(ValueError, "Alpha"):
                selection.configuration(models, .5, None)
            rows, preds = stats.evaluate_locked(models, digest, folder, held)
            self.assertEqual(len(rows), 3)
            self.assertEqual(visits[-1], held.id.tolist())
            self.assertEqual(json.loads((folder / "predictions.json").read_text(encoding="utf-8")),
                             {"selection_sha256": digest, "predictions": preds})
            with self.assertRaises(FileExistsError):
                stats.evaluate_locked(models, digest, folder, held)
            self.assertEqual(len(visits), 3)

    def test_E02_outer_holdout_never_used_to_select_or_fit(self):
        df = fixture()
        df.loc[0, "source"] = "S1"  # Một nhóm xuất hiện ở hai nguồn.
        for method, count in (("cv", 5), ("loso", 3)):
            splits = list(stats.outer_splits(df, method))
            self.assertEqual(len(splits), count)
            expected = iter(splits)
            seen = []

            def tune(train, val, *, scope, output):
                name, development, held = next(expected)
                check_splits(train, val, held)
                self.assertEqual(set(train.id) | set(val.id), set(development.id))
                self.assertEqual(scope, method)
                self.assertIsNone(output)
                if scope == "loso":
                    self.assertNotIn(name, set(development.source))
                    self.assertEqual(set(held.source), {name})

                def predict(frame):
                    self.assertNotIn("label_id", frame)
                    self.assertEqual(frame.id.tolist(), held.id.tolist())
                    seen.extend(frame.id)
                    return np.full(len(frame), .55)

                model = {f"{LR} ({BOTH})": Fitted("mock", predict, .6, {}, 0.)}
                return model, selection.configuration(model, 1., None), {}

            with (TemporaryDirectory() as tmp,
                  patch.object(stats, "run_validation_selection_benchmarks", side_effect=tune)):
                rows = stats.nested_evaluation(df, method, Path(tmp))
            self.assertCountEqual(seen, df.id)
            self.assertTrue(all(row["metrics"][0]["threshold"] == .6 for row in rows))
            self.assertEqual(sum(r["n_purged"] for r in rows), 2 if method == "loso" else 0)

    def test_E02_E03_dl_vocab_scaler_and_selected_threshold_without_training(self):
        df = fixture()
        train, val = df.iloc[:48], df.iloc[48:]
        with (patch.object(models_dl, "BiLSTMClassifier"),
              patch.object(models_dl, "TextCNNClassifier"),
              patch.object(models_dl, "set_seed"),
              patch.object(models_dl, "fit_dl_model", side_effect=[(.6, 3, 0.), (.4, 5, 0.)]) as fit):
            models = models_dl.fit_dl(train, val, BOTH)
        for call in fit.call_args_list:
            train_set, val_set = [loader.dataset for loader in call.args[1:3]]
            self.assertEqual(len(train_set), len(train))
            self.assertTrue((val_set.input_ids[:, 1] == 1).all().item())
            self.assertGreater(val_set.hc_feats.min().item(), train_set.hc_feats.max().item())
        self.assertEqual([models[k].threshold for k in COMPONENTS[2:]], [.6, .4])
        self.assertEqual([models[k].settings["epoch"] for k in COMPONENTS[2:]], [3, 5])


class StatisticalTests(unittest.TestCase):
    def test_E03_asymmetric_matrix_above_default_and_tie(self):
        y = [0, 0, 0, 1, 1, 1, 1]
        row, pred = score(y, [.1, .51, .61, .6, .4, .7, .59], .6)
        self.assertEqual(pred.tolist(), [0, 0, 1, 1, 0, 1, 0])
        self.assertEqual(row["confusion_matrix"], [[2, 1], [2, 2]])
        self.assertAlmostEqual(row["accuracy"], 4/7)
        self.assertAlmostEqual(row["precision_clickbait"], 2/3)
        self.assertAlmostEqual(row["recall_clickbait"], .5)
        for key in ("f1_clickbait", "f1_non_clickbait", "macro_f1"):
            self.assertAlmostEqual(row[key], 4/7)
        with self.assertRaises(AssertionError), patch("src.research.compute_metrics", return_value=dict(row, accuracy=1.)):
            score(y, [.1, .51, .61, .6, .4, .7, .59], .6)

    def test_E04_E05_reject_invalid_pair_before_statistics(self):
        df = fixture(2)
        good = record(df, "LR", [.2, .8, .1, .9])
        ens = record(df, ENSEMBLE, [.6, .8, .1, .9])
        for bad in (dict(ids=list(reversed(ens["ids"]))), dict(ids=["a"]*4), dict(model="LR"),
                    dict(y_true=[1, 0, 1, 0]), dict(y_pred=[0]*4), dict(y_prob=[.6]),
                    dict(y_prob=[.6, .8, np.nan, .9]), dict(y_prob=[.6, .8, .1, 2.])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                stats._paired_bootstrap(df, {"LR": good, ENSEMBLE: ens | bad}, "LR", ENSEMBLE, 3)
        with self.assertRaisesRegex(ValueError, "Ensemble"):
            stats.run_statistical_evaluation(df, df, {"LR": good}, None)
        with self.assertRaisesRegex(ValueError, "Ensemble"):
            prediction_pair(df, None, ENSEMBLE)

    def test_E05_paired_bootstrap_matches_explicit_cluster_resampling(self):
        df = fixture(3).iloc[[0, 2, 1, 4, 3]].copy()
        scores = {"a": [.1, .8, .8, .7, .8], "b": [.7, .7, .6, .2, .3]}
        records = {k: record(df, k, v) for k, v in scores.items()}
        result = stats._paired_bootstrap(df, records, "a", "b", 40, 7)
        self.assertEqual(result, stats._paired_bootstrap(df, records, "a", "b", 40, 7))
        expected = []
        draws = np.random.default_rng(7).choice([0, 1, 2], size=(40, 3), replace=True)
        for draw, actual in zip(draws, stats.group_draws(df.group_id, 40, 7), strict=True):
            idx = np.concatenate([np.flatnonzero(df.group_id == group) for group in draw])
            np.testing.assert_array_equal(actual, idx)
            y = df.label_id.to_numpy()[idx]
            if len(set(y)) == 1:
                continue
            values = []
            for p in scores.values():
                prob = np.array(p)[idx]
                values.append(np.array([f1_score(y, prob >= .5, average="macro"),
                                        f1_score(y, prob >= .5), roc_auc_score(y, prob)]))
            expected.append(values[0]-values[1])
        self.assertEqual(result["n_valid"], len(expected))
        self.assertEqual(result["skipped_single_class"], 40-len(expected))
        expected_ci = np.percentile(expected, [2.5, 97.5], axis=0)
        for i, key in enumerate(("macro_f1", "f1_clickbait", "roc_auc")):
            np.testing.assert_allclose(result["first_minus_second"][key]["percentile_95"], expected_ci[:, i])

    def test_E09_existing_evidence_stops_before_io_or_engine(self):
        for name in ("xai_declickbait_human_eval_50.csv", "xai_declickbait_eval_summary.json"):
            with (TemporaryDirectory() as tmp, patch.object(xai, "ClickbaitInferenceEngine") as engine,
                  patch.object(xai.pd, "read_csv") as reader):
                target = Path(tmp) / name
                target.write_bytes(b"existing")
                with self.assertRaises(FileExistsError):
                    xai.run_xai_diagnostics(results_dir=tmp)
                self.assertEqual(target.read_bytes(), b"existing")
                reader.assert_not_called()
                engine.assert_not_called()

    def test_E09_auto_only_and_exclusive_create(self):
        df = pd.DataFrame([dict(id="a", title_clean="Ví dụ", lead_clean="", source="S",
                                category="C", label_id=1)])
        with (TemporaryDirectory() as tmp, patch.object(xai, "ClickbaitInferenceEngine") as engine,
              patch.object(xai.pd, "read_csv", return_value=df)):
            engine.return_value.predict_single.return_value = {"prob_clickbait": .6}
            summary = xai.run_xai_diagnostics(results_dir=tmp)
            self.assertEqual(summary["human_evaluation_status"], "PENDING_MANUAL_REVIEW")
            self.assertFalse(any("kappa" in k.lower() for k in summary))
            row = summary["examples_sample"][0]
            self.assertEqual([v for k, v in row.items() if k.startswith("annotator_")],
                             ["PENDING_MANUAL_REVIEW"] * 6)
        with (TemporaryDirectory() as tmp, patch.object(xai, "ClickbaitInferenceEngine") as engine,
              patch.object(xai.pd, "read_csv", return_value=df)):
            path = Path(tmp) / "xai_declickbait_human_eval_50.csv"

            def concurrent_write(**kwargs):
                path.write_bytes(b"existing")
                return {"prob_clickbait": .6}

            engine.return_value.predict_single.side_effect = concurrent_write
            with self.assertRaises(FileExistsError):
                xai.run_xai_diagnostics(results_dir=tmp)
            self.assertEqual(path.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main(verbosity=2)
