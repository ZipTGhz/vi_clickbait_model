"""Synthetic fixtures only. No application or dataset access."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from experiments import tfidf_vocab_sweep as rq
from experiments import tfidf_vocab_analysis as analysis


def fake(start):
    return pd.DataFrame([dict(id=str(i), group_id=str(i), label_id=i%2,
                              title_seg=f"title word{i%2} data{start}",
                              input_option_b=f"title word{i%2} lead data{start}",
                              **{k:i for k in rq.HC}) for i in range(start, start+20)])


class TfidfVocabularyTests(unittest.TestCase):
    def test_pareto_ties_and_inclusive_tolerance(self):
        data = pd.DataFrame([
            ["a", .8, .7, 3, 200, 1., 1],
            ["b", .8, .7, 3, 100, 2., 2],
            ["c", .795, .8, 4, 50, 1., 3],
            ["d", .78, .6, 4, 200, 2., 4],
        ], columns=["config", "macro_f1", "recall_clickbait", "fp", "dimensions",
                    "val_batch_ms_median", "registration_order"])
        table, groups = analysis.rank(data)
        self.assertEqual(table.config.tolist(), ["b", "a", "c", "d"])
        self.assertEqual(table.pareto.tolist(), [True, True, True, False])
        self.assertEqual(table.pareto_no_time.tolist(), [True, False, True, False])
        self.assertEqual([g["count"] for g in groups], [3, 3, 4])
        self.assertEqual(groups[0]["compact"], "c")
        self.assertEqual(groups[0]["recall"], "c")

    def test_bootstrap_and_pair_direction(self):
        frame = fake(0)
        frame["group_id"] = np.arange(len(frame))//2
        y = frame.label_id.to_numpy()
        out = analysis.bootstrap(frame, {"A": (y, y), "B": (1-y, 1-y)}, 20)
        np.testing.assert_allclose(out["A"] - out["B"], np.ones((20, 4)))
        pairs = list(analysis.comparisons())
        self.assertEqual(len(pairs), 120)
        for tag, count in [("baseline", 15), ("same_shared", 5), ("same_budget", 5)]:
            self.assertEqual(sum(tag in t for _, _, t in pairs), count)
        self.assertTrue(all(b == "10000/6000" for a,b,t in pairs if "baseline" in t))

    def test_grid_and_fixed_settings(self):
        self.assertEqual(len(set(rq.GRID)), 16)
        self.assertEqual(sum(b == 0 for a, b in rq.GRID), 11)
        for a, b in rq.GRID:
            self.assertIn((a, 0), rq.GRID)
            self.assertIn((a+b, 0), rq.GRID)
        self.assertEqual((rq.BASE, rq.ALPHA, rq.THRESHOLD, len(rq.HC)), ((10000, 6000), 1., .5, 12))
        lr = rq.logistic()
        self.assertEqual((lr.C, lr.class_weight, lr.random_state, lr.solver, lr.max_iter),
                         (1.5, "balanced", 42, "lbfgs", 1000))
        vec = rq.vectorizer(1000)
        self.assertEqual((vec.min_df, vec.ngram_range, vec.sublinear_tf), (2, (1, 2), True))

    def test_scope_and_saturation(self):
        train, val = fake(0), fake(20)
        enc, x = rq.build(train, 1000, 0)
        self.assertIsNone(enc.title)
        self.assertEqual(x.shape[1], len(enc.shared.vocabulary_)+12)
        other, bigger = rq.build(train, 2000, 0)
        self.assertEqual(enc.shared.vocabulary_, other.shared.vocabulary_)
        self.assertEqual((bigger != x).nnz, 0)
        dual, z = rq.build(train, 1000, 4)
        self.assertEqual(z.shape[1], x.shape[1]+4)
        dual.transform(val)
        self.assertNotIn("data20", dual.shared.vocabulary_)
        self.assertNotIn("data20", dual.title.vocabulary_)
        np.testing.assert_array_equal(dual.scaler.data_max_, [19]*12)
        with self.assertRaises(ValueError):
            rq.check_splits(train, val.assign(group_id="1"))
        with self.assertRaises(ValueError):
            rq.run_dir("../other")

    def test_predictions_independent_of_validation_labels(self):
        train, val = fake(0), fake(20)
        with patch.object(pd, "read_csv", side_effect=AssertionError("Unexpected read")):
            p, _, row = rq.measure(train, val, (1000, 0), True)
            q, _, _ = rq.measure(train, val.assign(label_id=1-val.label_id), (1000, 0), False)
        np.testing.assert_array_equal(p, q)
        self.assertEqual(row["val_rows"], len(val))
        self.assertGreater(row["bundle_bytes"], row["lr_bytes"])
        self.assertEqual(row["title_vocab"], 0)
        with self.assertRaises(ValueError):
            _, x = rq.build(train, *rq.BASE)
            rq.verify_reference(train, val, x, rq.Features().fit(train).transform(val), row)

    def test_metrics_and_csr_bytes(self):
        row, labels = rq.metrics([0, 0, 0, 1, 1], [.1, .2, .5, .6, .49])
        self.assertEqual(labels.tolist(), [0, 0, 1, 1, 0])
        self.assertEqual([row[k] for k in ("tn", "fp", "fn", "tp")], [2, 1, 1, 1])
        self.assertAlmostEqual(row["f2"], .5)
        self.assertAlmostEqual(row["fpr"], 1/3)
        x = rq.csr_matrix([[0., 0.], [1., 0.]])
        info = rq.matrix_info(x, "x")
        self.assertEqual(info["x_sparsity"], .75)
        self.assertEqual(info["x_csr_bytes"], x.data.nbytes+x.indptr.nbytes+x.indices.nbytes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
