"""Only synthetic inputs, no model downloads."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import feature_ablation as b
from experiments.feature_ablation_analysis import select, operating
from experiments.feature_ablation_stability import draws_for_points
from src.statistical_evaluation import group_draws, _statistics
from tests.test_tfidf_vocab_sweep import fake


class AblationTests(unittest.TestCase):
    def test_paired_group_intervals_match_group_resampling_with_tied_scores(self):
        y = np.array([0,1,0,1,0])
        groups = [0,1,1,2,2]
        p = np.array([.4,.4,.6,.7,.6])
        a, c = ("A","full",.5), ("C","masked",.6)
        scores = {a[:2]:p, c[:2]:1-p}
        draws, valid = draws_for_points(groups, y, scores, [a,c], 300, 42)
        self.assertLess(valid, 300)
        for point in (a,c):
            expected = []
            for ix in group_draws(groups, 300, 42):
                if len(set(y[ix])) < 2:
                    continue
                prob = scores[point[:2]][ix]
                labels = (prob >= point[2]).astype(int)
                macro, f1, auc = _statistics(y[ix], prob, labels)
                expected.append([macro, labels[y[ix]==1].mean(), labels[y[ix]==0].sum(), f1, auc])
            np.testing.assert_allclose(draws[point], expected, atol=1e-14)

    def test_threshold_boundaries_and_ties(self):
        stats = operating(np.array([0,0,1,1]), np.array([0.,.49,.5,1.]), .5)
        self.assertEqual([stats[k] for k in ("tn","tp","fp","fn")], [2,2,0,0])
        grid = pd.DataFrame([
            ["A",.51,.8,53,300,0], ["A",.50,.8,53,300,0], ["A",.49,.9,54,300,0],
            ["B",.3,.8,53,100,1], ["C",.6,.8,52,500,2], ["D",.6,.7,51,500,3],
            ["E",.1,.8,53,100,4],
        ], columns=["model","threshold","recall","fp","dimensions","order"]).assign(mode="full")
        strict = select(grid, 53)
        self.assertEqual(strict.model.tolist(), ["C","B","E","A","D"])
        self.assertEqual(strict[strict.model=="A"].threshold.item(), .51)
        self.assertEqual(select(grid, 70).iloc[0].model, "A")

    def test_mask_rebuilds_inference_inputs_without_mutation(self):
        df = pd.DataFrame({"id": ["x", "y"], "title": ["Tin gì?", "Hà Nội hôm nay"],
                           "lead_paragraph": ["lead"]*2, "input_option_b": ["old [SEP] lead"]*2,
                           "lead_word_count": [1]*2, "lead_char_len": [4]*2})
        out = b.masked(df)
        self.assertEqual(df.lead_char_len.tolist(), [4, 4])
        self.assertTrue((out[b.REMOVE["nolead"]] == 0).all().all())
        self.assertTrue(out.lead_clean.eq("").all())
        self.assertTrue(out.lead_seg.eq("").all())
        self.assertEqual(out.has_question.tolist(), [1, 0])
        self.assertEqual(out.input_option_b.tolist(), [b.segment_vietnamese(b.clean_title(t)) for t in df.title])
        self.assertEqual(out.input_option_b.tolist(), out.input_option_a.tolist())

    def test_isolation_hc_and_fit_scope(self):
        specs = b.candidates()
        self.assertEqual(len(specs), 39)
        tr, va = fake(0), fake(20)
        for frame in (tr, va):
            frame["input_option_a"] = frame.title_seg
        for name, count in (("H",12), ("H-nolead",10), ("H-none",0), ("H-nopunct",8), ("T",10)):
            enc, lr, info = b.fit(tr, specs[name])
            self.assertEqual(info["n_hc"], count)
            self.assertEqual(hasattr(enc, "scaler"), bool(count))
            if count:
                self.assertTrue((enc.scaler.data_max_ == 19).all())
            if name == "T":
                self.assertIsNone(enc.title)
                self.assertEqual(enc.column, "input_option_a")
            with patch.object(pd, "read_csv", side_effect=AssertionError):
                a, _, _, _ = b.evaluate(enc, lr, va)
                other, _, _, _ = b.evaluate(enc, lr, va.assign(label_id=1-va.label_id))
            np.testing.assert_array_equal(a, other)
            self.assertNotIn("data20", enc.shared.vocabulary_)
        for name, gram, df in (("R-uni",1,2), ("R-df1",2,1), ("R-df3",2,3), ("R-df5",2,5)):
            enc, _, _ = b.fit(tr, specs[name])
            for v in (enc.shared, enc.title):
                self.assertEqual((v.ngram_range, v.min_df), ((1,gram),df))

    def test_combine_one_variant_and_ties(self):
        specs = b.candidates()
        rows = {k:dict(macro_f1=.8, recall_clickbait=.7, fp=2, dimensions=100) for k in specs}
        self.assertEqual(b.combine("M", specs, rows)[0], specs["M"])
        rows["M-uni"]["macro_f1"] = .81
        rows["M-df3"]["recall_clickbait"] = .71
        rows["M-none"]["dimensions"] = 90
        self.assertEqual(b.combine("M", specs, rows)[0], b.Spec(5000,2000,1,3,"none"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
