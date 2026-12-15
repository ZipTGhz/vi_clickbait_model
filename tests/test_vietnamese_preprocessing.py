"""Regression tests for the versioned Vietnamese preprocessing contract."""
import unittest
import unicodedata

import pandas as pd

from experiments.lr_preprocessing_comparison import prepare
from src.preprocess import (D04_PREPROCESSING as NEW, LEGACY_PREPROCESSING as OLD,
                            clean_lead_paragraph, clean_title, normalize_unicode_and_tone,
                            prepare_article_text)


class ToneTests(unittest.TestCase):
    def test_d04_all_five_endings_and_mixed_case_in_nfc_and_nfd(self):
        text = "quỳ, quý; quỷ/quỹ! quỵ? Quý, qUý, QUÝ."
        for form in ("NFC","NFD"):
            with self.subTest(form=form):
                source = unicodedata.normalize(form,text)
                self.assertEqual(normalize_unicode_and_tone(source),text)
                self.assertEqual(normalize_unicode_and_tone(source,version=OLD),
                                 "qùy, qúy; qủy/qũy! qụy? Qúy, qÚy, QUÝ.")

    def test_neighboring_rules_and_correct_vietnamese(self):
        for source,expected in (("hoà, khoẻ, thuỷ","hòa, khỏe, thủy"),
                                 ("già, giỏi, giếng, giúp, khuyến","già, giỏi, giếng, giúp, khuyến"),
                                 ("Viê\u0323t, trường, thủy, hòa, Quỳnh","Việt, trường, thủy, hòa, Quỳnh"),
                                 ("GIỮ, HÒA; Quà!","GIỮ, HÒA; Quà!"),("", "")):
            with self.subTest(source=source):
                self.assertEqual(normalize_unicode_and_tone(source),expected)
                self.assertEqual(normalize_unicode_and_tone(expected),expected)
        with self.assertRaises(ValueError):
            normalize_unicode_and_tone("quý",version="unknown")

    def test_cleaning_and_segmentation_idempotence_for_regression_examples(self):
        for prep in (OLD,NEW):
            raw_title = '  “Quỹ quý?”… - Tạp chí SaoStar'
            raw_lead = "TTO -  Quỵ   và  thuỷ!"
            once = prepare_article_text(raw_title,raw_lead,version=prep)
            self.assertEqual(prepare_article_text(*once[:2],version=prep),once)
            self.assertEqual(clean_title(raw_title,version=prep),once[0])
            self.assertEqual(clean_lead_paragraph(raw_lead,version=prep),once[1])
            self.assertEqual(clean_title(raw_title),clean_title(raw_title,version=OLD))

    def test_reconstruction_uses_shared_article_preparation(self):
        frame = pd.DataFrame([dict(id="x",group_id="g",label_id=1,title="Quỹ quý!",
                                   lead_paragraph="Thuỷ triều tại Quỳnh?")])
        for prep in (OLD,NEW):
            for empty in (False,True):
                with self.subTest(version=prep,empty=empty):
                    row = prepare(frame,prep,empty).iloc[0]
                    expected = prepare_article_text(frame.title[0], "" if empty else frame.lead_paragraph[0],
                                                    version=prep)
                    self.assertEqual(row.input_option_b,expected[4])
                    self.assertEqual(row.id,"x")
                    self.assertEqual(row.group_id,"g")
                    self.assertEqual(row.label_id,1)
                    self.assertEqual(row.lead_char_len,len(expected[1]))
                    self.assertEqual(row.has_exclamation,1)
                    if empty:
                        self.assertEqual(row.input_option_b,row.title_seg)
                        self.assertEqual(row.lead_word_count,0)


if __name__=="__main__":
    unittest.main(verbosity=2)
