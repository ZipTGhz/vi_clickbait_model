"""Release regressions without a network connection or writes to model caches."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from src import phobert_assets as pb
from src.web_presentation import build_seven_model_validation_html, validation_tables, validation_tables_display


class ReleaseAssetsTests(unittest.TestCase):
    def test_download_and_lookup_use_the_same_snapshot(self):
        with patch("huggingface_hub.hf_hub_download") as get:
            pb.download()
        self.assertEqual(len(pb.FILES), 5)
        self.assertEqual(get.call_args_list, [
            call(pb.CHECKPOINT, name, revision=pb.REVISION) for name in pb.FILES
        ])
        with patch("huggingface_hub.try_to_load_from_cache", return_value=None) as lookup:
            with self.assertRaises(FileNotFoundError):
                pb.verify()
            lookup.assert_called_once_with(pb.CHECKPOINT, "bpe.codes", revision=pb.REVISION)

    def test_corrupt_backbone_fails_even_at_correct_size(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "weights"
            expected = {"weights": (3, hashlib.sha256(b"abc").hexdigest())}
            with patch.object(pb, "FILES", expected), patch.object(pb, "cached_file", return_value=path):
                path.write_bytes(b"abc")
                pb.verify()
                for invalid in (b"abd", b"ab"):
                    path.write_bytes(invalid)
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        pb.verify()

    def test_research_assets_and_terminology(self):
        tables = list(validation_tables_display())
        self.assertEqual([len(frame) for _, frame, *_ in tables], [16, 77, 6])
        seven = build_seven_model_validation_html()
        self.assertEqual(seven.count("Đóng góp logit"), 1)
        self.assertEqual(seven.count("Chưa hỗ trợ"), 6)
        self.assertIn("Tổ hợp có trọng số", seven)
        self.assertIn("PhoBERT-base-v2 (giữ nguyên tham số) + LR", seven)
        self.assertIn("Giới hạn từ vựng (nhánh chung / nhánh tiêu đề)", next(validation_tables())[1].columns)
        for _, frame, _, note, _ in tables:
            self.assertNotRegex(note + frame.to_csv(index=False), r"(Dual|Single) TF-IDF")
