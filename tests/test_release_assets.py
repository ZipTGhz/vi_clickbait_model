"""Release regressions without a network connection or writes to model caches."""
import hashlib
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch
from zipfile import ZipFile

from release import install
from src import phobert_assets as pb
from src.web_presentation import build_five_model_validation_html, validation_tables, validation_tables_display


class ReleaseAssetsTests(unittest.TestCase):
    def test_runtime_bootstrap_downloads_only_when_missing_and_rejects_changes(self):
        with TemporaryDirectory() as folder:
            repo = Path(folder)
            (repo / "release").mkdir()
            data = b"locked model"
            sha = hashlib.sha256(data).hexdigest()
            manifest = f"path,profile,distribution,sha256\nmodel.bin,runtime,local,{sha}\n".encode()
            (repo / "release/files.csv").write_bytes(manifest)
            asset = repo / "fixture.zip"
            with ZipFile(asset, "w") as bundle:
                bundle.writestr("model.bin", data)
            with (patch.object(install, "MANIFEST_SHA256", hashlib.sha256(manifest).hexdigest()),
                  patch.object(install, "RUNTIME_SHA256", hashlib.sha256(asset.read_bytes()).hexdigest()),
                  patch.object(install, "download_archive", side_effect=lambda _, path: copyfile(asset, path)) as download):
                install.ensure_runtime(repo)
                install.ensure_runtime(repo)
                download.assert_called_once()
                model = repo / "model.bin"
                self.assertEqual(model.read_bytes(), data)
                model.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    install.ensure_runtime(repo)
                self.assertEqual(model.read_bytes(), b"bad")
                download.assert_called_once()

    def test_phobert_bootstrap_downloads_only_missing_files_with_authentication(self):
        with TemporaryDirectory() as folder:
            data = b"model"
            files = dict.fromkeys(("cached", "missing"), (len(data), hashlib.sha256(data).hexdigest()))
            paths = {name: Path(folder) / name for name in files}
            paths["cached"].write_bytes(data)
            with (patch.object(pb, "FILES", files), patch.object(pb, "cached_file", side_effect=paths.__getitem__),
                  patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
                  patch("huggingface_hub.get_token", return_value=None) as token,
                  patch.object(pb.sys.stdin, "isatty", return_value=False),
                  patch.object(pb, "download", side_effect=lambda names, **_: paths[names[0]].write_bytes(data)) as download):
                with self.assertRaisesRegex(RuntimeError, "HF_TOKEN"):
                    pb.ensure_available()
                download.assert_not_called()
                token.return_value = "test-token"
                pb.ensure_available()
                pb.ensure_available()
                download.assert_called_once_with(["missing"], token=True)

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
        five = build_five_model_validation_html()
        self.assertEqual(five.count("Đóng góp logit"), 1)
        self.assertEqual(five.count("Chưa hỗ trợ"), 4)
        self.assertIn("Logistic Regression", five)
        self.assertIn("PhoBERT-base-v2 (giữ nguyên tham số) + LR", five)
        self.assertIn("Giới hạn từ vựng (nhánh chung / nhánh tiêu đề)", next(validation_tables())[1].columns)
        for _, frame, _, note, _ in tables:
            self.assertNotRegex(note + frame.to_csv(index=False), r"(Dual|Single) TF-IDF")
