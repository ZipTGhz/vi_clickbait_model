"""Fetch and verify the five-model runtime before loading model files."""

import csv
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

from filelock import FileLock


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_URL = (
    "https://github.com/ZipTGhz/vi_clickbait_model/releases/download/"
    "runtime-03b8f11/vi_clickbait_model-runtime-03b8f11.zip"
)
RUNTIME_SHA256 = "5164ceeec198e270008420e51366f44aaccd0084a130c463fb96e5491cd08047"
MANIFEST_SHA256 = "35cb8a4bb3b08e01f5f6ee9c12c3be1f4e0eda7888e0a76beaea397da58e089a"


def runtime_manifest(repo):
    manifest = (repo / "release/files.csv").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Manifest không khớp bản phát hành 03b8f11.")
    return [row for row in csv.DictReader(manifest.decode("utf-8").splitlines())
            if row["profile"] == "runtime"]


def checked_path(repo, name):
    path = repo / name
    if not path.resolve().is_relative_to(repo) or path.is_symlink():
        raise ValueError(f"Đường dẫn tài nguyên không hợp lệ: {name}")
    return path


def file_matches(path, expected):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def install_runtime(repo, archive, expected_sha):
    checksums = {
        row["path"]: row["sha256"]
        for row in runtime_manifest(repo) if row["distribution"] in {"review", "local"}
    }

    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError("SHA-256 của ZIP không khớp.")
        stream.seek(0)
        with ZipFile(stream) as bundle:
            names = bundle.namelist()
            if len(names) != len(checksums) or set(names) != set(checksums):
                raise ValueError("Danh sách tệp trong ZIP không khớp manifest runtime.")
            pending = {}
            for name, expected in checksums.items():
                data = bundle.read(name)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"SHA-256 không khớp manifest: {name}")
                path = checked_path(repo, name)
                if path.exists():
                    if not file_matches(path, expected):
                        raise ValueError(f"Đã có tệp khác nội dung: {name}")
                else:
                    pending[path] = data

    for path, data in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("xb")
        try:
            with stream:
                stream.write(data)
        except OSError:
            path.unlink(missing_ok=True)
            raise
    print(f"ZIP 03b8f11: {len(checksums)} tệp khớp SHA-256, đã cài {len(pending)} tệp.", flush=True)


def download_archive(url, destination):
    try:
        with urlopen(url, timeout=60) as response, destination.open("xb") as stream:
            if urlsplit(response.geturl()).scheme != "https":
                raise ValueError("URL ZIP phải dùng HTTPS.")
            shutil.copyfileobj(response, stream)
    except (URLError, TimeoutError) as exc:
        raise ValueError("Không tải được ZIP runtime. Kiểm tra URL phát hành và kết nối.") from exc


def ensure_runtime(repo=ROOT):
    state = checked_path(repo, "state")
    state.mkdir(exist_ok=True)
    with FileLock(checked_path(repo, "state/runtime.lock")):
        missing = []
        for row in runtime_manifest(repo):
            name, expected = row["path"], row["sha256"]
            path = checked_path(repo, name)
            if not path.exists():
                if row["distribution"] == "git":
                    raise FileNotFoundError(f"Checkout thiếu tệp Git: {name}")
                missing.append(name)
            elif expected and not file_matches(path, expected):
                raise ValueError(f"Tài nguyên có SHA-256 khác manifest: {name}. Kiểm tra tệp rồi chạy lại.")
        if missing:
            with TemporaryDirectory(prefix="runtime-", dir=state) as directory:
                archive = Path(directory) / "runtime.zip"
                print(f"Đang tải gói GitHub Release để bổ sung {len(missing)} tệp runtime...", flush=True)
                download_archive(RUNTIME_URL, archive)
                install_runtime(repo, archive, RUNTIME_SHA256)
