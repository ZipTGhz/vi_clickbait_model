"""Prepare and verify the pinned PhoBERT snapshot before offline inference."""
import argparse
import hashlib
from pathlib import Path
import sys

CHECKPOINT = "vinai/phobert-base-v2"
REVISION = "86cd7fd4c148980922ac11a2cf5e257f2ba639e1"
FILES = {
    "bpe.codes": (1135173, "9dfe53fb8abbddd3387da99641c36e00bee757a3679aad9cf0a7cdc4b30f6ef8"),
    "config.json": (678, "26d21a304fdea8fada88e7c6b7c7fef15c902c690bfb0fa47f60bdb61c68307a"),
    "pytorch_model.bin": (540322347, "7ba09eb4c244a5b3a49ad76d52d129ac085b61f5c6287de7f99508b02be589f9"),
    "tokenizer.json": (3132320, "70ca5afd1c45f0481a73372cc1c2b6dae7acf2f15931ba3c81e2ac044ffe63ef"),
    "vocab.txt": (895321, "dffd7543c401fb6567253ae7c3313004532c33d062525250049c616544bad777"),
}


def cached_file(name):
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(CHECKPOINT, name, revision=REVISION)
    return Path(path) if isinstance(path, str) else None


def _check_cache_directory():
    # A relative directory with the model ID would shadow the verified Hub cache.
    if Path(CHECKPOINT).exists():
        raise ValueError("Thư mục trùng tên checkpoint. Chỉ dùng cache Hugging Face đã xác minh.")


def _verify_file(name):
    size, sha = FILES[name]
    path = cached_file(name)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Thiếu {name} tại revision {REVISION}.")
    with path.open("rb") as stream:
        if path.stat().st_size != size or hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Sai kích thước hoặc SHA-256 của {name}.")


def verify():
    _check_cache_directory()
    for name in FILES:
        _verify_file(name)


def download(names=None, **kwargs):
    from huggingface_hub import hf_hub_download

    for name in FILES if names is None else names:
        hf_hub_download(CHECKPOINT, name, revision=REVISION, **kwargs)


def ensure_available():
    _check_cache_directory()
    missing = []
    for name in FILES:
        try:
            _verify_file(name)
        except FileNotFoundError:
            missing.append(name)
    if not missing:
        return

    from huggingface_hub import get_token, login
    from huggingface_hub.constants import HF_HUB_OFFLINE

    if HF_HUB_OFFLINE:
        raise RuntimeError("Cache PhoBERT chưa đầy đủ. Tắt HF_HUB_OFFLINE để tải các tệp còn thiếu.")
    access_help = f"Chấp nhận điều kiện tại https://huggingface.co/{CHECKPOINT} và dùng token đọc của tài khoản đã được cấp quyền."
    if not get_token():
        if not sys.stdin.isatty():
            raise RuntimeError(f"Cần xác thực Hugging Face. {access_help} Đặt HF_TOKEN trước khi chạy.")
        print(access_help, flush=True)
        try:
            login(add_to_git_credential=False)
        except Exception as exc:
            raise RuntimeError(f"Đăng nhập Hugging Face thất bại ({type(exc).__name__}). {access_help}") from None
    print(f"Đang tải {len(missing)} tệp PhoBERT còn thiếu...", flush=True)
    try:
        download(missing, token=True)
    except Exception as exc:
        raise RuntimeError(f"Không tải được PhoBERT ({type(exc).__name__}). {access_help}") from None
    for name in missing:
        _verify_file(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Tải trước khi kiểm. Mặc định chỉ đọc cache.")
    args = parser.parse_args()
    if args.download:
        try:
            download()
        except Exception as exc:
            # Hub exceptions can contain request details. Do not log credentials or URLs.
            parser.exit(1, f"Tải thất bại ({type(exc).__name__}). Kiểm tra quyền, kết nối và cache.\n")
    try:
        verify()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"PhoBERT: {exc}\n")
    print(f"OK {CHECKPOINT}@{REVISION} ({len(FILES)} files, size + SHA-256)")


if __name__ == "__main__":
    main()
