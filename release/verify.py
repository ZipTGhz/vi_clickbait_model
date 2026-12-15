"""Check an assembled release against files.csv without importing model code."""
import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", action="store_true", help="Also check research and test inputs")
    args = parser.parse_args()
    missing, mismatches = [], []
    checked = hashed = 0
    with (ROOT / "release/files.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["profile"] == "research" and not args.research:
                continue
            path = ROOT / row["path"]
            checked += 1
            if not path.is_file():
                missing.append(row["path"])
            elif row["sha256"]:
                hashed += 1
                with path.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != row["sha256"]:
                        mismatches.append(row["path"])
    for path in missing:
        print("MISSING", path)
    for path in mismatches:
        print("SHA256 MISMATCH", path)
    print(f"{checked} paths, {hashed} hashed, {len(missing)} missing, {len(mismatches)} mismatched")
    if missing or mismatches or not hashed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
