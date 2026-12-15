"""TF-IDF vocabulary sweep. From the repository root: python -m experiments.tfidf_vocab_sweep RUN_ID"""
import argparse
import gc
import hashlib
import json
import os
import pickle
import platform
import re
import sys
import time
import warnings
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, fbeta_score, log_loss
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_info, threadpool_limits

from src.models_ml import B, Features, logistic
from src.preprocess import HANDCRAFTED_FEATURE_COLS as HC
from src.research import check_splits, score, write_json

ROOT = Path(__file__).resolve().parents[1]
GRID = [(1000, 0), (2000, 0), (3000, 0), (5000, 0), (3000, 1000), (5000, 2000),
        (5000, 3000), (10000, 0), (10000, 6000), (20000, 12000), (20000, 0),
        (4000, 0), (7000, 0), (8000, 0), (16000, 0), (32000, 0)]
BASE = (10000, 6000)
SEED, REPEATS = 42, 5
THRESHOLD, ALPHA = .5, 1.


def run_dir(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Invalid run ID")
    return ROOT / "experiments" / "runs" / name


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def splits():
    manifest = ROOT / "BASELINE_ARTIFACT_MANIFEST.json"
    expected = {a["path"]: a["sha256"] for a in json.loads(manifest.read_text("utf-8-sig"))["artifacts"]}
    frames, hashes = [], {manifest.name: sha(manifest)}
    for split in ("train", "val"):
        path = f"data/processed/{split}.csv"
        hashes[path] = sha(ROOT / path)
        if hashes[path] != expected[path]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        frame = pd.read_csv(ROOT / path, encoding="utf-8", dtype={"id": str, "group_id": str})
        if not frame.label.map({"clickbait": 1, "non-clickbait": 0}).equals(frame.label_id):
            raise ValueError("Wrong labels")
        frames.append(frame)
    check_splits(*frames)
    if len(HC) != 12 or [len(f) for f in frames] != [2364, 505]:
        raise ValueError("Unexpected schema or split size")
    return *frames, hashes


def vectorizer(limit):
    return TfidfVectorizer(ngram_range=(1, 2), max_features=limit, sublinear_tf=True,
                           min_df=2, token_pattern=r"(?u)\b\w[\w_]*\b|[?!\"']")


def build(train, shared, title):
    if shared <= 0 or title < 0:
        raise ValueError("Invalid dimension")
    # Same fit_transform sequence as the historical LR benchmark. Reuse Features.transform.
    enc = Features(column=B, alpha=ALPHA, dual=bool(title))
    enc.shared = vectorizer(shared)
    enc.title = vectorizer(title) if title else None
    enc.cols = HC
    enc.scaler = MinMaxScaler()
    parts = [enc.shared.fit_transform(train[B].fillna(""))]
    if title:
        parts.append(enc.title.fit_transform(train.title_seg.fillna("")) * ALPHA)
    parts.append(csr_matrix(enc.scaler.fit_transform(train[HC].fillna(0))))
    return enc, hstack(parts, format="csr")


def matrix_info(matrix, prefix):
    x = matrix.copy()
    x.sort_indices()
    digest = hashlib.sha256(str(x.shape).encode())
    for buf in (x.data, x.indices, x.indptr):
        digest.update(buf.tobytes())
    size = x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
    return {prefix+"_rows": x.shape[0], prefix+"_cols": x.shape[1], prefix+"_nnz": x.nnz,
            prefix+"_sparsity": 1 - x.nnz / np.prod(x.shape), prefix+"_csr_bytes": size,
            prefix+"_sha256": digest.hexdigest()}


def metrics(y, p):
    row, pred = score(y, p, THRESHOLD)
    tn, fp, fn, tp = np.ravel(row["confusion_matrix"]).tolist()
    result = {k: row[k] for k in ("accuracy", "precision_clickbait", "recall_clickbait",
                                  "f1_clickbait", "f1_non_clickbait", "macro_f1", "roc_auc")}
    result.update(tn=tn, fp=fp, fn=fn, tp=tp, fpr=fp/(fp+tn), f2=float(fbeta_score(y, pred, beta=2)),
                  average_precision=float(average_precision_score(y, p)), log_loss=float(log_loss(y, p)))
    return result, pred


def verify_reference(train, val, x, v, row):
    reference = Features(B, ALPHA).fit(train)
    for data, actual in ((train, x), (val, v)):
        other = reference.transform(data)
        if actual.shape != other.shape or abs(actual - other).max() > 1e-12:
            raise ValueError("BLOCKED: baseline feature mismatch")
    if ([row[k] for k in ("tn", "fp", "fn", "tp")] != [295, 53, 34, 123]
            or abs(row["macro_f1"] - .8051153073309647) > 1e-12):
        raise ValueError(f"BLOCKED: historical LR mismatch {row}")


def measure(train, val, limits, capture):
    shared, title = limits
    lr = logistic()
    y = train.label_id.to_numpy()
    gc.collect()
    start = time.perf_counter_ns()
    enc, x = build(train, shared, title)
    ready = time.perf_counter_ns()
    lr.fit(x, y)
    fitted = time.perf_counter_ns()
    v = enc.transform(val)
    transformed = time.perf_counter_ns()
    p = lr.predict_proba(v)[:, 1]
    end = time.perf_counter_ns()
    timings = dict(features_ms=(ready-start)/1e6, fit_ms=(fitted-ready)/1e6,
                   transform_ms=(transformed-fitted)/1e6, predict_ms=(end-transformed)/1e6,
                   val_batch_ms=(end-fitted)/1e6, train_total_ms=(fitted-start)/1e6)
    if not capture:
        return p, timings, None
    result, pred = metrics(val.label_id, p)
    if limits == BASE:
        verify_reference(train, val, x, v, result)
    result.update(config=f"{shared}/{title}", shared_limit=shared, title_limit=title,
                  dimensions=x.shape[1], iterations=int(lr.n_iter_[0]),
                  lr_bytes=len(pickle.dumps(lr, protocol=5)),
                  bundle_bytes=len(pickle.dumps((enc, lr, THRESHOLD), protocol=5)),
                  **matrix_info(x, "train"), **matrix_info(v, "val"))
    for name, vec in (("shared", enc.shared), ("title", enc.title)):
        words = vec.get_feature_names_out().tolist() if vec is not None else []
        result[name+"_vocab"] = len(words)
        result[name+"_vocab_sha256"] = hashlib.sha256(json.dumps(words).encode()).hexdigest()
    return p, timings, result


def experiment(train, val, out, metadata):
    rows, predictions, timings = {}, {}, []
    for limits in [BASE] + [k for k in GRID if k != BASE]:
        p, _, row = measure(train, val, limits, True)
        rows[limits], predictions[limits] = row, p
        if limits == BASE:
            print("Baseline PASS", row["macro_f1"], "Features train/val matched", flush=True)
    print("Warm-up complete", flush=True)
    rng = np.random.default_rng(SEED)
    for r in range(REPEATS):
        for pos, idx in enumerate(rng.permutation(len(GRID))):
            limits = GRID[idx]
            p, times, _ = measure(train, val, limits, False)
            np.testing.assert_array_equal(p, predictions[limits])
            timings.append(dict(config=rows[limits]["config"], repeat=r+1, position=pos+1, **times))
        print("Timing round", r+1, "identical probabilities", flush=True)
    measurements = pd.DataFrame(timings)
    measurements.to_csv(out / "timings.csv", index=False, mode="x")
    raw = []
    for order, limits in enumerate(GRID):
        row, p = rows[limits], predictions[limits]
        row["registration_order"] = order+1
        row["dimensions_saved"] = rows[BASE]["dimensions"] - row["dimensions"]
        row["reduction_fraction"] = row["dimensions_saved"]/rows[BASE]["dimensions"]
        subset = measurements[measurements.config == row["config"]]
        for key in times:
            for label, quantile in (("q1", .25), ("median", .5), ("q3", .75)):
                row[key+"_"+label] = float(subset[key].quantile(quantile))
        raw.append(val[["id", "group_id", "label_id", "source", "category"]].assign(
            config=row["config"], probability=p, prediction=(p >= THRESHOLD).astype(int)))
    pd.concat(raw).to_csv(out / "validation_predictions.csv", index=False, mode="x", float_format="%.17g")
    write_json(out / "measurements.json", dict(metadata=metadata, records=[rows[k] for k in GRID]))
    print("Saved", len(rows), "configurations,", len(val)*len(rows), "predictions")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    args = parser.parse_args()
    if sys.version_info[:3] != (3, 12, 10):
        raise RuntimeError("Requires the baseline CPython 3.12.10")
    folder = run_dir(args.run_id)
    protocol = folder / "protocol.txt"
    out = folder / "measurements"
    out.mkdir(exist_ok=False)
    train, val, hashes = splits()
    for path in (protocol, Path(__file__), ROOT/"src/models_ml.py", ROOT/"src/research.py",
                 ROOT/"src/preprocess.py", ROOT/"src/evaluate.py"):
        hashes[str(path.relative_to(ROOT))] = sha(path)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pools = [{k: item[k] for k in ("internal_api", "num_threads", "version")} for item in threadpool_info()]
        if any(item["num_threads"] != 1 for item in pools):
            raise RuntimeError(pools)
        meta = dict(run=args.run_id, start=datetime.now().astimezone().isoformat(), sha256=hashes,
                    python=sys.version, os=platform.platform(), cpu=platform.processor(), logical_cpu=os.cpu_count(),
                    packages={k: version(k) for k in ("scikit-learn", "numpy", "scipy", "pandas", "threadpoolctl")},
                    threadpools=pools, seed=SEED, grid=GRID, repeats=REPEATS, warmup=1, peak_memory=None,
                    lr=logistic().get_params(), vectorizer={**vectorizer(None).get_params(), "dtype":"float64",
                                                         "max_features":"per branch as in grid"},
                    hc=HC, scaler=MinMaxScaler().get_params(), threshold=THRESHOLD, alpha=ALPHA,
                    columns=[B, "title_seg"], fillna=["", 0], split_sizes=[len(train), len(val)])
        print(meta, flush=True)
        experiment(train, val, out, meta)


if __name__ == "__main__":
    main()
