"""Feature ablation. Only train and validation, never run_pipeline."""
import argparse
import json
import pickle
import sys
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.tfidf_vocab_sweep import (B, Features, HC, ROOT, logistic, metrics, run_dir, sha,
                              splits, vectorizer)
from src.preprocess import clean_lead_paragraph, clean_title, extract_handcrafted_features, segment_vietnamese
from src.research import write_json

OLD = run_dir("rq01-20261213-1649-01")
FAMILIES = {"H": (10000, 6000), "M": (5000, 2000), "R": (3000, 1000), "C": (2000, 0)}
EXTRA = {"S3": (3000, 0), "S5": (5000, 0), "S10": (10000, 0), "S20": (20000, 0),
         "D5": (5000, 3000), "D20": (20000, 12000)}
FACTORS = {"gram": {"uni": 1}, "df": {"df1": 1, "df3": 3, "df5": 5},
           "hc": {"none": "none", "nolead": "nolead", "nopunct": "nopunct"}}
REMOVE = {"all": [], "none": HC, "nolead": ["lead_char_len", "lead_word_count"],
          "nopunct": ["has_question", "has_exclamation", "has_quotes", "has_ellipsis"]}


@dataclass(frozen=True)
class Spec:
    shared: int
    title: int
    gram: int = 2
    df: int = 2
    hc: str = "all"
    title_only: bool = False


def candidates():
    specs = {}
    for name, limits in FAMILIES.items():
        specs[name] = Spec(*limits)
        for field, variants in FACTORS.items():
            for suffix, value in variants.items():
                specs[name+"-"+suffix] = replace(specs[name], **{field: value})
    specs.update({k: Spec(*v) for k, v in EXTRA.items()})
    specs["T"] = Spec(10000, 0, hc="nolead", title_only=True)
    return specs


def masked(frame):
    """Reconstruct the empty-lead inference path on a private copy."""
    out = frame.copy()
    out["title_clean"] = frame.title.fillna("").str.strip().map(clean_title)
    out["title_seg"] = out.title_clean.map(segment_vietnamese)
    out["lead_paragraph"] = ""
    out["lead_clean"] = clean_lead_paragraph("")
    out["lead_seg"] = segment_vietnamese(out.lead_clean.iloc[0])
    out["input_option_a"] = out["input_option_b"] = out.title_seg
    out[HC] = extract_handcrafted_features(out)[HC]
    return out


def verify_mask(original, empty):
    if not original.id.equals(empty.id) or not empty.title_seg.equals(original.title_seg):
        raise ValueError("Title or ID changed while masking")
    if not empty.input_option_b.equals(original.input_option_a) or empty.lead_seg.ne("").any():
        raise ValueError("Stale text or separator")
    if empty[REMOVE["nolead"]].to_numpy().any():
        raise ValueError("Stale lead lengths")
    cols = [c for c in HC if c not in REMOVE["nolead"]]
    np.testing.assert_allclose(original[cols], empty[cols], atol=1e-12, rtol=0)


def fit(train, spec):
    def vec(limit):
        return vectorizer(limit).set_params(ngram_range=(1, spec.gram), min_df=spec.df)

    lr = logistic()
    y = train.label_id.to_numpy()
    start = time.perf_counter_ns()
    enc = Features("input_option_a" if spec.title_only else B, 1., bool(spec.title), spec.hc != "none")
    enc.shared = vec(spec.shared)
    enc.title = vec(spec.title) if spec.title else None
    enc.cols = [c for c in HC if c not in REMOVE[spec.hc]]
    parts = [enc.shared.fit_transform(train[enc.column].fillna(""))]
    if spec.title:
        parts.append(enc.title.fit_transform(train.title_seg.fillna("")) * enc.alpha)
    if enc.cols:
        enc.scaler = MinMaxScaler()
        parts.append(csr_matrix(enc.scaler.fit_transform(train[enc.cols].fillna(0))))
    x = hstack(parts, format="csr")
    ready = time.perf_counter_ns()
    lr.fit(x, y)
    end = time.perf_counter_ns()
    info = dict(dimensions=x.shape[1], shared_vocab=len(enc.shared.vocabulary_),
                title_vocab=len(enc.title.vocabulary_) if spec.title else 0, n_hc=len(enc.cols),
                features_ms=(ready-start)/1e6, fit_ms=(end-ready)/1e6,
                train_nnz=x.nnz, bundle_bytes=len(pickle.dumps((enc, lr, .5), protocol=5)))
    return enc, lr, info


def coverage(vec, texts):
    analyze = vec.build_analyzer()
    counts = Counter(tok for s in texts.fillna("") for tok in analyze(s))
    known = counts.keys() & vec.vocabulary_.keys()
    return dict(occurrences=sum(counts.values()), known=sum(counts[w] for w in known),
                coverage=sum(counts[w] for w in known)/max(sum(counts.values()), 1),
                types=len(counts), type_coverage=len(known)/max(len(counts), 1))


def evaluate(enc, lr, frame):
    p = lr.predict_proba(enc.transform(frame))[:, 1]
    times = []
    for _ in range(5):
        t = time.perf_counter_ns()
        v = enc.transform(frame)
        other = lr.predict_proba(v)[:, 1]
        times.append((time.perf_counter_ns()-t)/1e6)
        np.testing.assert_array_equal(p, other)
    row, pred = metrics(frame.label_id.to_numpy(), p)
    row.update(zip(("ms_q1", "ms_median", "ms_q3"), np.percentile(times, [25, 50, 75])))
    row["val_nnz"] = v.nnz
    for prefix, vec, col in (("shared", enc.shared, enc.column), ("title", enc.title, "title_seg")):
        if vec is not None:
            row.update({prefix+"_"+k: value for k, value in coverage(vec, frame[col]).items()})
    return p, pred, row, times


def check_anchor(old, frame, name, p, row, previous):
    key = "%d/%d" % FAMILIES[name]
    anchor = old[old.config == key]
    for col in ("id", "group_id", "label_id"):
        np.testing.assert_array_equal(anchor[col], frame[col])
    np.testing.assert_allclose(anchor.probability, p, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(anchor.prediction, (p >= .5).astype(int))
    ref = next(r for r in previous if r["config"] == key)
    for k in ("macro_f1", "dimensions", "tn", "fp", "fn", "tp"):
        np.testing.assert_allclose(ref[k], row[k], rtol=0, atol=1e-12)
    print("Reproduction PASS", name, key, row["macro_f1"], "max |dp|", abs(anchor.probability-p).max(), flush=True)


def combine(family, specs, full):
    chosen = {}
    for field, variants in FACTORS.items():
        options = [family]+[family+"-"+suffix for suffix in variants]
        def rank(name):
            r = full[name]
            return -r["macro_f1"], -r["recall_clickbait"], r["fp"], r["dimensions"]
        chosen[field] = min(options, key=rank)
    return replace(specs[family], **{k: getattr(specs[name], k) for k, name in chosen.items()}), chosen


def save(frame, path):
    frame.to_csv(path, mode="x", index=False, float_format="%.17g")


def run(folder):
    protocol = folder / "protocol.txt"
    if not protocol.is_file() or sys.version_info[:3] != (3, 12, 10):
        raise RuntimeError("Missing protocol or wrong interpreter")
    dest = folder / "ablation"
    dest.mkdir(exist_ok=False)
    train, val, hashes = splits()
    old_file = OLD / "measurements/validation_predictions.csv"
    previous = json.loads((OLD / "analysis/results.json").read_text("utf-8"))
    if previous["predictions_sha256"] != sha(old_file):
        raise ValueError("TF-IDF vocabulary sweep prediction hash")
    old = pd.read_csv(old_file, dtype={"id": str, "group_id": str}, float_precision="round_trip")
    for path in (old_file, protocol, Path(__file__), ROOT/"experiments/tfidf_vocab_sweep.py", ROOT/"src/preprocess.py",
                 ROOT/"src/models_ml.py", ROOT/"src/research.py", ROOT/"src/statistical_evaluation.py"):
        hashes[str(path.relative_to(ROOT))] = sha(path)
    frames = {"full": val, "masked": masked(val)}
    verify_mask(val, frames["masked"])
    print("Mask PASS", len(val), "IDs; originally empty", int(val.lead_seg.fillna("").eq("").sum()), flush=True)
    specs = candidates()
    results, raw, timings, combos, full, probs = [], [], [], {}, {}, {}

    def measure(name, spec, duplicate=None):
        enc, lr, info = fit(train, spec)
        for mode, frame in frames.items():
            if spec.title_only and mode == "full":
                continue
            p, labels, quality, times = evaluate(enc, lr, frame)
            row = dict(model=name, mode=mode, **asdict(spec), **info, **quality)
            if mode == "full" and name in FAMILIES:
                check_anchor(old, val, name, p, row, previous["records"])
            if duplicate:
                np.testing.assert_array_equal(p, probs[duplicate, mode])
                combos[name][mode+"_recheck"] = row
                continue
            if mode == "full":
                full[name] = row
            probs[name, mode] = p
            results.append(row)
            timings.append(dict(model=name, mode=mode, ms=times))
            raw.append(frame[["id", "group_id", "label_id", "source", "category"]].assign(
                model=name, mode=mode, probability=p, prediction=labels))

    for name in FAMILIES:
        measure(name, specs[name])
    for name, spec in specs.items():
        if name not in FAMILIES:
            measure(name, spec)
    print("Isolated ablations complete", len(specs), flush=True)
    for family in FAMILIES:
        spec, chosen = combine(family, specs, full)
        name = family+"-mix"
        duplicate = next((k for k, v in specs.items() if v == spec), None)
        combos[name] = dict(selected=chosen, spec=asdict(spec), alias=duplicate)
        measure(name, spec, duplicate)
        if not duplicate:
            specs[name] = spec
        print(name, chosen, "alias", duplicate, flush=True)

    pools = [(p["internal_api"], p["num_threads"]) for p in threadpool_info()]
    if any(n != 1 for _, n in pools):
        raise RuntimeError(pools)
    metadata = dict(run_id=folder.name, end=datetime.now().astimezone().isoformat(), python=sys.version,
                    packages={k: version(k) for k in ("pandas", "numpy", "scipy", "scikit-learn", "pyvi")},
                    sha256=hashes, pools=pools, seed=42, lr=logistic().get_params(), threshold=.5,
                    alpha=1., hc=HC, removed=REMOVE, configs={k:asdict(v) for k,v in specs.items()},
                    combinations=combos, observations=results, timings=timings)
    write_json(dest / "results.json", metadata)
    save(pd.DataFrame(results), dest / "results.csv")
    save(pd.concat(raw, ignore_index=True), dest / "predictions.csv")
    print("Saved", len(results), "model-mode rows", len(raw)*len(val), "predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        run(run_dir(parser.parse_args().run_id))
