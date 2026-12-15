"""Analyze saved TF-IDF vocabulary sweep validation predictions only. No model fit or split access."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.tfidf_vocab_sweep import BASE, GRID, THRESHOLD, metrics, run_dir, sha
from src.research import prediction_pair, write_json
from src.statistical_evaluation import group_draws, _statistics


def key(pair):
    return "%d/%d" % pair


def pareto(frame, time=True):
    fields = ["macro_f1", "recall_clickbait", "fp", "dimensions"]
    if time:
        fields.append("val_batch_ms_median")
    costs = frame[fields].to_numpy().copy()
    costs[:, :2] *= -1
    return [not ((costs <= row).all(axis=1) & (costs < row).any(axis=1)).any() for row in costs]


def rank(frame):
    table = frame.sort_values(["macro_f1", "recall_clickbait", "dimensions", "registration_order"],
                              ascending=[False, False, True, True]).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table)+1))
    table["gap_pp"] = (table.macro_f1.max()-table.macro_f1)*100
    table["pareto"] = pareto(table)
    table["pareto_no_time"] = pareto(table, False)
    groups = []
    for tolerance in (.5, 1., 2.):
        subset = table[table.gap_pp <= tolerance + 1e-12]
        groups.append(dict(tolerance_pp=tolerance, count=len(subset), configs=" ".join(subset.config),
                           compact=subset.loc[subset.dimensions.idxmin(), "config"],
                           recall=subset.loc[subset.recall_clickbait.idxmax(), "config"]))
    return table, groups


def validate(raw, table):
    if set(raw.config) != set(table.config) or set(table.config) != {key(k) for k in GRID}:
        raise ValueError("Unexpected configuration set")
    ref = raw[raw.config == key(BASE)].reset_index(drop=True)
    info = table.set_index("config")
    pairs = {}
    for name in table.config:
        part = raw[raw.config == name]
        if not np.array_equal(part.group_id.to_numpy(), ref.group_id.to_numpy()):
            raise ValueError("Misaligned groups")
        entry = dict(model=name, ids=part.id.tolist(), y_true=part.label_id.tolist(),
                     y_prob=part.probability.tolist(), y_pred=part.prediction.tolist(), threshold=THRESHOLD)
        p, pred = prediction_pair(ref, {name: entry}, name)
        pairs[name] = p, pred
        measured, _ = metrics(ref.label_id, p)
        for k, value in measured.items():
            np.testing.assert_allclose(value, info.loc[name, k], rtol=0, atol=1e-12)
    return ref, pairs


def comparisons():
    for a, b in combinations(GRID, 2):
        # Determine direction: candidate minus baseline, dual minus single or larger minus smaller.
        if BASE in (a, b):
            if a == BASE:
                a, b = b, a
        elif (bool(a[1]), sum(a)) < (bool(b[1]), sum(b)):
            a, b = b, a
        tags = []
        if b == BASE:
            tags.append("baseline")
        if a[0] == b[0] and bool(a[1]) != bool(b[1]):
            tags.append("same_shared")
        if sum(a) == sum(b) and bool(a[1]) != bool(b[1]):
            tags.append("same_budget")
        yield key(a), key(b), " ".join(tags)


def bootstrap(ref, pairs, n=10000, seed=42):
    y = ref.label_id.to_numpy()
    data = np.empty((n, len(pairs), 4))
    valid = 0
    for ix in group_draws(ref.group_id, n, seed):
        labels = y[ix]
        if labels.min() == labels.max():
            continue
        pos = labels == 1
        for i, (p, pred) in enumerate(pairs.values()):
            decisions = pred[ix]
            data[valid, i, :3] = _statistics(labels, p[ix], decisions)
            data[valid, i, 3] = decisions[pos].mean()
        valid += 1
    if not valid:
        raise ValueError("No usable draws")
    return {k: data[:valid, i] for i, k in enumerate(pairs)}


def differences(ref, pairs, table, samples):
    rows, changes = [], []
    info = table.set_index("config")
    y = ref.label_id.to_numpy()
    states = {k: np.array(["TN", "FP", "FN", "TP"])[2*y + pred] for k, (_, pred) in pairs.items()}
    for a, b, tags in comparisons():
        first, second = info.loc[a], info.loc[b]
        row = dict(candidate=a, reference=b, comparison=tags or "other")
        for field in ("macro_f1", "recall_clickbait", "precision_clickbait", "f1_clickbait",
                      "roc_auc", "fp", "fn", "dimensions", "val_batch_ms_median", "bundle_bytes"):
            row["delta_"+field] = first[field]-second[field]
        for before, after in (("FN", "TP"), ("TP", "FN"), ("FP", "TN"), ("TN", "FP")):
            row[before+"_to_"+after] = int(((states[b] == before) & (states[a] == after)).sum())
        changed = states[a] != states[b]
        row["changed"] = int(changed.sum())
        row["same_representation"] = all(first[k] == second[k] for k in (
            "shared_vocab_sha256", "title_vocab_sha256", "train_sha256", "val_sha256"))
        row["same_probability"] = np.array_equal(pairs[a][0], pairs[b][0])
        if tags:
            delta = samples[a]-samples[b]
            ci = np.percentile(delta, [2.5, 97.5], axis=0)
            for i, name in enumerate(("macro_f1", "f1_clickbait", "roc_auc", "recall_clickbait")):
                row[name+"_lo"], row[name+"_hi"] = ci[:, i]
        rows.append(row)
        changes.append(ref.loc[changed, ["id", "group_id", "source", "category", "label_id"]].assign(
            candidate=a, reference=b, before=states[b][changed], after=states[a][changed],
            p_reference=pairs[b][0][changed], p_candidate=pairs[a][0][changed]))
    return pd.DataFrame(rows), pd.concat(changes, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    folder = run_dir(parser.parse_args().run_id)
    data = folder / "measurements"
    out = folder / "analysis"
    out.mkdir(exist_ok=False)
    report = json.loads((data / "measurements.json").read_text("utf-8"))
    table, sensitivity = rank(pd.DataFrame(report["records"]))
    raw = pd.read_csv(data / "validation_predictions.csv", dtype={"id": str, "group_id": str},
                      float_precision="round_trip")
    ref, pairs = validate(raw, table)
    print("Verified", len(raw), "validation rows", len(ref), "IDs", ref.group_id.nunique(), "groups", flush=True)
    samples = bootstrap(ref, pairs)
    valid = len(samples[key(BASE)])
    diffs, changes = differences(ref, pairs, table, samples)
    for name, frame in (("results", table), ("sensitivity", pd.DataFrame(sensitivity)),
                        ("comparisons", diffs), ("transitions", changes)):
        frame.to_csv(out / (name+".csv"), mode="x", index=False, float_format="%.17g")
    report.update(records=table.to_dict("records"), sensitivity=sensitivity,
                  analysis_sha256=sha(Path(__file__)), predictions_sha256=sha(data/"validation_predictions.csv"),
                  bootstrap=dict(n=10000, valid=valid, skipped=10000-valid, unit="group_id",
                                 seed=42, groups=int(ref.group_id.nunique()), interval="percentile 95%"))
    write_json(out / "results.json", report)
    print("Bootstrap valid", valid, "paired comparisons", len(diffs), "interval sets", diffs.macro_f1_lo.count())
    print(table[["config", "dimensions", "macro_f1", "recall_clickbait", "fp", "fn", "pareto"]].to_string(index=False))


if __name__ == "__main__":
    main()
