"""Feature ablation: paired comparisons and threshold selection on validation only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.feature_ablation import FAMILIES, run_dir, save, sha, splits, write_json
from src.research import prediction_pair

BUDGETS = {"Strict": 53, "Balanced": 70, "Sensitive": 87}
BRANCH = [("R","S3"), ("M","S5"), ("D5","S5"), ("H","S10"), ("D20","S20")]


def operating(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = map(int, np.bincount(2*y+pred, minlength=4))
    f1 = 2*tp/max(1, 2*tp+fp+fn)
    neg = 2*tn/max(1, 2*tn+fp+fn)
    return dict(threshold=threshold, tn=tn, fp=fp, fn=fn, tp=tp,
                precision=tp/max(tp+fp, 1), recall=tp/(tp+fn) if tp+fn else None,
                f2=5*tp/max(1, 5*tp+4*fn+fp), macro_f1=(f1+neg)/2, f1=f1,
                fpr=fp/(tn+fp) if tn+fp else None)


def load_run(folder):
    data = folder / "ablation"
    report = json.loads((data/"results.json").read_text("utf-8"))
    # Parse the 17 digit representation directly with Python float.
    raw = pd.read_csv(data/"predictions.csv", dtype={"id":str, "group_id":str}, converters={"probability": float})
    _, val, _ = splits()
    rows = {(r["model"], r["mode"]):r for r in report["observations"]}
    scores = {}
    if len(raw) != len(rows)*len(val):
        raise ValueError("Invalid prediction count")
    for k, r in rows.items():
        name, mode = k
        subset = raw[(raw.model == name) & (raw["mode"] == mode)]
        np.testing.assert_array_equal(subset.group_id, val.group_id)
        entry = dict(model=name, ids=subset.id, y_true=subset.label_id, y_prob=subset.probability,
                     y_pred=subset.prediction, threshold=.5)
        scores[k], _ = prediction_pair(val, {name:entry}, name)
        actual = operating(val.label_id.to_numpy(), scores[k], .5)
        for field in ("macro_f1","tp","tn","fp","fn","f2"):
            np.testing.assert_allclose(actual[field], r[field], rtol=0, atol=1e-12)
    if rows["H","full"]["fp"] != 53 or (val.label_id == 0).sum() != 348:
        raise ValueError("Unexpected validation budget baseline")
    return report, val, rows, scores


def select(grid, cap):
    feasible = grid[grid.fp <= cap]
    # Sort thresholds within each model before comparing different models.
    best = feasible.sort_values(["recall","fp","threshold"], ascending=[False,True,False])
    best = best.drop_duplicates(["mode","model"])
    ranked = best.sort_values(["mode","recall","fp","dimensions","order"],
                              ascending=[True,False,True,True,True]).copy()
    ranked["rank"] = ranked.groupby("mode").cumcount()+1
    return ranked


def states(y, p, threshold):
    return np.array(["TN","FP","FN","TP"])[2*y+(p >= threshold)]


def contrasts(scores, winners):
    # (candidate, mode, threshold) minus corresponding reference
    def at(model, mode="full", th=.5):
        return model, mode, th

    for model, mode in scores:
        if "-" in model:
            yield "factor", at(model,mode), at(model.split("-")[0],mode)
        if mode == "masked" and model != "T":
            yield "mask", at(model,mode), at(model)
    for a,b in BRANCH:
        for mode in ("full","masked"):
            yield "branch", at(a,mode), at(b,mode)
    for name in FAMILIES:
        yield "title", at("T","masked"), at(name,"masked")
    for (budget,mode), group in winners.groupby(["budget","mode"]):
        first = group.iloc[0]
        current = at(first.model, mode, first.threshold)
        for name in ("H","C","T"):
            if (name,mode) in scores:
                item = group[group.model == name].iloc[0]
                yield budget+"_vs_"+name, current, at(name,mode,item.threshold)
        yield budget+"_vs_fixed", current, at("H",mode)


def compare(val, scores, pairs, out):
    y = val.label_id.to_numpy()
    details, diffs = [], []
    for i, (tag, a, b) in enumerate(pairs):
        pa, pb = scores[a[:2]], scores[b[:2]]
        sa, sb = states(y, pa, a[2]), states(y, pb, b[2])
        changed = sa != sb
        rec = dict(pair=i, tag=tag, candidate=a[0], mode=a[1], threshold=a[2],
                   reference=b[0], reference_mode=b[1], reference_threshold=b[2], changed=int(changed.sum()))
        for old, new in (("FN","TP"),("TP","FN"),("FP","TN"),("TN","FP")):
            rec[old+"_to_"+new] = int(((sb == old) & (sa == new)).sum())
        first, second = operating(y,pa,a[2]), operating(y,pb,b[2])
        for k in ("macro_f1","recall","precision","f2","fp","fn","fpr"):
            rec["delta_"+k] = first[k]-second[k]
        diffs.append(rec)
        details.append(val.loc[changed,["id","group_id","source","category","label_id"]].assign(
            pair=i, before=sb[changed], after=sa[changed], p_reference=pb[changed], p_candidate=pa[changed]))
    save(pd.DataFrame(diffs), out/"comparisons.csv")
    save(pd.concat(details), out/"transitions.csv")


def run(folder):
    report, val, rows, scores = load_run(folder)
    dest = folder/"selection"
    dest.mkdir(exist_ok=False)
    order = list(report["configs"])
    y = val.label_id.to_numpy()
    sweep, sources = [], []
    for (name, mode), p in scores.items():
        info = rows[name,mode]
        for k in range(101):
            sweep.append(dict(model=name, mode=mode, order=order.index(name),
                              dimensions=info["dimensions"], ms=info["ms_median"],
                              **operating(y,p,k/100)))
        for source, idx in val.groupby("source").indices.items():
            pos = int(y[idx].sum())
            sources.append(dict(model=name, mode=mode, source=source, positives=pos,
                                negatives=len(idx)-pos, eligible=min(pos,len(idx)-pos)>=10,
                                **operating(y[idx], p[idx], .5)))
    grid = pd.DataFrame(sweep)
    ranked = pd.concat([select(grid, cap).assign(budget=b, cap=cap) for b,cap in BUDGETS.items()])
    if len(ranked) != len(scores)*3:
        raise ValueError("Missing feasible operating point")
    save(grid, dest/"sweep.csv")
    save(ranked, dest/"budgets.csv")
    save(pd.DataFrame(sources), dest/"sources.csv")
    save(pd.DataFrame([r for (name, mode),r in rows.items() if mode == "masked"]), dest/"missing_sapo.csv")
    compare(val, scores, list(contrasts(scores, ranked)), dest)
    # Freeze operating points before any train-only CV.
    points = {(name, mode, .5) for name,mode in scores if name in (*FAMILIES, "T")}
    for row in ranked.itertuples():
        if row.rank == 1 or row.model in ("H","C","T"):
            points.add((row.model, row.mode, row.threshold))
    write_json(dest/"shortlist.json", dict(operating_points=sorted(points), budgets=BUDGETS,
               winners=ranked[ranked["rank"]==1].to_dict("records"),
               predictions_sha256=sha(folder/"ablation/predictions.csv"),
               metadata_sha256=sha(folder/"ablation/results.json"),
               analysis_sha256=sha(Path(__file__))))
    print("PASS", len(scores), "aligned vectors", len(grid), "threshold rows", len(points), "CV points")
    print(ranked[ranked["rank"]<=3].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    run(run_dir(parser.parse_args().run_id))
