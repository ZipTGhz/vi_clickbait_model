"""Group-aware train stability and validation bootstrap for locked choices."""
import argparse
import json
import warnings
from collections import defaultdict
from itertools import islice

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

from experiments.feature_ablation import Spec, fit, masked, run_dir, save, sha, splits, verify_mask
from experiments.feature_ablation_analysis import contrasts, load_run, operating
from src.research import grouped_splits, check_splits
from src.statistical_evaluation import group_draws


def cv(train, val, specs, points, out):
    plan = defaultdict(list)
    for name, mode, th in points:
        plan[name].append((mode, th))
    empty = masked(train)
    verify_mask(train, empty)
    records, assignments, raw = [], [], []
    for fold, (a, b) in enumerate(grouped_splits(train, 5), 1):
        tr, held = train.iloc[a], train.iloc[b]
        check_splits(tr, held, val)
        assignments.append(held[["id","group_id","label_id"]].assign(fold=fold))
        y = held.label_id.to_numpy()
        for name, settings in plan.items():
            enc, lr, info = fit(tr, Spec(**specs[name]))
            cache = {}
            for mode, th in settings:
                if mode not in cache:
                    frame = held if mode == "full" else empty.iloc[b]
                    cache[mode] = lr.predict_proba(enc.transform(frame))[:, 1]
                    raw.append(held[["id","group_id","label_id"]].assign(
                        model=name, mode=mode, fold=fold, probability=cache[mode]))
                p = cache[mode]
                records.append(dict(model=name, mode=mode, fold=fold, n_train=len(a), n_held=len(b),
                                    groups_train=tr.group_id.nunique(), groups_held=held.group_id.nunique(),
                                    dimensions=info["dimensions"], roc_auc=roc_auc_score(y,p),
                                    ap=average_precision_score(y,p), **operating(y,p,th)))
        print("Fold", fold, "training", len(a), "held", len(b), "groups disjoint", flush=True)
    folds = pd.concat(assignments)
    if folds.id.duplicated().any() or set(folds.id) != set(train.id) or folds.groupby("group_id").fold.nunique().max() != 1:
        raise ValueError("Invalid fold assignment")
    save(folds, out/"fold_assignments.csv")
    save(pd.concat(raw), out/"oof.csv")
    table = pd.DataFrame(records)
    save(table, out/"folds.csv")
    fields = ["recall","precision","fpr","macro_f1","f1","f2","fp","fn","roc_auc","ap","dimensions"]
    stats = table.groupby(["model","mode","threshold"])[fields].agg(["mean","std","min","max"])
    stats.columns = ["_".join(pair) for pair in stats.columns]
    save(stats.reset_index(), out/"summary.csv")


def weighted_auc(y, p, counts):
    """AUC via tied-score blocks. counts[:,j] is multiplicity of validation row j."""
    ix = p.argsort(kind="stable")
    starts = np.r_[0, 1+np.flatnonzero(np.diff(p[ix]))]
    w = counts[:,ix]
    pos = np.add.reduceat(w*y[ix], starts, axis=1)
    neg = np.add.reduceat(w*(1-y[ix]), starts, axis=1)
    favorable = (pos*(np.cumsum(neg, axis=1)-.5*neg)).sum(axis=1)
    return favorable / (pos.sum(axis=1)*neg.sum(axis=1))


FIELDS = ("macro_f1","recall","fp","f1","roc_auc")


def draws_for_points(groups, y, scores, points, n=10000, seed=42):
    iterator = group_draws(groups, n, seed)
    values = {k:[] for k in points}
    valid = 0
    while True:
        batch = [np.bincount(ix, minlength=len(y)) for ix in islice(iterator, 256)]
        if not batch:
            break
        w = np.stack(batch)
        positives, negatives = w@y, w@(1-y)
        ok = (positives > 0) & (negatives > 0)
        w, positives, negatives = w[ok], positives[ok], negatives[ok]
        if not len(w):
            continue
        valid += len(w)
        auc = {}
        for k in points:
            p = scores[k[:2]]
            if k[:2] not in auc:
                auc[k[:2]] = weighted_auc(y, p, w)
            pred = (p >= k[2]).astype(int)
            tp, fp = w@(y*pred), w@((1-y)*pred)
            tn, fn = negatives-fp, positives-tp
            f1 = 2*tp/(2*tp+fp+fn)
            neg_f1 = 2*tn/(2*tn+fp+fn)
            values[k].append(np.column_stack(((f1+neg_f1)/2,tp/positives,fp,f1,auc[k[:2]])))
    if not valid:
        raise ValueError("No valid bootstrap draws")
    return {k:np.vstack(v) for k,v in values.items()}, valid


def bootstrap(folder, val, scores, out):
    ranked = pd.read_csv(folder/"selection/budgets.csv", converters={"threshold":float})
    pairs = list(contrasts(scores, ranked))
    diffs = pd.read_csv(folder/"selection/comparisons.csv", converters={"threshold":float, "reference_threshold":float})
    points = sorted({k for _, a,b in pairs for k in (a,b)})
    y = val.label_id.to_numpy()
    values, valid = draws_for_points(val.group_id, y, scores, points)
    result = []
    for row, (tag,a,b) in zip(diffs.to_dict("records"), pairs, strict=True):
        if (tag,*a,*b) != tuple(row[k] for k in ("tag","candidate","mode","threshold","reference",
                                                   "reference_mode","reference_threshold")):
            raise ValueError("Pair order changed")
        low, high = np.percentile(values[a]-values[b],[2.5,97.5],axis=0)
        for i, field in enumerate(FIELDS):
            row[field+"_lo"], row[field+"_hi"] = low[i], high[i]
        row["delta_roc_auc"] = roc_auc_score(y, scores[a[:2]])-roc_auc_score(y, scores[b[:2]])
        row["delta_f1"] = operating(y,scores[a[:2]],a[2])["f1"]-operating(y,scores[b[:2]],b[2])["f1"]
        result.append(row)
    save(pd.DataFrame(result), out/"bootstrap.csv")
    print("Bootstrap pairs",len(result),"valid",valid,"skipped",10000-valid,"groups",val.group_id.nunique())


def run(folder, task):
    path = folder/"selection/shortlist.json"
    selected = json.loads(path.read_text("utf-8"))
    for file, key in (("results.json","metadata_sha256"),("predictions.csv","predictions_sha256")):
        if sha(folder/"ablation"/file) != selected[key]:
            raise ValueError(file)
    out = folder/task
    out.mkdir(exist_ok=False)
    print("Locked shortlist SHA256", sha(path), flush=True)
    if task == "cv":
        train, val, _ = splits()
        specs = json.loads((folder/"ablation/results.json").read_text("utf-8"))["configs"]
        cv(train, val, specs, selected["operating_points"], out)
    else:
        _, val, _, scores = load_run(folder)
        bootstrap(folder, val, scores, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("task",choices=["cv","bootstrap"])
    args = parser.parse_args()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        run(run_dir(args.run_id), args.task)
