"""Đánh giá sau khi khóa cấu hình, tách biệt với lựa chọn trên validation."""
import time

import numpy as np
from scipy.stats import rankdata

from src.benchmark_val_selection import combine, configuration, run_validation_selection_benchmarks
from src.research import (
    BOTH, TITLE, LR, SVM, PB, ENSEMBLE, check_splits, grouped_splits, lock_selection,
    prediction_pair, read_selection, score, validate_frame, write_json,
)


def _eval_binary(y_true, y_prob, threshold=.50):
    return score(y_true, y_prob, threshold)[0]


def select_and_lock(train, val, directory, scope="main"):
    directory.mkdir(parents=True, exist_ok=False)
    models, config, evidence = run_validation_selection_benchmarks(
        train, val, scope=scope, output=directory if scope == "main" else None)
    for split, frame in (("train", train), ("val", val)):
        evidence[split + "_ids"] = frame.id.tolist()
    write_json(directory / "validation.json", evidence)
    digest = lock_selection(directory, config)
    return models, digest


def evaluate_locked(models, digest, directory, holdout):
    config = read_selection(directory, digest)
    if (directory / "predictions.json").exists() or (directory / "all_metrics.json").exists():
        raise FileExistsError("Đã đánh giá cấu hình trong thư mục này")
    specs = config["models"]
    weights = specs.get(ENSEMBLE, {}).get("weights")
    if configuration(models, config["alpha"], weights) != config:
        raise ValueError("Model không khớp cấu hình đã khóa")
    validate_frame(holdout)
    features = holdout.drop(columns=["label_id", "label"], errors="ignore")
    rows, predictions, probs, latency = [], {}, {}, {}
    for name, spec in specs.items():
        start = time.perf_counter()
        if name == ENSEMBLE:
            probs[name] = combine(probs, weights)
            seconds = 0.
        else:
            probs[name] = models[name].predict(features)
            seconds = models[name].seconds
        latency[name] = (time.perf_counter() - start) * 1000 / len(holdout)
        if name == ENSEMBLE:
            latency[name] += sum(latency[k] for k in weights)
        model, variant = name[:-1].rsplit(" (", 1)
        row, pred = score(holdout.label_id, probs[name], spec["threshold"],
                          spec["group"], model, variant, seconds, latency[name])
        rows.append(row)
        predictions[name] = dict(model=name, ids=holdout.id.tolist(), y_true=holdout.label_id.tolist(),
                                 y_pred=pred.tolist(), y_prob=np.asarray(probs[name]).tolist(),
                                 threshold=spec["threshold"], macro_f1=row["macro_f1"])
        prediction_pair(holdout, predictions, name)

    write_json(directory / "predictions.json", dict(selection_sha256=digest, predictions=predictions))
    write_json(directory / "all_metrics.json", rows)
    return rows, predictions


def outer_splits(frame, method):
    validate_frame(frame)
    if method == "cv":
        for fold, (a, b) in enumerate(grouped_splits(frame, 5), 1):
            yield str(fold), frame.iloc[a], frame.iloc[b]
    elif method == "loso":
        if frame.source.isna().any() or frame.source.astype(str).str.strip().eq("").any():
            raise ValueError("Thiếu nguồn LOSO")
        for source in frame.source.unique():
            held = frame.loc[frame.source == source]
            development = frame.loc[~frame.group_id.isin(held.group_id)]
            check_splits(development, held)
            yield str(source), development, held
    else:
        raise ValueError(method)


def nested_evaluation(frame, method, directory):
    results = []
    for fold, (name, development, held) in enumerate(outer_splits(frame, method), 1):
        a, b = next(grouped_splits(development, 6))
        train, val = development.iloc[a], development.iloc[b]
        check_splits(train, val, held)
        path = directory / method / str(fold)
        models, digest = select_and_lock(train, val, path, method)
        rows, _ = evaluate_locked(models, digest, path, held)
        results.append(dict(holdout=name, selection_sha256=digest, metrics=rows,
                            n_train=len(train), n_val=len(val), n_held=len(held),
                            n_purged=len(frame) - len(development) - len(held)))
        del models
    return results


def group_draws(groups, n_bootstrap, seed):
    buckets = {}
    for i, key in enumerate(groups):
        buckets.setdefault(key, []).append(i)
    blocks = [np.asarray(rows) for rows in buckets.values()]
    if len(blocks) < 2 or n_bootstrap < 1:
        raise ValueError("Cần ít nhất hai nhóm và một lượt lấy mẫu")
    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        draw = rng.integers(len(blocks), size=len(blocks))
        yield np.concatenate([blocks[i] for i in draw])


def _statistics(y, p, pred):
    # Cả hai lớp phải hiện diện. Tính AUC theo hạng trung bình cho điểm hòa.
    tn, fp, fn, tp = np.bincount(2*y + pred, minlength=4).astype(float)
    pos = 2*tp / (2*tp + fp + fn)
    neg = 2*tn / (2*tn + fp + fn)
    n1 = tp + fn
    auc = (rankdata(p)[y == 1].sum() - n1*(n1+1)/2) / (n1*(tn+fp))
    return np.array([(pos + neg)/2, pos, auc])


def _paired_bootstrap(frame, predictions, first, second, n_bootstrap=10000, seed=42):
    pa, a = prediction_pair(frame, predictions, first)
    pb, b = prediction_pair(frame, predictions, second)
    y = frame.label_id.to_numpy(dtype=int)
    observed = _statistics(y, pa, a) - _statistics(y, pb, b)
    samples = []
    for idx in group_draws(frame.group_id, n_bootstrap, seed):
        labels = y[idx]
        if labels.min() != labels.max():
            samples.append(_statistics(labels, pa[idx], a[idx]) - _statistics(labels, pb[idx], b[idx]))
    if not samples:
        raise ValueError("Không có lượt bootstrap hợp lệ với đủ hai lớp")
    ci = np.percentile(samples, [2.5, 97.5], axis=0)
    return dict(first=first, second=second, unit="group_id", seed=seed, n_bootstrap=n_bootstrap,
                n_groups=int(frame.group_id.nunique()), n_valid=len(samples),
                skipped_single_class=n_bootstrap-len(samples),
                first_minus_second={key: dict(delta=float(observed[i]), percentile_95=ci[:, i].tolist())
                                    for i, key in enumerate(("macro_f1", "f1_clickbait", "roc_auc"))})


def run_statistical_evaluation(frame, holdout, predictions, directory):
    lr = f"{LR} ({BOTH})"
    pairs = {
        "ensemble_vs_lr": (ENSEMBLE, lr),
        "lr_vs_phobert": (lr, f"{PB} ({BOTH})"),
        "dual_tfidf_vs_only_title_lr": (lr, f"{LR} ({TITLE})"),
        "dual_tfidf_vs_only_title_svm": (f"{SVM} ({BOTH})", f"{SVM} ({TITLE})"),
    }
    for pair in pairs.values():
        for name in pair:
            prediction_pair(holdout, predictions, name)
    results = {
        "paired_bootstrap_test": {key: _paired_bootstrap(holdout, predictions, *pair)
                                  for key, pair in pairs.items()},
        "dual_tfidf_vs_single_concat_lr": "N/A — single concat chỉ dùng trên validation",
        "cv_5fold_grouped": nested_evaluation(frame, "cv", directory),
        "leave_one_source_out": nested_evaluation(frame, "loso", directory),
    }
    write_json(directory / "statistical_tests.json", results)
    return results
