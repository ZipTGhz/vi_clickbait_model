"""Chọn trên train/validation. Không mở split, không gọi đánh giá cuối."""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline

from src.models_bert import FrozenEmbeddings, fit_probe
from src.models_dl import fit_dl
from src.models_ml import A, B, Features, calibrated_svm, fit_ml, logistic, select_best_title_alpha_on_val
from src.research import BOTH, TITLE, COMPONENTS, ENSEMBLE, check_splits, decisions, score


def combine(probabilities, weights):
    if set(weights) != set(COMPONENTS) or not np.isclose(sum(weights.values()), 1):
        raise ValueError("Sai bộ trọng số Ensemble")
    # Cố định thứ tự cộng cả khi đọc lại JSON.
    return sum(weights[name] * probabilities[name] for name in COMPONENTS)


def select_weights(y_val, probabilities):
    for name in COMPONENTS:
        decisions(probabilities[name], .5, len(y_val))
    grid = []
    for a in range(21):
        for b in range(21 - a):
            for c in range(21 - a - b):
                d = 20 - a - b - c
                weights = dict(zip(COMPONENTS, (a/20, b/20, c/20, d/20)))
                p = combine(probabilities, weights)
                grid.append(dict(weights=weights, eligible=a >= 2 and b >= 2 and min(c, d) >= 1,
                                 val_macro_f1=float(f1_score(y_val, p >= .5, average="macro")),
                                 val_roc_auc=float(roc_auc_score(y_val, p))))
    grid.sort(key=lambda r: (r["val_macro_f1"], r["val_roc_auc"]), reverse=True)
    return next(row["weights"] for row in grid if row["eligible"]), grid


def validation_ablation(train, val, alpha):
    results = {}
    for name, column, dual, hc in (
        ("raw_title", "title", False, False),
        ("clean_title_no_hc", A, False, False),
        ("clean_title_with_hc", A, False, True),
        ("single_concat_no_hc", B, False, False),
        ("dual_no_hc", B, True, False),
        ("dual_full", B, True, True),
    ):
        lr = make_pipeline(Features(column, alpha, dual, hc), logistic())
        svm = calibrated_svm(train, Features(column, alpha, dual, hc))
        results[name] = {}
        for key, clf in (("LR", lr), ("SVM", svm)):
            p = clf.fit(train, train.label_id).predict_proba(val)[:, 1]
            results[name][key] = score(val.label_id, p, .5, model=key, variant=name)[0]
    return results


def configuration(models, alpha, weights):
    for model in models.values():
        selected = model.settings.get("alpha")
        if selected is not None and selected != alpha:
            raise ValueError("Alpha của model khác cấu hình nghiên cứu")
    specs = {name: dict(group=m.group, threshold=m.threshold, features=m.settings)
             for name, m in models.items()}
    if weights:
        specs[ENSEMBLE] = dict(group="Hybrid Ensemble", threshold=.5, weights=weights)
    return dict(protocol="research-1b", seed=42, alpha=alpha, models=specs)


def run_validation_selection_benchmarks(train, val, *, scope="main", output=None):
    check_splits(train, val)
    if scope not in ("main", "cv", "loso"):
        raise ValueError(scope)
    embeddings = FrozenEmbeddings()
    alpha, grid = select_best_title_alpha_on_val(train, val)
    models = {}
    for variant in ((BOTH,) if scope == "loso" else (TITLE, BOTH)):
        models.update(fit_ml(train, alpha, variant, output, compact=scope == "loso"))
        if scope == "main" or (scope == "cv" and variant == BOTH):
            models.update(fit_dl(train, val, variant, output))
        models.update(fit_probe(train, val, variant, embeddings, output))

    features = val.drop(columns=["label_id", "label"], errors="ignore")
    probs = {name: m.validation_probabilities if m.validation_probabilities is not None else m.predict(features)
             for name, m in models.items()}
    evidence = {"alpha_grid": grid, "validation": {
        name: score(val.label_id, probs[name], m.threshold, m.group, name)[0]
        for name, m in models.items()}}
    weights = None
    if scope != "loso":
        weights, evidence["weights_grid"] = select_weights(val.label_id, probs)
        evidence["validation"][ENSEMBLE] = score(val.label_id, combine(probs, weights), .5, model=ENSEMBLE)[0]
    if scope == "main":
        evidence["feature_ablation_on_val"] = validation_ablation(train, val, alpha)
    return models, configuration(models, alpha, weights), evidence
