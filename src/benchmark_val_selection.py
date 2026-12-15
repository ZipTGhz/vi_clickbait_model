"""Chọn trên train/validation. Không mở split, không gọi đánh giá cuối."""
from sklearn.pipeline import make_pipeline

from src.models_bert import FrozenEmbeddings, fit_probe
from src.models_dl import fit_dl
from src.models_ml import A, B, Features, calibrated_svm, fit_ml, logistic, select_best_title_alpha_on_val
from src.research import BOTH, TITLE, check_splits, score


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


def configuration(models, alpha):
    for model in models.values():
        selected = model.settings.get("alpha")
        if selected is not None and selected != alpha:
            raise ValueError("Alpha của model khác cấu hình nghiên cứu")
    specs = {name: dict(group=m.group, threshold=m.threshold, features=m.settings)
             for name, m in models.items()}
    return dict(protocol="research-1b", seed=42, alpha=alpha, models=specs)


def run_validation_selection_benchmarks(train, val, *, scope="main", output=None):
    check_splits(train, val)
    if scope not in ("main", "cv", "loso"):
        raise ValueError(scope)
    embeddings = FrozenEmbeddings()
    alpha, grid = select_best_title_alpha_on_val(train, val)
    models = {}
    for variant in ((BOTH,) if scope == "loso" else (TITLE, BOTH)):
        models.update(fit_ml(train, alpha, variant, output, compact=True))
        if scope == "main" or (scope == "cv" and variant == BOTH):
            models.update(fit_dl(train, val, variant, output))
        models.update(fit_probe(train, val, variant, embeddings, output))

    features = val.drop(columns=["label_id", "label"], errors="ignore")
    probs = {name: m.validation_probabilities if m.validation_probabilities is not None else m.predict(features)
             for name, m in models.items()}
    evidence = {"alpha_grid": grid, "validation": {
        name: score(val.label_id, probs[name], m.threshold, m.group, name)[0]
        for name, m in models.items()}}
    if scope == "main":
        evidence["feature_ablation_on_val"] = validation_ablation(train, val, alpha)
    return models, configuration(models, alpha), evidence
