"""
Module huấn luyện và đánh giá Nhóm 1: Các mô hình Học máy truyền thống (Baseline ML Models).
Bao gồm:
- Trích xuất đặc trưng: TF-IDF (ngram_range=(1, 2), max_features=10000) kết hợp (Concatenate) với Hand-crafted features (độ dài tiêu đề, dấu ?, dấu !, dấu ngoặc kép, số lượng chữ số, ALL CAPS...).
- Các thuật toán:
  1. Multinomial Naive Bayes
  2. Logistic Regression (class_weight='balanced')
  3. Linear Support Vector Machine (LinearSVC + CalibratedClassifierCV)
  4. Random Forest & XGBoost
- Trích xuất Feature Importance (Top 20 n-grams hướng về Clickbait và Top 20 n-grams hướng về Non-Clickbait).
"""

import time
import joblib
from typing import Dict, List, Tuple, Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, roc_auc_score
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from src.preprocess import HANDCRAFTED_FEATURE_COLS
from src.evaluate import plot_feature_importance
from src.research import BOTH, TITLE, LR, SVM, Fitted, grouped_splits, write_json

TITLE_ONLY_HC_COLS = [c for c in HANDCRAFTED_FEATURE_COLS if not c.startswith("lead_")]
A, B = "input_option_a", "input_option_b"


class Features(TransformerMixin, BaseEstimator):
    """Fit riêng cả trong từng fold hiệu chuẩn SVM."""
    def __init__(self, column=B, alpha=1., dual=True, hc=True):
        self.column = column
        self.alpha = alpha
        self.dual = dual
        self.hc = hc

    def fit(self, frame, y=None):
        def vectorizer(column, limit):
            return TfidfVectorizer(
                ngram_range=(1, 2), max_features=limit, sublinear_tf=True,
                min_df=2, token_pattern=r"(?u)\b\w[\w_]*\b|[?!\"']",
            ).fit(frame[column].fillna(""))

        self.shared = vectorizer(self.column, 10000)
        self.names = self.shared.get_feature_names_out().tolist()
        self.title = vectorizer("title_seg", 6000) if self.dual and self.column == B else None
        if self.title is not None:
            self.names.extend(f"[TITLE]_{w}" for w in self.title.get_feature_names_out())
        self.cols = (TITLE_ONLY_HC_COLS if self.column == A else HANDCRAFTED_FEATURE_COLS) if self.hc else []
        if self.cols:
            self.scaler = MinMaxScaler().fit(frame[self.cols].fillna(0))
            self.names.extend(f"[HC]_{c}" for c in self.cols)
        return self

    def transform(self, frame):
        parts = [self.shared.transform(frame[self.column].fillna(""))]
        if self.title is not None:
            parts.append(self.title.transform(frame.title_seg.fillna("")) * self.alpha)
        if self.cols:
            parts.append(csr_matrix(self.scaler.transform(frame[self.cols].fillna(0))))
        return hstack(parts, format="csr")


def logistic():
    return LogisticRegression(class_weight="balanced", C=1.5, max_iter=1000, random_state=42)


def calibrated_svm(train, features):
    base = make_pipeline(features, LinearSVC(class_weight="balanced", C=0.8, random_state=42, max_iter=3000))
    return CalibratedClassifierCV(base, cv=list(grouped_splits(train, 5)), ensemble=True)


def select_best_title_alpha_on_val(train_df, val_df, candidates=(.5, .75, 1., 1.25, 1.5, 1.75, 2.)):
    records = []
    for alpha in candidates:
        lr = make_pipeline(Features(alpha=alpha), logistic()).fit(train_df, train_df.label_id)
        p = lr.predict_proba(val_df)[:, 1]
        records.append(dict(alpha=alpha, val_macro_f1=float(f1_score(val_df.label_id, p >= .5, average="macro")),
                            val_roc_auc=float(roc_auc_score(val_df.label_id, p))))
    return max(records, key=lambda r: r["val_macro_f1"])["alpha"], records


def extract_top_features(
    coef: np.ndarray,
    feature_names: List[str],
    top_k: int = 20,
    only_ngrams: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Trích xuất Top K đặc trưng có trọng số dương lớn nhất (Clickbait)
    và Top K đặc trưng có trọng số âm lớn nhất (Non-Clickbait).
    """
    weights = coef.flatten()
    best_by_token: Dict[str, float] = {}
    for name, w in zip(feature_names, weights):
        if only_ngrams and (name.startswith("[HC]_") or name in ("sep", "[TITLE]_sep")):
            continue
        clean_name = name.replace("[TITLE]_", "")
        if clean_name not in best_by_token or abs(float(w)) > abs(best_by_token[clean_name]):
            best_by_token[clean_name] = float(w)

    pairs = list(best_by_token.items())
    pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)
    top_pos = [{"feature": k, "weight": v} for k, v in pairs_sorted[:top_k]]
    top_neg = [{"feature": k, "weight": v} for k, v in sorted(pairs, key=lambda x: x[1])[:top_k]]
    return top_pos, top_neg



def fit_ml(train, alpha, variant, output=None, compact=False):
    column = A if variant == TITLE else B
    estimators = {LR: logistic(), SVM: calibrated_svm(train, Features(column, alpha))}
    if column == B and not compact:
        estimators.update({
            "TF-IDF + Naive Bayes": MultinomialNB(alpha=.5),
            "TF-IDF + Random Forest": RandomForestClassifier(
                n_estimators=300, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        })
        if HAS_XGB:
            y = train.label_id
            estimators["TF-IDF + XGBoost"] = XGBClassifier(
                n_estimators=250, max_depth=6, learning_rate=.08, subsample=.85, colsample_bytree=.85,
                scale_pos_weight=float((y == 0).sum() / (y == 1).sum()), eval_metric="logloss",
                random_state=42, n_jobs=-1)

    result = {}
    for name, clf in estimators.items():
        start = time.perf_counter()
        model = clf if name == SVM else make_pipeline(Features(column, alpha), clf)
        model.fit(train, train.label_id)
        settings = dict(column=column, hc=TITLE_ONLY_HC_COLS if column == A else HANDCRAFTED_FEATURE_COLS,
                        shared_limit=10000,
                        title_limit=6000 if column == B else 0, alpha=alpha if column == B else None,
                        min_df=2, ngram_range=[1, 2], sublinear_tf=True)
        if name == SVM:
            settings["calibration"] = "5-fold StratifiedGroupKFold, per-fold features"
        result[f"{name} ({variant})"] = Fitted(
            "Baseline (ML)", lambda frame, m=model: m.predict_proba(frame)[:, 1],
            .5, settings, time.perf_counter() - start)
        if output and column == B and name == LR:
            pos, neg = extract_top_features(clf.coef_, model.steps[0][1].names)
            write_json(output / "feature_importance.json", {"logistic_regression": {
                "top_20_clickbait_ngrams": pos, "top_20_non_clickbait_ngrams": neg}})
            plot_feature_importance(pos, neg, figures_dir=str(output / "figures"))
        if output and column == B and name == SVM:
            joblib.dump(model, output / "research_svm.joblib")
    return result
