"""
Module Kiểm định Thống kê & Nghiên cứu Loại bỏ Thành phần (Ablation Study & Statistical Evaluation).
Xuất:
1. outputs/results/ablation_study.json
2. outputs/results/statistical_tests.json
   - 5-Fold StratifiedGroupKFold Cross-Validation trên toàn bộ tập dữ liệu sạch.
   - Paired Bootstrap Significance Test (10,000 lần lấy mẫu lại) trên tập Test độc lập.
   - Leave-One-Source-Out (LOSO) đánh giá khả năng khái quát hóa liên tòa soạn (loại trừ rò rỉ cụm).
"""

import os
import json
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack, csr_matrix
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from src.preprocess import HANDCRAFTED_FEATURE_COLS
from src.models_ml import TITLE_ONLY_HC_COLS, build_feature_matrices
from src.models_dl import (
    Vocabulary,
    ClickbaitDLDataset,
    BiLSTMClassifier,
    TextCNNClassifier,
    train_and_evaluate_dl_model,
    set_seed,
)


def _eval_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_clickbait": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_clickbait": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_clickbait": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_non_clickbait": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _fit_eval_lr_svm(
    X_tr, y_tr, X_va, y_va, X_te, y_te
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], np.ndarray, np.ndarray]:
    lr = LogisticRegression(class_weight="balanced", C=1.5, max_iter=1000, random_state=42).fit(X_tr, y_tr)
    svm = CalibratedClassifierCV(
        LinearSVC(class_weight="balanced", C=0.8, random_state=42, max_iter=3000), cv=5
    ).fit(X_tr, y_tr)
    va_lr = lr.predict_proba(X_va)[:, 1]
    te_lr = lr.predict_proba(X_te)[:, 1]
    va_svm = svm.predict_proba(X_va)[:, 1]
    te_svm = svm.predict_proba(X_te)[:, 1]
    return (
        _eval_binary(y_va, va_lr, 0.50),
        _eval_binary(y_va, va_svm, 0.50),
        _eval_binary(y_te, te_lr, 0.50),
        _eval_binary(y_te, te_svm, 0.50),
        va_lr,
        te_lr,
    )


def _paired_bootstrap(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    pred_a: np.ndarray,
    prob_b: np.ndarray,
    pred_b: np.ndarray,
    comparison_name: str,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)

    obs_mf1_a = float(f1_score(y_true, pred_a, average="macro", zero_division=0))
    obs_mf1_b = float(f1_score(y_true, pred_b, average="macro", zero_division=0))
    obs_f1cb_a = float(f1_score(y_true, pred_a, pos_label=1, zero_division=0))
    obs_f1cb_b = float(f1_score(y_true, pred_b, pos_label=1, zero_division=0))
    obs_auc_a = float(roc_auc_score(y_true, prob_a))
    obs_auc_b = float(roc_auc_score(y_true, prob_b))

    def _batch_f1(yt: np.ndarray, pr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tp = ((yt == 1) & (pr == 1)).sum(axis=1).astype(float)
        fp = ((yt == 0) & (pr == 1)).sum(axis=1).astype(float)
        fn = ((yt == 1) & (pr == 0)).sum(axis=1).astype(float)
        tn = ((yt == 0) & (pr == 0)).sum(axis=1).astype(float)
        d_pos = 2.0 * tp + fp + fn
        d_neg = 2.0 * tn + fn + fp
        f1_pos = np.divide(2.0 * tp, d_pos, out=np.zeros_like(tp), where=d_pos > 0)
        f1_neg = np.divide(2.0 * tn, d_neg, out=np.zeros_like(tn), where=d_neg > 0)
        return 0.5 * (f1_pos + f1_neg), f1_pos

    def _batch_auc(yt: np.ndarray, pb: np.ndarray) -> np.ndarray:
        ranks = rankdata(pb, method="average", axis=1)
        n1 = (yt == 1).sum(axis=1).astype(float)
        n0 = yt.shape[1] - n1
        sum_r = (ranks * (yt == 1)).sum(axis=1)
        denom = n1 * n0
        return np.divide(sum_r - n1 * (n1 + 1.0) / 2.0, denom, out=np.full_like(n1, 0.5), where=denom > 0)

    d_mf1_parts, d_f1cb_parts, d_auc_parts = [], [], []
    block = 2000
    for start in range(0, n_bootstrap, block):
        bs = min(block, n_bootstrap - start)
        idx = rng.integers(0, n, size=(bs, n))
        yt = y_true[idx]
        valid = ((yt == 1).sum(axis=1) > 0) & ((yt == 0).sum(axis=1) > 0)
        yt = yt[valid]
        idx_v = idx[valid]
        mf1_a, f1cb_a = _batch_f1(yt, pred_a[idx_v])
        mf1_b, f1cb_b = _batch_f1(yt, pred_b[idx_v])
        auc_a = _batch_auc(yt, prob_a[idx_v])
        auc_b = _batch_auc(yt, prob_b[idx_v])
        d_mf1_parts.append(mf1_a - mf1_b)
        d_f1cb_parts.append(f1cb_a - f1cb_b)
        d_auc_parts.append(auc_a - auc_b)

    d_mf1 = np.concatenate(d_mf1_parts)
    d_f1cb = np.concatenate(d_f1cb_parts)
    d_auc = np.concatenate(d_auc_parts)

    def _summarize(obs_a: float, obs_b: float, arr: np.ndarray) -> Dict[str, Any]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_val = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        p_val = min(max(p_val, 0.0), 1.0)
        return {
            "model_a": obs_a,
            "model_b": obs_b,
            "delta": float(obs_a - obs_b),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "p_value": round(p_val, 4),
            "significant_005": bool(p_val < 0.05),
        }

    return {
        "comparison": comparison_name,
        "n_samples": int(n),
        "n_bootstrap": int(n_bootstrap),
        "macro_f1": _summarize(obs_mf1_a, obs_mf1_b, d_mf1),
        "f1_clickbait": _summarize(obs_f1cb_a, obs_f1cb_b, d_f1cb),
        "roc_auc": _summarize(obs_auc_a, obs_auc_b, d_auc),
    }


def _train_dl_pair(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str,
    max_len: int,
    hc_cols: List[str],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y_train = train_df["label_id"].values
    y_val = val_df["label_id"].values
    y_test = test_df["label_id"].values
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    sc = StandardScaler()
    X_tr_hc = sc.fit_transform(train_df[hc_cols].fillna(0).values)
    X_va_hc = sc.transform(val_df[hc_cols].fillna(0).values)
    X_te_hc = sc.transform(test_df[hc_cols].fillna(0).values)

    vocab = Vocabulary(max_vocab_size=15000, min_freq=1)
    vocab.build_vocab(train_df[text_col].fillna("").tolist())

    X_tr_ids = np.array([vocab.encode(t, max_len=max_len) for t in train_df[text_col].fillna("")])
    X_va_ids = np.array([vocab.encode(t, max_len=max_len) for t in val_df[text_col].fillna("")])
    X_te_ids = np.array([vocab.encode(t, max_len=max_len) for t in test_df[text_col].fillna("")])

    tr_loader = torch.utils.data.DataLoader(ClickbaitDLDataset(X_tr_ids, X_tr_hc, y_train), batch_size=32, shuffle=True)
    va_loader = torch.utils.data.DataLoader(ClickbaitDLDataset(X_va_ids, X_va_hc, y_val), batch_size=64, shuffle=False)
    te_loader = torch.utils.data.DataLoader(ClickbaitDLDataset(X_te_ids, X_te_hc, y_test), batch_size=64, shuffle=False)

    set_seed(42)
    bilstm = BiLSTMClassifier(vocab_size=len(vocab), embedding_dim=128, hidden_dim=64, hc_dim=len(hc_cols), dropout=0.2)
    p_lstm, prob_lstm, _, _ = train_and_evaluate_dl_model(
        bilstm, tr_loader, va_loader, te_loader, y_val, y_test, pos_weight, device, epochs=18, lr=1.5e-3, patience=5
    )

    set_seed(42)
    textcnn = TextCNNClassifier(vocab_size=len(vocab), embedding_dim=128, num_filters=64, filter_sizes=(2, 3, 5), hc_dim=len(hc_cols), dropout=0.2)
    p_cnn, prob_cnn, _, _ = train_and_evaluate_dl_model(
        textcnn, tr_loader, va_loader, te_loader, y_val, y_test, pos_weight, device, epochs=18, lr=1.5e-3, patience=5
    )
    return p_lstm, prob_lstm, p_cnn, prob_cnn


def run_statistical_evaluation(
    data_dir: str = "data/processed",
    results_dir: str = "outputs/results",
    all_preds: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Chạy đầy đủ Ablation Study, 5-Fold StratifiedGroupKFold CV, Paired Bootstrap 10,000 và LOSO."""
    os.makedirs(results_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_df = pd.read_csv(os.path.join(data_dir, "full_processed.csv"), encoding="utf-8")
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), encoding="utf-8")
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"), encoding="utf-8")
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), encoding="utf-8")

    y_train = train_df["label_id"].values
    y_val = val_df["label_id"].values
    y_test = test_df["label_id"].values

    # Nạp cache embedding PhoBERT
    npz_path = os.path.join(results_dir, "phobert_embeddings_cache.npz")
    npz = np.load(npz_path, allow_pickle=True)
    ids_cache = [str(x) for x in npz["ids"]]
    id_to_idx = {aid: i for i, aid in enumerate(ids_cache)}
    emb_title_all = npz["emb_title"]
    emb_tl_all = npz["emb_title_lead"]

    def _get_emb(df_sub: pd.DataFrame, mat: np.ndarray) -> np.ndarray:
        return mat[[id_to_idx[str(aid)] for aid in df_sub["id"].astype(str).tolist()]]

    # Đọc kết quả tìm kiếm Validation từ val_hyperparameter_benchmarks.json
    val_bench_path = os.path.join(results_dir, "val_hyperparameter_benchmarks.json")
    with open(val_bench_path, "r", encoding="utf-8") as f:
        val_bench = json.load(f)

    alpha_grid = [
        {
            "alpha": r["alpha"],
            "val_lr_macro_f1": r["lr_val_macro_f1"],
            "val_lr_f1_cb": r["lr_val_f1_cb"],
            "val_lr_roc_auc": r["lr_val_roc_auc"],
            "val_svm_macro_f1": r["svm_val_macro_f1"],
            "val_svm_f1_cb": r["svm_val_f1_cb"],
            "val_svm_roc_auc": r["svm_val_roc_auc"],
            "val_avg_macro_f1": r["mean_val_macro_f1"],
        }
        for r in val_bench["alpha_grid_search_val"]
    ]
    best_alpha = max(alpha_grid, key=lambda x: x["val_avg_macro_f1"])["alpha"]

    # Lấy cấu hình Ensemble 4M & unconstrained tốt nhất trên Validation
    cfg_4m = next(c for c in val_bench["ensemble_comparison_configs"] if "Ràng buộc đủ 4 mô hình" in c["config_name"])
    cfg_unc = next(c for c in val_bench["ensemble_comparison_configs"] if "Không ràng buộc" in c["config_name"])
    w4 = [float(x) for x in cfg_4m["weights_str"].strip("()").split(",")]
    wu = [float(x) for x in cfg_unc["weights_str"].strip("()").split(",")]

    # =========================================================================
    # 1. FEATURE ABLATION STUDY ON VALIDATION (6 BƯỚC)
    # =========================================================================
    print("\n[ABLATION] Đang chạy 6 bước Feature Ablation trên tập Validation...", flush=True)
    tok_pat = r"(?u)\b\w[\w_]*\b|[?!\"']"

    # Bước 1: Raw TF-IDF (Only Title, chưa khử nhiễu & chưa tách từ)
    vec_raw = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, min_df=2, token_pattern=tok_pat)
    X_tr_raw = vec_raw.fit_transform(train_df["title"].fillna(""))
    X_va_raw = vec_raw.transform(val_df["title"].fillna(""))
    X_te_raw = vec_raw.transform(test_df["title"].fillna(""))
    v_lr1, v_svm1, t_lr1, t_svm1, _, _ = _fit_eval_lr_svm(X_tr_raw, y_train, X_va_raw, y_val, X_te_raw, y_test)

    # Bước 2: Cleaned + PyVi TF-IDF (Only Title, chưa có HC)
    vec_cln = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, min_df=2, token_pattern=tok_pat)
    X_tr_cln = vec_cln.fit_transform(train_df["input_option_a"].fillna(""))
    X_va_cln = vec_cln.transform(val_df["input_option_a"].fillna(""))
    X_te_cln = vec_cln.transform(test_df["input_option_a"].fillna(""))
    v_lr2, v_svm2, t_lr2, t_svm2, _, _ = _fit_eval_lr_svm(X_tr_cln, y_train, X_va_cln, y_val, X_te_cln, y_test)

    # Bước 3: Cleaned + PyVi TF-IDF + 10 Đặc trưng thủ công (Only Title)
    X_tr_a, X_va_a, X_te_a, _, _, _, _ = build_feature_matrices(train_df, val_df, test_df, "input_option_a", title_alpha=best_alpha)
    v_lr3, v_svm3, t_lr3, t_svm3, _, _ = _fit_eval_lr_svm(X_tr_a, y_train, X_va_a, y_val, X_te_a, y_test)

    # Bước 4: Single Concat TF-IDF (Title + Lead chung 1 không gian 10,000 chiều)
    vec_sc = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, min_df=2, token_pattern=tok_pat)
    X_tr_sc = vec_sc.fit_transform(train_df["input_option_b"].fillna(""))
    X_va_sc = vec_sc.transform(val_df["input_option_b"].fillna(""))
    X_te_sc = vec_sc.transform(test_df["input_option_b"].fillna(""))
    v_lr4, v_svm4, t_lr4, t_svm4, _, te_lr_sc = _fit_eval_lr_svm(X_tr_sc, y_train, X_va_sc, y_val, X_te_sc, y_test)

    # Bước 5: Asymmetric Dual TF-IDF (10k + 6k * alpha, chưa HC)
    vec_t = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True, min_df=2, token_pattern=tok_pat)
    X_tr_t = vec_t.fit_transform(train_df["title_seg"].fillna("")) * best_alpha
    X_va_t = vec_t.transform(val_df["title_seg"].fillna("")) * best_alpha
    X_te_t = vec_t.transform(test_df["title_seg"].fillna("")) * best_alpha
    X_tr_d5 = hstack([X_tr_sc, X_tr_t], format="csr")
    X_va_d5 = hstack([X_va_sc, X_va_t], format="csr")
    X_te_d5 = hstack([X_te_sc, X_te_t], format="csr")
    v_lr5, v_svm5, t_lr5, t_svm5, _, _ = _fit_eval_lr_svm(X_tr_d5, y_train, X_va_d5, y_val, X_te_d5, y_test)

    # Bước 6: Full Proposed (Dual TF-IDF + 12 HC)
    X_tr_b, X_va_b, X_te_b, _, _, _, _ = build_feature_matrices(train_df, val_df, test_df, "input_option_b", title_alpha=best_alpha)
    v_lr6, v_svm6, t_lr6, t_svm6, _, _ = _fit_eval_lr_svm(X_tr_b, y_train, X_va_b, y_val, X_te_b, y_test)

    feature_ablation = [
        {"step": "Bước 1: Raw TF-IDF (Only Title, chưa khử nhiễu & chưa tách từ)", "mode": "raw_title", "n_features": int(X_tr_raw.shape[1]), "val_lr": v_lr1, "val_svm": v_svm1, "test_lr": t_lr1, "test_svm": t_svm1},
        {"step": "Bước 2: Cleaned + PyVi TF-IDF (Only Title, chưa có đặc trưng thủ công)", "mode": "clean_title_no_hc", "n_features": int(X_tr_cln.shape[1]), "val_lr": v_lr2, "val_svm": v_svm2, "test_lr": t_lr2, "test_svm": t_svm2},
        {"step": "Bước 3: Cleaned + PyVi TF-IDF + 10 Đặc trưng thủ công (Only Title)", "mode": "clean_title_with_hc", "n_features": int(X_tr_a.shape[1]), "val_lr": v_lr3, "val_svm": v_svm3, "test_lr": t_lr3, "test_svm": t_svm3},
        {"step": "Bước 4: Single Concat TF-IDF (Title + Lead chung 1 không gian 10,000 chiều)", "mode": "single_concat_no_hc", "n_features": int(X_tr_sc.shape[1]), "val_lr": v_lr4, "val_svm": v_svm4, "test_lr": t_lr4, "test_svm": t_svm4},
        {"step": f"Bước 5: Asymmetric Dual TF-IDF (10,000d Title+Lead + 6,000d Title×{best_alpha:.2f}, chưa HC)", "mode": "dual_no_hc", "n_features": int(X_tr_d5.shape[1]), "val_lr": v_lr5, "val_svm": v_svm5, "test_lr": t_lr5, "test_svm": t_svm5},
        {"step": "Bước 6: Full Proposed (Asymmetric Dual TF-IDF 16,000d + 12 Đặc trưng thủ công)", "mode": "dual_full", "n_features": int(X_tr_b.shape[1]), "val_lr": v_lr6, "val_svm": v_svm6, "test_lr": t_lr6, "test_svm": t_svm6},
    ]

    # PhoBERT Val Tuning summary
    c_candidates = [0.001, 0.002, 0.005, 0.008, 0.01, 0.02, 0.05, 0.1]
    th_candidates = np.round(np.linspace(0.35, 0.65, 31), 2)
    phobert_val_tuning = {}
    phobert_eval_cache = {}

    for label_mode, mat, hc_cols in [
        ("Only Title", emb_title_all, TITLE_ONLY_HC_COLS),
        ("Title + Lead", emb_tl_all, HANDCRAFTED_FEATURE_COLS),
    ]:
        hc_sc = StandardScaler()
        sc_pb = StandardScaler()
        X_tr_pb = sc_pb.fit_transform(np.hstack([_get_emb(train_df, mat), hc_sc.fit_transform(train_df[hc_cols].fillna(0).values)]))
        X_va_pb = sc_pb.transform(np.hstack([_get_emb(val_df, mat), hc_sc.transform(val_df[hc_cols].fillna(0).values)]))
        X_te_pb = sc_pb.transform(np.hstack([_get_emb(test_df, mat), hc_sc.transform(test_df[hc_cols].fillna(0).values)]))
        grid = []
        best_f1, best_c, best_th, best_head = -1.0, 0.005, 0.50, None
        best_va_p, best_te_p = None, None
        for c_val in c_candidates:
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr_pb, y_train)
            vp = clf.predict_proba(X_va_pb)[:, 1]
            grid.append({
                "C": c_val,
                "val_macro_f1_at_05": float(f1_score(y_val, (vp >= 0.50).astype(int), average="macro", zero_division=0)),
                "val_roc_auc": float(roc_auc_score(y_val, vp)),
            })
            for th in th_candidates:
                mf1 = float(f1_score(y_val, (vp >= th).astype(int), average="macro", zero_division=0))
                if mf1 > best_f1:
                    best_f1, best_c, best_th, best_head = mf1, c_val, float(th), clf
                    best_va_p = vp
                    best_te_p = clf.predict_proba(X_te_pb)[:, 1]
        phobert_val_tuning[label_mode] = {
            "best_C": float(best_c),
            "best_threshold": float(best_th),
            "best_val_macro_f1": float(best_f1),
            "grid": grid,
        }
        phobert_eval_cache[label_mode] = (best_va_p, best_te_p, best_th)

    # Input Ablation (Only Title vs Title + Lead)
    _, _, _, _ = None, None, None, None
    input_ablation = [
        {
            "model": "TF-IDF + Logistic Regression",
            "val_only_title_macro_f1": v_lr3["macro_f1"],
            "val_title_lead_macro_f1": v_lr6["macro_f1"],
            "val_delta_macro_f1": v_lr6["macro_f1"] - v_lr3["macro_f1"],
            "val_only_title_roc_auc": v_lr3["roc_auc"],
            "val_title_lead_roc_auc": v_lr6["roc_auc"],
            "val_delta_roc_auc": v_lr6["roc_auc"] - v_lr3["roc_auc"],
            "test_only_title_macro_f1": t_lr3["macro_f1"],
            "test_title_lead_macro_f1": t_lr6["macro_f1"],
            "test_delta_macro_f1": t_lr6["macro_f1"] - t_lr3["macro_f1"],
            "test_only_title_roc_auc": t_lr3["roc_auc"],
            "test_title_lead_roc_auc": t_lr6["roc_auc"],
        },
        {
            "model": "TF-IDF + Linear SVM",
            "val_only_title_macro_f1": v_svm3["macro_f1"],
            "val_title_lead_macro_f1": v_svm6["macro_f1"],
            "val_delta_macro_f1": v_svm6["macro_f1"] - v_svm3["macro_f1"],
            "val_only_title_roc_auc": v_svm3["roc_auc"],
            "val_title_lead_roc_auc": v_svm6["roc_auc"],
            "val_delta_roc_auc": v_svm6["roc_auc"] - v_svm3["roc_auc"],
            "test_only_title_macro_f1": t_svm3["macro_f1"],
            "test_title_lead_macro_f1": t_svm6["macro_f1"],
            "test_delta_macro_f1": t_svm6["macro_f1"] - t_svm3["macro_f1"],
            "test_only_title_roc_auc": t_svm3["roc_auc"],
            "test_title_lead_roc_auc": t_svm6["roc_auc"],
        },
        {
            "model": "PhoBERT-base-v2",
            "val_only_title_macro_f1": phobert_val_tuning["Only Title"]["best_val_macro_f1"],
            "val_title_lead_macro_f1": phobert_val_tuning["Title + Lead"]["best_val_macro_f1"],
            "val_delta_macro_f1": phobert_val_tuning["Title + Lead"]["best_val_macro_f1"] - phobert_val_tuning["Only Title"]["best_val_macro_f1"],
            "val_only_title_roc_auc": float(roc_auc_score(y_val, phobert_eval_cache["Only Title"][0])),
            "val_title_lead_roc_auc": float(roc_auc_score(y_val, phobert_eval_cache["Title + Lead"][0])),
            "val_delta_roc_auc": float(roc_auc_score(y_val, phobert_eval_cache["Title + Lead"][0]) - roc_auc_score(y_val, phobert_eval_cache["Only Title"][0])),
            "test_only_title_macro_f1": float(f1_score(y_test, (phobert_eval_cache["Only Title"][1] >= phobert_eval_cache["Only Title"][2]).astype(int), average="macro")),
            "test_title_lead_macro_f1": float(f1_score(y_test, (phobert_eval_cache["Title + Lead"][1] >= phobert_eval_cache["Title + Lead"][2]).astype(int), average="macro")),
            "test_delta_macro_f1": float(
                f1_score(y_test, (phobert_eval_cache["Title + Lead"][1] >= phobert_eval_cache["Title + Lead"][2]).astype(int), average="macro")
                - f1_score(y_test, (phobert_eval_cache["Only Title"][1] >= phobert_eval_cache["Only Title"][2]).astype(int), average="macro")
            ),
            "test_only_title_roc_auc": float(roc_auc_score(y_test, phobert_eval_cache["Only Title"][1])),
            "test_title_lead_roc_auc": float(roc_auc_score(y_test, phobert_eval_cache["Title + Lead"][1])),
        },
    ]

    ablation_study = {
        "evaluation_protocol": (
            f"All feature ablations, alpha grid search, PhoBERT C/threshold tuning, and Ensemble weight optimization "
            f"are performed strictly on the Validation set (val.csv, n={len(val_df)}). "
            f"Test set (test.csv, n={len(test_df)}) is held out for final reporting."
        ),
        "alpha_grid_search_val": alpha_grid,
        "selected_alpha": float(best_alpha),
        "best_alpha_on_val": float(best_alpha),
        "feature_ablation_on_val": feature_ablation,
        "input_ablation_on_val": input_ablation,
        "phobert_val_tuning": phobert_val_tuning,
        "ensemble_val_optimization": {
            "best_4model_weights": {"svm": w4[0], "lr": w4[1], "bilstm": w4[2], "textcnn": w4[3]},
            "best_4model_threshold": 0.5,
            "best_4model_val_macro_f1": cfg_4m["val_macro_f1"],
            "best_4model_val_roc_auc": cfg_4m["val_roc_auc"],
            "best_unconstrained_weights": {"svm": wu[0], "lr": wu[1], "bilstm": wu[2], "textcnn": wu[3]},
            "best_unconstrained_threshold": 0.5,
            "best_unconstrained_val_macro_f1": cfg_unc["val_macro_f1"],
        },
    }
    with open(os.path.join(results_dir, "ablation_study.json"), "w", encoding="utf-8") as f:
        json.dump(ablation_study, f, ensure_ascii=False, indent=2)

    # =========================================================================
    # 2. 5-FOLD STRATIFIEDGROUPKFOLD CROSS-VALIDATION (TOÀN TẬP SẠCH)
    # =========================================================================
    print("[STAT TESTS] Đang chạy kiểm định chéo 5-Fold StratifiedGroupKFold...", flush=True)
    sgkf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_records: Dict[str, List[Dict[str, Any]]] = {
        "TF-IDF + Naive Bayes (Title + Lead)": [],
        "TF-IDF + Logistic Regression (Only Title)": [],
        "TF-IDF + Logistic Regression (Title + Lead)": [],
        "TF-IDF + Linear SVM (Title + Lead)": [],
        "TF-IDF + Random Forest (Title + Lead)": [],
        "TF-IDF + XGBoost (Title + Lead)": [],
        "BiLSTM (Title + Lead)": [],
        "TextCNN (Title + Lead)": [],
        "PhoBERT-base-v2 (Only Title)": [],
        "PhoBERT-base-v2 (Title + Lead)": [],
        "Hybrid Ensemble (Title + Lead)": [],
    }

    for fold_idx, (tr_idx, te_idx) in enumerate(sgkf5.split(full_df, full_df["label_id"], full_df["group_id"]), 1):
        tr_f = full_df.iloc[tr_idx].reset_index(drop=True)
        te_f = full_df.iloc[te_idx].reset_index(drop=True)

        # Inner validation (15% nhóm trong tr_f) để chọn threshold cho DL/PhoBERT không rò rỉ te_f
        inner_sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42 + fold_idx)
        in_tr_idx, in_va_idx = next(inner_sgkf.split(tr_f, tr_f["label_id"], tr_f["group_id"]))
        in_tr = tr_f.iloc[in_tr_idx].reset_index(drop=True)
        in_va = tr_f.iloc[in_va_idx].reset_index(drop=True)

        yf_tr = tr_f["label_id"].values
        yf_te = te_f["label_id"].values
        pos_w = float((yf_tr == 0).sum() / max((yf_tr == 1).sum(), 1))

        # Only Title LR
        X_tr_ot, _, X_te_ot, _, _, _, _ = build_feature_matrices(tr_f, te_f, te_f, "input_option_a", title_alpha=best_alpha)
        lr_ot = LogisticRegression(class_weight="balanced", C=1.5, max_iter=1000, random_state=42).fit(X_tr_ot, yf_tr)
        cv_records["TF-IDF + Logistic Regression (Only Title)"].append(_eval_binary(yf_te, lr_ot.predict_proba(X_te_ot)[:, 1], 0.50))

        # Title + Lead ML
        X_tr_tl, _, X_te_tl, _, _, _, _ = build_feature_matrices(tr_f, te_f, te_f, "input_option_b", title_alpha=best_alpha)
        nb = MultinomialNB(alpha=0.5).fit(X_tr_tl, yf_tr)
        lr_tl = LogisticRegression(class_weight="balanced", C=1.5, max_iter=1000, random_state=42).fit(X_tr_tl, yf_tr)
        svm_tl = CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=0.8, random_state=42, max_iter=3000), cv=5).fit(X_tr_tl, yf_tr)
        rf_tl = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=42, n_jobs=-1).fit(X_tr_tl, yf_tr)

        p_lr_tl = lr_tl.predict_proba(X_te_tl)[:, 1]
        p_svm_tl = svm_tl.predict_proba(X_te_tl)[:, 1]

        cv_records["TF-IDF + Naive Bayes (Title + Lead)"].append(_eval_binary(yf_te, nb.predict_proba(X_te_tl)[:, 1], 0.50))
        cv_records["TF-IDF + Logistic Regression (Title + Lead)"].append(_eval_binary(yf_te, p_lr_tl, 0.50))
        cv_records["TF-IDF + Linear SVM (Title + Lead)"].append(_eval_binary(yf_te, p_svm_tl, 0.50))
        cv_records["TF-IDF + Random Forest (Title + Lead)"].append(_eval_binary(yf_te, rf_tl.predict_proba(X_te_tl)[:, 1], 0.50))

        if HAS_XGB:
            xgb_tl = XGBClassifier(
                n_estimators=250, max_depth=6, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85,
                scale_pos_weight=pos_w, eval_metric="logloss", random_state=42, n_jobs=-1,
            ).fit(X_tr_tl, yf_tr)
            cv_records["TF-IDF + XGBoost (Title + Lead)"].append(_eval_binary(yf_te, xgb_tl.predict_proba(X_te_tl)[:, 1], 0.50))

        # DL (train trên in_tr, early stop trên in_va, eval trên te_f)
        p_lstm, prob_lstm, p_cnn, prob_cnn = _train_dl_pair(in_tr, in_va, te_f, "input_option_b", 128, HANDCRAFTED_FEATURE_COLS, device)
        cv_records["BiLSTM (Title + Lead)"].append({
            **_eval_binary(yf_te, prob_lstm, 0.50),
            "accuracy": float(accuracy_score(yf_te, p_lstm)),
            "precision_clickbait": float(precision_score(yf_te, p_lstm, pos_label=1, zero_division=0)),
            "recall_clickbait": float(recall_score(yf_te, p_lstm, pos_label=1, zero_division=0)),
            "f1_clickbait": float(f1_score(yf_te, p_lstm, pos_label=1, zero_division=0)),
            "macro_f1": float(f1_score(yf_te, p_lstm, average="macro", zero_division=0)),
        })
        cv_records["TextCNN (Title + Lead)"].append({
            **_eval_binary(yf_te, prob_cnn, 0.50),
            "accuracy": float(accuracy_score(yf_te, p_cnn)),
            "precision_clickbait": float(precision_score(yf_te, p_cnn, pos_label=1, zero_division=0)),
            "recall_clickbait": float(recall_score(yf_te, p_cnn, pos_label=1, zero_division=0)),
            "f1_clickbait": float(f1_score(yf_te, p_cnn, pos_label=1, zero_division=0)),
            "macro_f1": float(f1_score(yf_te, p_cnn, average="macro", zero_division=0)),
        })

        # Hybrid Ensemble dùng trọng số w4 tối ưu trên Val
        p_ens = w4[0] * p_svm_tl + w4[1] * p_lr_tl + w4[2] * prob_lstm + w4[3] * prob_cnn
        cv_records["Hybrid Ensemble (Title + Lead)"].append(_eval_binary(yf_te, p_ens, 0.50))

        # PhoBERT Linear Probe (dùng cache embedding + C & threshold đã chọn ở Val)
        for pb_key, mat, hc_cols, c_pb, th_pb in [
            ("PhoBERT-base-v2 (Only Title)", emb_title_all, TITLE_ONLY_HC_COLS, phobert_val_tuning["Only Title"]["best_C"], phobert_val_tuning["Only Title"]["best_threshold"]),
            ("PhoBERT-base-v2 (Title + Lead)", emb_tl_all, HANDCRAFTED_FEATURE_COLS, phobert_val_tuning["Title + Lead"]["best_C"], phobert_val_tuning["Title + Lead"]["best_threshold"]),
        ]:
            hc_sc = StandardScaler()
            sc_pb = StandardScaler()
            X_tr_pb = sc_pb.fit_transform(np.hstack([_get_emb(tr_f, mat), hc_sc.fit_transform(tr_f[hc_cols].fillna(0).values)]))
            X_te_pb = sc_pb.transform(np.hstack([_get_emb(te_f, mat), hc_sc.transform(te_f[hc_cols].fillna(0).values)]))
            clf_pb = LogisticRegression(C=c_pb, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr_pb, yf_tr)
            cv_records[pb_key].append(_eval_binary(yf_te, clf_pb.predict_proba(X_te_pb)[:, 1], th_pb))

        print(f"  -> Xong Fold {fold_idx}/5", flush=True)

    cv_summary = []
    for m_name, folds in cv_records.items():
        if not folds:
            continue
        item = {"model": m_name, "n_folds": len(folds)}
        for metric in ["accuracy", "precision_clickbait", "recall_clickbait", "f1_clickbait", "macro_f1", "roc_auc"]:
            vals = [f[metric] for f in folds]
            item[f"{metric}_mean"] = float(np.mean(vals))
            item[f"{metric}_std"] = float(np.std(vals, ddof=0))
        item["folds"] = folds
        cv_summary.append(item)

    # =========================================================================
    # 3. PAIRED BOOTSTRAP SIGNIFICANCE TEST (10,000 LẦN) TRÊN TEST SET
    # =========================================================================
    print("[STAT TESTS] Đang chạy Paired Bootstrap 10,000 lần trên Test set...", flush=True)
    # Lấy predictions trên test_df (nếu chưa truyền đủ từ run_pipeline, dùng các mảng đã tính)
    def _pred_pair(key: str, fallback_prob: np.ndarray, th: float = 0.50) -> Tuple[np.ndarray, np.ndarray]:
        if all_preds and key in all_preds:
            return all_preds[key]["y_prob"], all_preds[key]["y_pred"]
        return fallback_prob, (fallback_prob >= th).astype(int)

    _, te_lr_ot_p = _fit_eval_lr_svm(X_tr_a, y_train, X_va_a, y_val, X_te_a, y_test)[4:6]
    lr_b_fit = LogisticRegression(class_weight="balanced", C=1.5, max_iter=1000, random_state=42).fit(X_tr_b, y_train)
    svm_b_fit = CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=0.8, random_state=42, max_iter=3000), cv=5).fit(X_tr_b, y_train)
    svm_a_fit = CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=0.8, random_state=42, max_iter=3000), cv=5).fit(X_tr_a, y_train)

    p_lr_tl, y_lr_tl = _pred_pair("TF-IDF + Logistic Regression (Title + Lead)", lr_b_fit.predict_proba(X_te_b)[:, 1])
    p_lr_ot, y_lr_ot = _pred_pair("TF-IDF + Logistic Regression (Only Title)", te_lr_ot_p)
    p_svm_tl, y_svm_tl = _pred_pair("TF-IDF + Linear SVM (Title + Lead)", svm_b_fit.predict_proba(X_te_b)[:, 1])
    p_svm_ot, y_svm_ot = _pred_pair("TF-IDF + Linear SVM (Only Title)", svm_a_fit.predict_proba(X_te_a)[:, 1])
    p_pb_tl, y_pb_tl = _pred_pair("PhoBERT-base-v2 (Title + Lead)", phobert_eval_cache["Title + Lead"][1], phobert_eval_cache["Title + Lead"][2])
    p_ens, y_ens = _pred_pair("Hybrid Ensemble (Title + Lead)", p_lr_tl)

    bootstrap_results = {
        "dual_tfidf_vs_only_title_lr": _paired_bootstrap(
            y_test, p_lr_tl, y_lr_tl, p_lr_ot, y_lr_ot,
            "Dual TF-IDF (Title + Lead) vs. Chỉ dùng tiêu đề (Only Title) [Logistic Regression]"
        ),
        "dual_tfidf_vs_only_title_svm": _paired_bootstrap(
            y_test, p_svm_tl, y_svm_tl, p_svm_ot, y_svm_ot,
            "Dual TF-IDF (Title + Lead) vs. Chỉ dùng tiêu đề (Only Title) [Linear SVM]"
        ),
        "dual_tfidf_vs_single_concat_lr": _paired_bootstrap(
            y_test, p_lr_tl, y_lr_tl, te_lr_sc, (te_lr_sc >= 0.50).astype(int),
            "Asymmetric Dual TF-IDF vs. Single Concat TF-IDF [Logistic Regression]"
        ),
        "lr_vs_phobert": _paired_bootstrap(
            y_test, p_lr_tl, y_lr_tl, p_pb_tl, y_pb_tl,
            "TF-IDF + Logistic Regression (Title + Lead) vs. PhoBERT-base-v2 (Title + Lead)"
        ),
        "ensemble_vs_lr": _paired_bootstrap(
            y_test, p_ens, y_ens, p_lr_tl, y_lr_tl,
            "Hybrid Ensemble (Title + Lead) vs. TF-IDF + Logistic Regression (Title + Lead)"
        ),
    }

    # =========================================================================
    # 4. LEAVE-ONE-SOURCE-OUT (LOSO) CROSS-SOURCE GENERALIZATION
    # =========================================================================
    print("[STAT TESTS] Đang chạy Leave-One-Source-Out trên 8 nguồn báo...", flush=True)
    loso_results = []
    c_pb_tl = phobert_val_tuning["Title + Lead"]["best_C"]
    th_pb_tl = phobert_val_tuning["Title + Lead"]["best_threshold"]

    for src_name in full_df["source"].value_counts().index.tolist():
        te_s = full_df[full_df["source"] == src_name].reset_index(drop=True)
        te_groups = set(te_s["group_id"].tolist())
        # Loại bỏ các cụm bài đăng lại liên nguồn khỏi tập train để đánh giá công bằng
        tr_s = full_df[(full_df["source"] != src_name) & (~full_df["group_id"].isin(te_groups))].reset_index(drop=True)

        ys_tr = tr_s["label_id"].values
        ys_te = te_s["label_id"].values
        X_tr_s, _, X_te_s, _, _, _, _ = build_feature_matrices(tr_s, te_s, te_s, "input_option_b", title_alpha=best_alpha)

        lr_s = LogisticRegression(class_weight="balanced", C=1.5, max_iter=1000, random_state=42).fit(X_tr_s, ys_tr)
        svm_s = CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=0.8, random_state=42, max_iter=3000), cv=5).fit(X_tr_s, ys_tr)

        m_lr = _eval_binary(ys_te, lr_s.predict_proba(X_te_s)[:, 1], 0.50)
        m_svm = _eval_binary(ys_te, svm_s.predict_proba(X_te_s)[:, 1], 0.50)

        hc_sc = StandardScaler()
        sc_pb = StandardScaler()
        X_tr_pb = sc_pb.fit_transform(np.hstack([_get_emb(tr_s, emb_tl_all), hc_sc.fit_transform(tr_s[HANDCRAFTED_FEATURE_COLS].fillna(0).values)]))
        X_te_pb = sc_pb.transform(np.hstack([_get_emb(te_s, emb_tl_all), hc_sc.transform(te_s[HANDCRAFTED_FEATURE_COLS].fillna(0).values)]))
        pb_s = LogisticRegression(C=c_pb_tl, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr_pb, ys_tr)
        m_pb = _eval_binary(ys_te, pb_s.predict_proba(X_te_pb)[:, 1], th_pb_tl)

        loso_results.append({
            "source": src_name,
            "n_test": int(len(te_s)),
            "n_train": int(len(tr_s)),
            "clickbait_count": int(ys_te.sum()),
            "non_clickbait_count": int((ys_te == 0).sum()),
            "clickbait_ratio": float(ys_te.mean()),
            "lr_accuracy": m_lr["accuracy"],
            "lr_f1_cb": m_lr["f1_clickbait"],
            "lr_macro_f1": m_lr["macro_f1"],
            "lr_roc_auc": m_lr["roc_auc"],
            "svm_accuracy": m_svm["accuracy"],
            "svm_f1_cb": m_svm["f1_clickbait"],
            "svm_macro_f1": m_svm["macro_f1"],
            "svm_roc_auc": m_svm["roc_auc"],
            "phobert_accuracy": m_pb["accuracy"],
            "phobert_f1_cb": m_pb["f1_clickbait"],
            "phobert_macro_f1": m_pb["macro_f1"],
            "phobert_roc_auc": m_pb["roc_auc"],
        })

    statistical_tests = {
        "cv_5fold_grouped": cv_summary,
        "paired_bootstrap_test": bootstrap_results,
        "leave_one_source_out": loso_results,
    }
    with open(os.path.join(results_dir, "statistical_tests.json"), "w", encoding="utf-8") as f:
        json.dump(statistical_tests, f, ensure_ascii=False, indent=2)

    print(f"[STAT TESTS] Đã lưu ablation_study.json và statistical_tests.json vào {results_dir}/.")
    return ablation_study, statistical_tests


if __name__ == "__main__":
    run_statistical_evaluation()
