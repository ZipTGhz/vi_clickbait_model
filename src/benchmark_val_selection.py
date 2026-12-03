"""
Module thực thi và xuất kết quả Benchmark chi tiết cho quy trình chọn cấu hình trên tập Validation (val.csv, n=505):
1. Tìm kiếm lưới (Grid Search) hệ số nhân nhánh Tiêu đề alpha in {0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00}
   trên tập Validation cho cả TF-IDF + Logistic Regression và TF-IDF + Linear SVM.
   Xuất đầy đủ: Accuracy, Precision(CB), Recall(CB), F1(CB), F1(Non-CB), Macro-F1, ROC-AUC, Log-Loss,
   và Confusion Matrix [TN, FP / FN, TP] ra file CSV, Markdown và JSON.
2. Tìm kiếm lưới trên đơn hình (Simplex Grid Search, bước nhảy 0.05, tổng 1,771 tổ hợp trọng số)
   cho Hybrid Ensemble: w = (w_SVM, w_LR, w_BiLSTM, w_TextCNN), w_i >= 0, sum(w_i) = 1.0 trên tập Validation.
   Xuất bảng đối sánh chi tiết các cấu hình trọng số tiêu biểu và Top tổ hợp tốt nhất trên tập Validation
   kèm kết quả kiểm chứng trên tập Test độc lập.
3. Vẽ biểu đồ trực quan hóa quá trình chọn alpha và chọn trọng số Ensemble trên tập Validation
   lưu tại outputs/figures/08_val_hyperparameter_search.png.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.stdout.reconfigure(encoding="utf-8")

from src.preprocess import HANDCRAFTED_FEATURE_COLS

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Segoe UI")


def compute_detailed_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    y_prob_clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_cb": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_cb": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_cb": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_non_cb": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob_clipped)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cm_str": f"{tn},{fp} / {fn},{tp}",
    }


def run_validation_selection_benchmarks(
    data_dir: str = "data/processed",
    results_dir: str = "outputs/results",
    figures_dir: str = "outputs/figures",
):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), encoding="utf-8")
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"), encoding="utf-8")
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), encoding="utf-8")

    y_train = train_df["label_id"].values
    y_val = val_df["label_id"].values
    y_test = test_df["label_id"].values

    token_pat = r"(?u)\b\w[\w_]*\b|[?!\"']"

    # Khớp bộ biến đổi TF-IDF ngữ cảnh chung (10,000 chiều), TF-IDF tiêu đề (6,000 chiều) và 12 HC features
    vec_full = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, min_df=2, token_pattern=token_pat)
    X_tr_full = vec_full.fit_transform(train_df["input_option_b"].fillna(""))
    X_va_full = vec_full.transform(val_df["input_option_b"].fillna(""))
    X_te_full = vec_full.transform(test_df["input_option_b"].fillna(""))

    vec_title = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True, min_df=2, token_pattern=token_pat)
    X_tr_title_base = vec_title.fit_transform(train_df["title_seg"].fillna(""))
    X_va_title_base = vec_title.transform(val_df["title_seg"].fillna(""))
    X_te_title_base = vec_title.transform(test_df["title_seg"].fillna(""))

    scaler_hc = MinMaxScaler()
    X_tr_hc = csr_matrix(scaler_hc.fit_transform(train_df[HANDCRAFTED_FEATURE_COLS].fillna(0).values))
    X_va_hc = csr_matrix(scaler_hc.transform(val_df[HANDCRAFTED_FEATURE_COLS].fillna(0).values))
    X_te_hc = csr_matrix(scaler_hc.transform(test_df[HANDCRAFTED_FEATURE_COLS].fillna(0).values))

    # =========================================================================
    # 1. BENCHMARK CHI TIẾT HỆ SỐ ALPHA IN [0.50, 2.00] TRÊN TẬP VALIDATION
    # =========================================================================
    alpha_list = [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00]
    alpha_rows = []

    n_val = int(len(val_df))
    n_test = int(len(test_df))
    n_val_ncb = int((y_val == 0).sum())
    n_val_cb = int((y_val == 1).sum())

    print("=" * 105)
    print(f"1. KẾT QUẢ BENCHMARK CHI TIẾT HỆ SỐ NHÂN TIÊU ĐỀ ALPHA (0.50 -> 2.00) TRÊN TẬP VALIDATION (n = {n_val})")
    print("=" * 105)

    for alpha in alpha_list:
        X_tr = hstack([X_tr_full, X_tr_title_base * alpha, X_tr_hc], format="csr")
        X_va = hstack([X_va_full, X_va_title_base * alpha, X_va_hc], format="csr")
        X_te = hstack([X_te_full, X_te_title_base * alpha, X_te_hc], format="csr")

        # 1a. Logistic Regression
        lr = LogisticRegression(class_weight="balanced", C=1.5, max_iter=1000, random_state=42)
        lr.fit(X_tr, y_train)
        va_prob_lr = lr.predict_proba(X_va)[:, 1]
        te_prob_lr = lr.predict_proba(X_te)[:, 1]
        m_va_lr = compute_detailed_metrics(y_val, va_prob_lr, 0.50)
        m_te_lr = compute_detailed_metrics(y_test, te_prob_lr, 0.50)

        # 1b. Linear SVM (Calibrated Platt Scaling 5-fold)
        svm = CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", C=0.8, random_state=42, max_iter=3000),
            cv=5,
        )
        svm.fit(X_tr, y_train)
        va_prob_svm = svm.predict_proba(X_va)[:, 1]
        te_prob_svm = svm.predict_proba(X_te)[:, 1]
        m_va_svm = compute_detailed_metrics(y_val, va_prob_svm, 0.50)
        m_te_svm = compute_detailed_metrics(y_test, te_prob_svm, 0.50)

        row_item = {
            "alpha": alpha,
            # Logistic Regression Validation
            "lr_val_acc": m_va_lr["accuracy"],
            "lr_val_prec_cb": m_va_lr["precision_cb"],
            "lr_val_rec_cb": m_va_lr["recall_cb"],
            "lr_val_f1_cb": m_va_lr["f1_cb"],
            "lr_val_f1_non_cb": m_va_lr["f1_non_cb"],
            "lr_val_macro_f1": m_va_lr["macro_f1"],
            "lr_val_roc_auc": m_va_lr["roc_auc"],
            "lr_val_log_loss": m_va_lr["log_loss"],
            "lr_val_cm": m_va_lr["cm_str"],
            # Linear SVM Validation
            "svm_val_acc": m_va_svm["accuracy"],
            "svm_val_prec_cb": m_va_svm["precision_cb"],
            "svm_val_rec_cb": m_va_svm["recall_cb"],
            "svm_val_f1_cb": m_va_svm["f1_cb"],
            "svm_val_f1_non_cb": m_va_svm["f1_non_cb"],
            "svm_val_macro_f1": m_va_svm["macro_f1"],
            "svm_val_roc_auc": m_va_svm["roc_auc"],
            "svm_val_log_loss": m_va_svm["log_loss"],
            "svm_val_cm": m_va_svm["cm_str"],
            # Trung bình 2 mô hình tuyến tính trên Validation
            "mean_val_macro_f1": 0.5 * (m_va_lr["macro_f1"] + m_va_svm["macro_f1"]),
            "mean_val_roc_auc": 0.5 * (m_va_lr["roc_auc"] + m_va_svm["roc_auc"]),
            # Test reference (chỉ để đối chiếu)
            "lr_test_macro_f1": m_te_lr["macro_f1"],
            "lr_test_roc_auc": m_te_lr["roc_auc"],
            "svm_test_macro_f1": m_te_svm["macro_f1"],
            "svm_test_roc_auc": m_te_svm["roc_auc"],
        }
        alpha_rows.append(row_item)

        print(
            f"  alpha={alpha:.2f} | [LR Val] Acc={m_va_lr['accuracy']*100:.2f}% Prec={m_va_lr['precision_cb']*100:.2f}% "
            f"Rec={m_va_lr['recall_cb']*100:.2f}% F1(CB)={m_va_lr['f1_cb']*100:.2f}% Macro-F1={m_va_lr['macro_f1']*100:.2f}% "
            f"AUC={m_va_lr['roc_auc']*100:.2f}% Loss={m_va_lr['log_loss']:.4f} CM=[{m_va_lr['cm_str']}]"
        )
        print(
            f"             | [SVM Val] Acc={m_va_svm['accuracy']*100:.2f}% Prec={m_va_svm['precision_cb']*100:.2f}% "
            f"Rec={m_va_svm['recall_cb']*100:.2f}% F1(CB)={m_va_svm['f1_cb']*100:.2f}% Macro-F1={m_va_svm['macro_f1']*100:.2f}% "
            f"AUC={m_va_svm['roc_auc']*100:.2f}% Loss={m_va_svm['log_loss']:.4f} CM=[{m_va_svm['cm_str']}]"
        )

    alpha_df = pd.DataFrame(alpha_rows)
    alpha_df.to_csv(os.path.join(results_dir, "val_alpha_grid_benchmark.csv"), index=False, encoding="utf-8")

    # Xuất bảng Markdown chi tiết cho alpha grid search
    md_alpha = [
        f"# KẾT QUẢ BENCHMARK CHI TIẾT TÌM KIẾM LƯỚI HỆ SỐ ALPHA (0.50 – 2.00) TRÊN TẬP VALIDATION (`val.csv`, N = {n_val})",
        "",
        f"## 1. Bảng Benchmark trên mô hình `TF-IDF + Logistic Regression` (Tập Validation, N = {n_val}: {n_val_ncb} Non-CB, {n_val_cb} CB)",
        "",
        "| Hệ số $\\alpha$ | Val Accuracy | Val Precision (CB) | Val Recall (CB) | Val F1 (CB) | Val F1 (Non-CB) | Val Macro-F1 | Val ROC-AUC | Val Log-Loss | Val CM `[TN,FP / FN,TP]` |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    best_lr_alpha = max(alpha_rows, key=lambda r: r["lr_val_macro_f1"])["alpha"]
    for r in alpha_rows:
        b = "**" if abs(r["alpha"] - best_lr_alpha) < 1e-6 else ""
        md_alpha.append(
            f"| {b}{r['alpha']:.2f}{b} | {b}{r['lr_val_acc']*100:.2f}%{b} | {b}{r['lr_val_prec_cb']*100:.2f}%{b} | "
            f"{b}{r['lr_val_rec_cb']*100:.2f}%{b} | {b}{r['lr_val_f1_cb']*100:.2f}%{b} | {b}{r['lr_val_f1_non_cb']*100:.2f}%{b} | "
            f"{b}{r['lr_val_macro_f1']*100:.2f}%{b} | {b}{r['lr_val_roc_auc']*100:.2f}%{b} | {b}{r['lr_val_log_loss']:.4f}{b} | `{r['lr_val_cm']}` |"
        )

    md_alpha.extend([
        "",
        f"## 2. Bảng Benchmark trên mô hình `TF-IDF + Linear SVM (Platt Scaling)` (Tập Validation, N = {n_val})",
        "",
        "| Hệ số $\\alpha$ | Val Accuracy | Val Precision (CB) | Val Recall (CB) | Val F1 (CB) | Val F1 (Non-CB) | Val Macro-F1 | Val ROC-AUC | Val Log-Loss | Val CM `[TN,FP / FN,TP]` | TB Val Macro-F1 (LR & SVM) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    best_mean_alpha = max(alpha_rows, key=lambda r: r["mean_val_macro_f1"])["alpha"]
    for r in alpha_rows:
        b = "**" if abs(r["alpha"] - best_mean_alpha) < 1e-6 else ""
        md_alpha.append(
            f"| {b}{r['alpha']:.2f}{b} | {b}{r['svm_val_acc']*100:.2f}%{b} | {b}{r['svm_val_prec_cb']*100:.2f}%{b} | "
            f"{b}{r['svm_val_rec_cb']*100:.2f}%{b} | {b}{r['svm_val_f1_cb']*100:.2f}%{b} | {b}{r['svm_val_f1_non_cb']*100:.2f}%{b} | "
            f"{b}{r['svm_val_macro_f1']*100:.2f}%{b} | {b}{r['svm_val_roc_auc']*100:.2f}%{b} | {b}{r['svm_val_log_loss']:.4f}{b} | `{r['svm_val_cm']}` | {b}{r['mean_val_macro_f1']*100:.2f}%{b} |"
        )

    with open(os.path.join(results_dir, "val_alpha_grid_benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_alpha) + "\n")

    # =========================================================================
    # 2. BENCHMARK CHI TIẾT TÌM KIẾM TRỌNG SỐ ENSEMBLE TRÊN TẬP VALIDATION
    # =========================================================================
    print("\n" + "=" * 105)
    print("2. KẾT QUẢ BENCHMARK CHI TIẾT TỐI ƯU TRỌNG SỐ ENSEMBLE TRÊN TẬP VALIDATION (1,771 TỔ HỢP ĐƠN HÌNH)")
    print("=" * 105)

    # Lấy xác suất trên Validation và Test tại alpha tối ưu trên Validation cho 4 mô hình thành phần
    X_tr_opt = hstack([X_tr_full, X_tr_title_base * best_mean_alpha, X_tr_hc], format="csr")
    X_va_opt = hstack([X_va_full, X_va_title_base * best_mean_alpha, X_va_hc], format="csr")
    X_te_opt = hstack([X_te_full, X_te_title_base * best_mean_alpha, X_te_hc], format="csr")

    lr_opt = LogisticRegression(class_weight="balanced", C=1.5, max_iter=1000, random_state=42).fit(X_tr_opt, y_train)
    p_va_lr = lr_opt.predict_proba(X_va_opt)[:, 1]
    p_te_lr = lr_opt.predict_proba(X_te_opt)[:, 1]

    svm_opt = CalibratedClassifierCV(
        LinearSVC(class_weight="balanced", C=0.8, random_state=42, max_iter=3000), cv=5
    ).fit(X_tr_opt, y_train)
    p_va_svm = svm_opt.predict_proba(X_va_opt)[:, 1]
    p_te_svm = svm_opt.predict_proba(X_te_opt)[:, 1]

    # Nạp mô hình DL đã huấn luyện (best_dl_bilstm_title_lead.pt và best_dl_textcnn_title_lead.pt)
    import torch
    from sklearn.preprocessing import StandardScaler
    from src.models_dl import Vocabulary, BiLSTMClassifier, TextCNNClassifier

    device = torch.device("cpu")
    sc_dl = StandardScaler()
    sc_dl.fit(train_df[HANDCRAFTED_FEATURE_COLS].fillna(0).values)
    X_va_hc_dl = torch.tensor(sc_dl.transform(val_df[HANDCRAFTED_FEATURE_COLS].fillna(0).values), dtype=torch.float32)
    X_te_hc_dl = torch.tensor(sc_dl.transform(test_df[HANDCRAFTED_FEATURE_COLS].fillna(0).values), dtype=torch.float32)

    vocab = Vocabulary(max_vocab_size=15000, min_freq=1)
    vocab.build_vocab(train_df["input_option_b"].fillna("").tolist())
    X_va_ids = torch.tensor(np.array([vocab.encode(t, max_len=128) for t in val_df["input_option_b"].fillna("")]), dtype=torch.long)
    X_te_ids = torch.tensor(np.array([vocab.encode(t, max_len=128) for t in test_df["input_option_b"].fillna("")]), dtype=torch.long)

    bilstm = BiLSTMClassifier(vocab_size=len(vocab), embedding_dim=128, hidden_dim=64, hc_dim=len(HANDCRAFTED_FEATURE_COLS), dropout=0.2)
    bilstm.load_state_dict(torch.load(os.path.join(results_dir, "best_dl_bilstm_title_lead.pt"), map_location=device, weights_only=True))
    bilstm.eval()

    textcnn = TextCNNClassifier(vocab_size=len(vocab), embedding_dim=128, num_filters=64, filter_sizes=(2, 3, 5), hc_dim=len(HANDCRAFTED_FEATURE_COLS), dropout=0.2)
    textcnn.load_state_dict(torch.load(os.path.join(results_dir, "best_dl_textcnn_title_lead.pt"), map_location=device, weights_only=True))
    textcnn.eval()

    with torch.no_grad():
        p_va_lstm = torch.sigmoid(bilstm(X_va_ids, X_va_hc_dl)).numpy()
        p_te_lstm = torch.sigmoid(bilstm(X_te_ids, X_te_hc_dl)).numpy()
        p_va_cnn = torch.sigmoid(textcnn(X_va_ids, X_va_hc_dl)).numpy()
        p_te_cnn = torch.sigmoid(textcnn(X_te_ids, X_te_hc_dl)).numpy()

    # Quét toàn bộ 1,771 tổ hợp trọng số trên đơn hình bước nhảy 0.05 (w_svm + w_lr + w_lstm + w_cnn = 1.0)
    simplex_rows = []
    grid_vals = [round(x * 0.05, 2) for x in range(21)]
    for w_svm in grid_vals:
        for w_lr in grid_vals:
            if round(w_svm + w_lr, 2) > 1.0:
                continue
            for w_lstm in grid_vals:
                w_cnn = round(1.0 - w_svm - w_lr - w_lstm, 2)
                if w_cnn < -1e-6 or w_cnn > 1.0:
                    continue
                w_cnn = max(0.0, w_cnn)
                p_va = w_svm * p_va_svm + w_lr * p_va_lr + w_lstm * p_va_lstm + w_cnn * p_va_cnn
                p_te = w_svm * p_te_svm + w_lr * p_te_lr + w_lstm * p_te_lstm + w_cnn * p_te_cnn
                m_va = compute_detailed_metrics(y_val, p_va, 0.50)
                m_te = compute_detailed_metrics(y_test, p_te, 0.50)
                is_all4 = (w_svm >= 0.05 and w_lr >= 0.05 and w_lstm >= 0.05 and w_cnn >= 0.05)
                simplex_rows.append({
                    "w_svm": w_svm,
                    "w_lr": w_lr,
                    "w_bilstm": w_lstm,
                    "w_textcnn": w_cnn,
                    "weights_str": f"({w_svm:.2f}, {w_lr:.2f}, {w_lstm:.2f}, {w_cnn:.2f})",
                    "is_4model_hybrid": is_all4,
                    "val_acc": m_va["accuracy"],
                    "val_prec_cb": m_va["precision_cb"],
                    "val_rec_cb": m_va["recall_cb"],
                    "val_f1_cb": m_va["f1_cb"],
                    "val_macro_f1": m_va["macro_f1"],
                    "val_roc_auc": m_va["roc_auc"],
                    "val_log_loss": m_va["log_loss"],
                    "val_cm": m_va["cm_str"],
                    "test_acc": m_te["accuracy"],
                    "test_prec_cb": m_te["precision_cb"],
                    "test_rec_cb": m_te["recall_cb"],
                    "test_f1_cb": m_te["f1_cb"],
                    "test_macro_f1": m_te["macro_f1"],
                    "test_roc_auc": m_te["roc_auc"],
                    "test_cm": m_te["cm_str"],
                })

    print(f"  Đã quét tổng cộng {len(simplex_rows)} tổ hợp trọng số trên tập Validation (n = {n_val}).")

    # Sắp xếp theo Val Macro-F1 giảm dần, ưu tiên Val ROC-AUC
    simplex_sorted = sorted(simplex_rows, key=lambda r: (round(r["val_macro_f1"], 6), round(r["val_roc_auc"], 6)), reverse=True)
    hybrid4_sorted = [r for r in simplex_sorted if r["is_4model_hybrid"] and r["w_svm"] >= 0.10 and r["w_lr"] >= 0.10]
    auc_sorted = sorted(simplex_rows, key=lambda r: (round(r["val_roc_auc"], 6), round(r["val_macro_f1"], 6)), reverse=True)

    # Lưu Top 50 tổ hợp ra CSV
    pd.DataFrame(simplex_sorted[:50]).to_csv(
        os.path.join(results_dir, "val_ensemble_weight_benchmark.csv"), index=False, encoding="utf-8"
    )

    # Chọn các cấu hình đối sánh tiêu biểu để trình bày trong bảng báo cáo
    def eval_custom_weights(label_name: str, w_tuple: tuple):
        ws, wl, wb, wc = w_tuple
        p_va = ws * p_va_svm + wl * p_va_lr + wb * p_va_lstm + wc * p_va_cnn
        p_te = ws * p_te_svm + wl * p_te_lr + wb * p_te_lstm + wc * p_te_cnn
        m_va = compute_detailed_metrics(y_val, p_va, 0.50)
        m_te = compute_detailed_metrics(y_test, p_te, 0.50)
        return {
            "config_name": label_name,
            "weights_str": f"({ws:.2f}, {wl:.2f}, {wb:.2f}, {wc:.2f})",
            "val_acc": m_va["accuracy"],
            "val_prec_cb": m_va["precision_cb"],
            "val_rec_cb": m_va["recall_cb"],
            "val_f1_cb": m_va["f1_cb"],
            "val_macro_f1": m_va["macro_f1"],
            "val_roc_auc": m_va["roc_auc"],
            "val_log_loss": m_va["log_loss"],
            "val_cm": m_va["cm_str"],
            "test_acc": m_te["accuracy"],
            "test_f1_cb": m_te["f1_cb"],
            "test_macro_f1": m_te["macro_f1"],
            "test_roc_auc": m_te["roc_auc"],
            "test_cm": m_te["cm_str"],
        }

    top1_unconstrained = simplex_sorted[0]
    top1_hybrid4 = hybrid4_sorted[0]
    top1_auc = auc_sorted[0]

    comparison_configs = [
        eval_custom_weights("1. Chỉ dùng Linear SVM (Đơn lẻ)", (1.00, 0.00, 0.00, 0.00)),
        eval_custom_weights("2. Chỉ dùng Logistic Regression (Đơn lẻ - Mặc định)", (0.00, 1.00, 0.00, 0.00)),
        eval_custom_weights("3. Chỉ dùng BiLSTM (Đơn lẻ @ th=0.50)", (0.00, 0.00, 1.00, 0.00)),
        eval_custom_weights("4. Chỉ dùng TextCNN (Đơn lẻ @ th=0.50)", (0.00, 0.00, 0.00, 1.00)),
        eval_custom_weights("5. Trọng số Đều 4 mô hình (Uniform Equal)", (0.25, 0.25, 0.25, 0.25)),
        eval_custom_weights("6. Trọng số Cảm tính cũ (Heuristic 55% ML + 45% DL)", (0.35, 0.20, 0.22, 0.23)),
        eval_custom_weights("7. Tổ hợp thuần Học máy (50% SVM + 50% LR)", (0.50, 0.50, 0.00, 0.00)),
        eval_custom_weights(
            "8. Tối ưu Val ROC-AUC cao nhất (Grid Search)",
            (top1_auc["w_svm"], top1_auc["w_lr"], top1_auc["w_bilstm"], top1_auc["w_textcnn"]),
        ),
        eval_custom_weights(
            "9. Tối ưu Val Macro-F1 (Ràng buộc đủ 4 mô hình)",
            (top1_hybrid4["w_svm"], top1_hybrid4["w_lr"], top1_hybrid4["w_bilstm"], top1_hybrid4["w_textcnn"]),
        ),
        eval_custom_weights(
            "10. Tối ưu Val Macro-F1 (Không ràng buộc)",
            (top1_unconstrained["w_svm"], top1_unconstrained["w_lr"], top1_unconstrained["w_bilstm"], top1_unconstrained["w_textcnn"]),
        ),
    ]

    for c in comparison_configs:
        print(
            f"  {c['config_name']:52s} w={c['weights_str']} | "
            f"[VAL] Acc={c['val_acc']*100:.2f}% F1(CB)={c['val_f1_cb']*100:.2f}% Macro-F1={c['val_macro_f1']*100:.2f}% AUC={c['val_roc_auc']*100:.2f}% CM=[{c['val_cm']}] | "
            f"[TEST] Macro-F1={c['test_macro_f1']*100:.2f}% AUC={c['test_roc_auc']*100:.2f}%"
        )

    md_ens = [
        f"# KẾT QUẢ BENCHMARK TÌM KIẾM LƯỚI TRỌNG SỐ ENSEMBLE TRÊN TẬP VALIDATION (`val.csv`, N = {n_val}, {len(simplex_rows):,} TỔ HỢP)",
        "",
        "Không gian tìm kiếm: $w = (w_{\\text{SVM}}, w_{\\text{LR}}, w_{\\text{BiLSTM}}, w_{\\text{TextCNN}})$ với $w_i \\in \\{0.00, 0.05, \\dots, 1.00\\}$ và $\\sum w_i = 1.00$ (Tổng cộng $\\binom{20+4-1}{4-1} = 1{,}771$ tổ hợp đơn hình).",
        "",
        "| Cấu hình tổ hợp | Trọng số `(SVM, LR, BiLSTM, TextCNN)` | Val Acc | Val Prec(CB) | Val Rec(CB) | Val F1(CB) | Val Macro-F1 | Val ROC-AUC | Val CM `[TN,FP / FN,TP]` | Test Macro-F1 | Test ROC-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in comparison_configs:
        md_ens.append(
            f"| {c['config_name']} | `{c['weights_str']}` | {c['val_acc']*100:.2f}% | {c['val_prec_cb']*100:.2f}% | "
            f"{c['val_rec_cb']*100:.2f}% | {c['val_f1_cb']*100:.2f}% | **{c['val_macro_f1']*100:.2f}%** | "
            f"**{c['val_roc_auc']*100:.2f}%** | `{c['val_cm']}` | {c['test_macro_f1']*100:.2f}% | {c['test_roc_auc']*100:.2f}% |"
        )

    with open(os.path.join(results_dir, "val_ensemble_weight_benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_ens) + "\n")

    with open(os.path.join(results_dir, "val_hyperparameter_benchmarks.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "alpha_grid_search_val": alpha_rows,
                "ensemble_simplex_total_combinations": len(simplex_rows),
                "ensemble_comparison_configs": comparison_configs,
                "ensemble_top15_on_val": simplex_sorted[:15],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # =========================================================================
    # 3. VẼ BIỂU ĐỒ TRỰC QUAN HÓA TÌM KIẾM LƯỚI ALPHA VÀ ENSEMBLE TRÊN VALIDATION
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180)

    # Subplot 1: Alpha grid search curve on Validation
    ax1 = axes[0]
    alphas = [r["alpha"] for r in alpha_rows]
    lr_mf1 = [r["lr_val_macro_f1"] * 100 for r in alpha_rows]
    svm_mf1 = [r["svm_val_macro_f1"] * 100 for r in alpha_rows]
    mean_mf1 = [r["mean_val_macro_f1"] * 100 for r in alpha_rows]
    lr_auc = [r["lr_val_roc_auc"] * 100 for r in alpha_rows]

    ax1.plot(alphas, lr_mf1, marker="o", lw=2.5, color="#1d4ed8", label="Logistic Regression - Val Macro-F1 (%)")
    ax1.plot(alphas, svm_mf1, marker="s", lw=2.3, color="#d97706", label="Linear SVM - Val Macro-F1 (%)")
    ax1.plot(alphas, mean_mf1, marker="^", lw=2.0, linestyle="--", color="#15803d", label="Trung bình (LR & SVM) - Val Macro-F1 (%)")
    ax1.axvline(best_mean_alpha, color="#dc2626", linestyle=":", lw=2.0, label=f"Điểm tối ưu chọn trên Val (alpha = {best_mean_alpha:.2f})")

    for x, y in zip(alphas, lr_mf1):
        ax1.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9, fontweight="bold", color="#1d4ed8")
    for x, y in zip(alphas, svm_mf1):
        ax1.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.5, fontweight="bold", color="#b45309")

    ax1.set_title(f"A. Tìm kiếm lưới hệ số nhân Tiêu đề α trên tập Validation (n = {n_val})", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Hệ số nhân nhánh TF-IDF Tiêu đề (α)", fontsize=11)
    ax1.set_ylabel("Validation Macro-F1 (%)", fontsize=11)
    ax1.set_xticks(alphas)
    ax1.set_ylim(75.5, 82.0)
    ax1.legend(loc="lower left", fontsize=9.2, frameon=True)

    # Subplot 2: Ensemble weight configurations Val vs Test Macro-F1
    ax2 = axes[1]
    def _compact_w(w_str: str) -> str:
        parts = [p.strip() for p in w_str.strip("()").split(",")]
        fmt = [p[1:] if p.startswith("0.") else ("1" if p == "1.00" else "0") for p in parts]
        return f"({','.join(fmt)})"

    pick_indices = [0, 1, 4, 5, 6, 7, 8, 9]
    prefix_names = [
        "Linear SVM",
        "LogReg (Mặc định)",
        "Uniform 4M",
        "Heuristic cũ",
        "ML-Only",
        "Tối ưu Val AUC",
        "Tối ưu Val 4M",
        "Tối ưu Val Tự do",
    ]
    short_labels = [
        f"{prefix}\n{_compact_w(comparison_configs[idx]['weights_str'])}"
        for prefix, idx in zip(prefix_names, pick_indices)
    ]
    val_bars = [comparison_configs[i]["val_macro_f1"] * 100 for i in pick_indices]
    test_bars = [comparison_configs[i]["test_macro_f1"] * 100 for i in pick_indices]

    y_pos = np.arange(len(short_labels))
    h = 0.38
    b1 = ax2.barh(y_pos + h / 2, val_bars, h, label=f"Validation Macro-F1 (n = {n_val})", color="#2563eb", edgecolor="black")
    b2 = ax2.barh(y_pos - h / 2, test_bars, h, label=f"Test Macro-F1 độc lập (n = {n_test})", color="#f97316", edgecolor="black")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=9, fontweight="bold")
    ax2.set_xlim(70.0, 85.0)
    ax2.set_xlabel("Macro-F1 (%)", fontsize=11)
    ax2.set_title("B. Đối sánh các cấu hình trọng số Ensemble (Val vs. Test)", fontsize=12, fontweight="bold")
    ax2.bar_label(b1, fmt="%.2f%%", padding=3, fontsize=8.5, fontweight="bold", color="#1e3a8a")
    ax2.bar_label(b2, fmt="%.2f%%", padding=3, fontsize=8.5, fontweight="bold", color="#9a3412")
    ax2.legend(loc="lower right", fontsize=9.2, frameon=True)

    plt.suptitle("QUY TRÌNH CHỌN SIÊU THAM SỐ ALPHA VÀ TRỌNG SỐ ENSEMBLE TRÊN TẬP VALIDATION", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(figures_dir, "08_val_hyperparameter_search.png")
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[SAVED] Biểu đồ chọn cấu hình Validation: {fig_path}")
    print(f"[SAVED] Bảng CSV/Markdown Alpha Grid: {results_dir}/val_alpha_grid_benchmark.csv & .md")
    print(f"[SAVED] Bảng CSV/Markdown Ensemble Grid: {results_dir}/val_ensemble_weight_benchmark.csv & .md")


if __name__ == "__main__":
    run_validation_selection_benchmarks()
