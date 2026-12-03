"""
Module Trích xuất đặc trưng ngữ cảnh & Phân loại Nhóm 3: Pre-trained Transformer (PhoBERT-base-v2)
và Phân tích lỗi (Error Analysis - False Positives & False Negatives).
Thực hiện:
- Sử dụng `vinai/phobert-base-v2` ở chế độ đóng băng backbone (Frozen 12-Layer PhoBERT Feature Extraction):
  trích xuất vector `[CLS] + MeanPool` (1,536 chiều) theo batch (`max_length=96`), kết hợp đặc trưng thủ công
  (10 đặc trưng cho Only Title, 12 đặc trưng cho Title + Lead) và đầu phân loại tuyến tính L2 LogisticRegression.
- Tìm kiếm lưới siêu tham số `C` và ngưỡng quyết định `threshold` hoàn toàn trên tập Validation (`val_df`).
- Lưu cache embedding toàn tập `phobert_embeddings_cache.npz` (`ids`, `emb_title`, `emb_title_lead`) và checkpoint
  `phobert_best_checkpoint/phobert_head.joblib` phục vụ `ClickbaitInferenceEngine`.
- Xuất 10 mẫu False Positive và 10 mẫu False Negative kèm nhận xét ngôn ngữ học phục vụ báo cáo.
"""

import os
import re
import time
import json
import hashlib
import joblib
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModel

from src.preprocess import HANDCRAFTED_FEATURE_COLS
from src.evaluate import compute_metrics

torch.set_num_threads(os.cpu_count() or 8)

TITLE_ONLY_HC_COLS = [c for c in HANDCRAFTED_FEATURE_COLS if not c.startswith("lead_")]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_phobert_backbone(model_checkpoint: str, device: torch.device):
    """Nạp PhobertTokenizer & RobertaModel (ưu tiên local_files_only=True)."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, local_files_only=True)
        backbone = AutoModel.from_pretrained(model_checkpoint, add_pooling_layer=False, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
        backbone = AutoModel.from_pretrained(model_checkpoint, add_pooling_layer=False)
    backbone = backbone.to(device).eval()
    return tokenizer, backbone


def extract_phobert_embeddings(
    df: pd.DataFrame,
    tokenizer,
    backbone,
    mode: str = "title_lead",
    max_length: int = 96,
    batch_size: int = 64,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """Trích xuất vector [CLS] + MeanPool (1536 chiều) theo batch với torch.inference_mode()."""
    titles = df["title_seg"].fillna("").tolist()
    leads = df["lead_seg"].fillna("").tolist() if mode != "only_title" else None
    all_embs = []

    with torch.inference_mode():
        for start in range(0, len(titles), batch_size):
            batch_titles = titles[start : start + batch_size]
            if leads is not None:
                batch_leads = leads[start : start + batch_size]
                enc = tokenizer(
                    batch_titles,
                    batch_leads,
                    truncation=True,
                    padding=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
            else:
                enc = tokenizer(
                    batch_titles,
                    truncation=True,
                    padding=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            outputs = backbone(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state
            cls_vec = hidden[:, 0, :]
            mask = attention_mask.unsqueeze(-1).float()
            mean_vec = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            emb = torch.cat([cls_vec, mean_vec], dim=-1).cpu().numpy().astype(np.float32)
            all_embs.append(emb)

    return np.vstack(all_embs) if all_embs else np.zeros((0, 1536), dtype=np.float32)


def _measure_single_pass_inference_ms(
    df: pd.DataFrame,
    tokenizer,
    backbone,
    hc_scaler: StandardScaler,
    scaler: StandardScaler,
    clf_head: LogisticRegression,
    hc_cols: List[str],
    mode: str,
    max_length: int,
    device: torch.device,
) -> float:
    """Đo thời gian suy diễn thực tế (backbone + head) trên tập kiểm tra (ms/mẫu)."""
    titles = df["title_seg"].fillna("").tolist()
    leads = df["lead_seg"].fillna("").tolist() if mode != "only_title" else None
    hc_vals = df[hc_cols].fillna(0).values

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(titles), 32):
            bt = titles[start : start + 32]
            if leads is not None:
                bl = leads[start : start + 32]
                enc = tokenizer(bt, bl, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            else:
                enc = tokenizer(bt, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            outputs = backbone(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state
            cls_vec = hidden[:, 0, :]
            mask = attention_mask.unsqueeze(-1).float()
            mean_vec = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            emb = torch.cat([cls_vec, mean_vec], dim=-1).cpu().numpy()
            hc_s = hc_scaler.transform(hc_vals[start : start + 32])
            feat_s = scaler.transform(np.hstack([emb, hc_s]))
            _ = clf_head.predict_proba(feat_s)[:, 1]
    return float((time.perf_counter() - t0) * 1000.0 / max(len(df), 1))


def explain_error_sample(row: pd.Series, error_type: str) -> str:
    """Đưa ra nhận xét ngôn ngữ học tự động dựa trên đặc điểm văn bản của ca dự đoán sai."""
    title = str(row.get("title_clean", ""))
    cat = str(row.get("category", ""))
    if error_type == "FP":
        reasons = []
        if "?" in title or "!" in title:
            reasons.append("tiêu đề dùng câu hỏi tu từ/dấu cảm thán")
        if '"' in title or "'" in title:
            reasons.append("chứa cụm từ trích dẫn trực tiếp tạo cảm giác kịch tính")
        if any(w in title.lower() for w in ["bất ngờ", "xôn xao", "kinh hoàng", "bí mật", "hé lộ", "sốc", "lạ", "hiếm"]):
            reasons.append("chứa tính từ/động từ mạnh thường gặp ở tin giật tít")
        if re.search(r"\d+", title):
            reasons.append("sử dụng con số gây ấn tượng mạnh")
        if not reasons:
            reasons.append(f"nội dung thuộc chủ đề '{cat}' có tình tiết vụ việc kịch tính dù cách đưa tin chính thống")
        return "False Positive (Nhầm Non-Clickbait thành Clickbait) do " + ", ".join(reasons) + "."
    else:
        reasons = []
        if "?" not in title and "!" not in title:
            reasons.append("không dùng dấu câu cảm thán (? / !)")
        if not any(w in title.lower() for w in ["sốc", "ngỡ ngàng", "bất ngờ", "xôn xao"]):
            reasons.append("không chứa từ khóa giật tít lộ liễu mà dùng lối viết ẩn ý/bỏ lửng chủ ngữ tinh vi (curiosity gap)")
        if len(title.split()) <= 12:
            reasons.append("cấu trúc tiêu đề ngắn gọn giống tin tức thông thường")
        return "False Negative (Bỏ sót Clickbait tinh vi) do " + ", ".join(reasons) + "."


def perform_error_analysis(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    results_dir: str = "outputs/results",
) -> Dict[str, Any]:
    """
    Thực hiện Bước 5: Phân tích các ca dự đoán sai của PhoBERT (10 mẫu False Positive & 10 mẫu False Negative).
    """
    os.makedirs(results_dir, exist_ok=True)
    analysis_df = test_df.copy()
    analysis_df["pred_label_id"] = y_pred
    analysis_df["pred_prob_clickbait"] = np.round(y_prob, 4)
    analysis_df["pred_label"] = np.where(y_pred == 1, "clickbait", "non-clickbait")
    analysis_df["is_correct"] = analysis_df["label_id"] == analysis_df["pred_label_id"]

    analysis_df.to_csv(os.path.join(results_dir, "phobert_test_predictions.csv"), index=False, encoding="utf-8")

    fp_df = (
        analysis_df[(analysis_df["label_id"] == 0) & (analysis_df["pred_label_id"] == 1)]
        .sort_values(by="pred_prob_clickbait", ascending=False)
        .head(10)
    )
    fn_df = (
        analysis_df[(analysis_df["label_id"] == 1) & (analysis_df["pred_label_id"] == 0)]
        .sort_values(by="pred_prob_clickbait", ascending=True)
        .head(10)
    )

    fp_samples = []
    for _, row in fp_df.iterrows():
        fp_samples.append({
            "id": row["id"],
            "source": row["source"],
            "category": row["category"],
            "title_clean": row["title_clean"],
            "lead_clean": str(row["lead_clean"])[:180],
            "true_label": "non-clickbait",
            "pred_label": "clickbait",
            "prob_clickbait": float(row["pred_prob_clickbait"]),
            "linguistic_comment": explain_error_sample(row, "FP"),
        })

    fn_samples = []
    for _, row in fn_df.iterrows():
        fn_samples.append({
            "id": row["id"],
            "source": row["source"],
            "category": row["category"],
            "title_clean": row["title_clean"],
            "lead_clean": str(row["lead_clean"])[:180],
            "true_label": "clickbait",
            "pred_label": "non-clickbait",
            "prob_clickbait": float(row["pred_prob_clickbait"]),
            "linguistic_comment": explain_error_sample(row, "FN"),
        })

    total_errors = int((~analysis_df["is_correct"]).sum())
    total_fp = int(((analysis_df["label_id"] == 0) & (analysis_df["pred_label_id"] == 1)).sum())
    total_fn = int(((analysis_df["label_id"] == 1) & (analysis_df["pred_label_id"] == 0)).sum())

    error_summary = {
        "total_test_samples": int(len(analysis_df)),
        "total_errors": total_errors,
        "total_false_positives": total_fp,
        "total_false_negatives": total_fn,
        "false_positives_top10": fp_samples,
        "false_negatives_top10": fn_samples,
    }

    with open(os.path.join(results_dir, "phobert_error_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(error_summary, f, ensure_ascii=False, indent=2)

    print(
        f"[ERROR ANALYSIS] Đã xuất phân tích lỗi của PhoBERT: "
        f"Tổng lỗi={total_errors}/{len(analysis_df)} (FP={total_fp}, FN={total_fn})."
    )
    return error_summary


def run_bert_experiments(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    results_dir: str = "outputs/results",
    data_dir: str = "data/processed",
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Trích xuất đặc trưng PhoBERT-base-v2 đóng băng và huấn luyện đầu phân loại L2 LogisticRegression
    cho 2 cấu hình: Only Title (10 HC) và Title + Lead (12 HC).
    """
    os.makedirs(results_dir, exist_ok=True)
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[TRANSFORMER SOTA] Thiết bị trích xuất đặc trưng PhoBERT (Frozen Linear Probe): {device}", flush=True)

    model_checkpoint = "vinai/phobert-base-v2"
    max_length = 96
    tokenizer, backbone = _load_phobert_backbone(model_checkpoint, device)

    # Trích xuất hoặc nạp lại cache embedding cho toàn bộ dữ liệu sạch (phục vụ cả 5-Fold CV & LOSO)
    full_csv = os.path.join(data_dir, "full_processed.csv")
    if os.path.exists(full_csv):
        full_df = pd.read_csv(full_csv, encoding="utf-8")
    else:
        full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    ids_all = full_df["id"].astype(str).values
    text_sig = hashlib.md5(
        "\n".join((full_df["title_seg"].fillna("") + "|" + full_df["lead_seg"].fillna("")).tolist()).encode("utf-8")
    ).hexdigest()
    cache_path = os.path.join(results_dir, "phobert_embeddings_cache.npz")

    loaded_from_cache = False
    extract_total_sec = 0.0
    if os.path.exists(cache_path):
        try:
            npz = np.load(cache_path, allow_pickle=True)
            cached_ids = [str(x) for x in npz["ids"]]
            cached_sig = str(npz["text_sig"].item()) if "text_sig" in npz.files else None
            if cached_ids == ids_all.tolist() and (
                cached_sig == text_sig or (cached_sig is None and os.path.exists(full_csv) and os.path.getmtime(cache_path) >= os.path.getmtime(full_csv))
            ):
                emb_title_all = npz["emb_title"]
                emb_tl_all = npz["emb_title_lead"]
                if cached_sig is None:
                    np.savez(cache_path, ids=ids_all, emb_title=emb_title_all, emb_title_lead=emb_tl_all, text_sig=np.array(text_sig))
                loaded_from_cache = True
                print(f"  -> Nạp lại cache embedding PhoBERT sạch ({len(ids_all)} mẫu) từ {cache_path}.", flush=True)
        except Exception:
            loaded_from_cache = False

    if not loaded_from_cache:
        t_ext0 = time.perf_counter()
        emb_title_all = extract_phobert_embeddings(full_df, tokenizer, backbone, mode="only_title", max_length=max_length, device=device)
        emb_tl_all = extract_phobert_embeddings(full_df, tokenizer, backbone, mode="title_lead", max_length=max_length, device=device)
        extract_total_sec = time.perf_counter() - t_ext0
        np.savez(cache_path, ids=ids_all, emb_title=emb_title_all, emb_title_lead=emb_tl_all, text_sig=np.array(text_sig))

    id_to_idx = {aid: i for i, aid in enumerate(ids_all)}

    def _slice_emb(sub_df: pd.DataFrame, mat: np.ndarray) -> np.ndarray:
        idxs = [id_to_idx[str(aid)] for aid in sub_df["id"].astype(str).tolist()]
        return mat[idxs]

    y_train = train_df["label_id"].values
    y_val = val_df["label_id"].values
    y_test = test_df["label_id"].values

    results_list: List[Dict[str, Any]] = []
    predictions_dict: Dict[str, Dict[str, Any]] = {}
    error_summary: Dict[str, Any] = {}

    c_candidates = [0.001, 0.002, 0.005, 0.008, 0.01, 0.02, 0.05, 0.1]
    th_candidates = np.round(np.linspace(0.35, 0.65, 31), 2)

    configs = [
        ("Only Title", "only_title", emb_title_all, TITLE_ONLY_HC_COLS, None),
        ("Title + Lead", "title_lead", emb_tl_all, HANDCRAFTED_FEATURE_COLS, os.path.join(results_dir, "phobert_best_checkpoint")),
    ]

    for input_label, mode, full_mat, hc_cols, save_ckpt_dir in configs:
        print(f"  -> Đang huấn luyện Linear Probe PhoBERT-base-v2 ({input_label}, max_length={max_length})...", flush=True)
        t_fit0 = time.perf_counter()
        X_tr_emb = _slice_emb(train_df, full_mat)
        X_va_emb = _slice_emb(val_df, full_mat)
        X_te_emb = _slice_emb(test_df, full_mat)

        hc_scaler = StandardScaler()
        X_tr_hc = hc_scaler.fit_transform(train_df[hc_cols].fillna(0).values)
        X_va_hc = hc_scaler.transform(val_df[hc_cols].fillna(0).values)
        X_te_hc = hc_scaler.transform(test_df[hc_cols].fillna(0).values)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(np.hstack([X_tr_emb, X_tr_hc]))
        X_va = scaler.transform(np.hstack([X_va_emb, X_va_hc]))
        X_te = scaler.transform(np.hstack([X_te_emb, X_te_hc]))

        best_val_mf1 = -1.0
        best_C = 0.005
        best_th = 0.50
        best_head = None
        best_val_probs = None

        for c_val in c_candidates:
            head = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=42)
            head.fit(X_tr, y_train)
            va_probs = head.predict_proba(X_va)[:, 1]
            for th in th_candidates:
                va_preds = (va_probs >= th).astype(int)
                mf1 = float(f1_score(y_val, va_preds, average="macro", zero_division=0))
                if mf1 > best_val_mf1:
                    best_val_mf1 = mf1
                    best_C = float(c_val)
                    best_th = float(th)
                    best_head = head
                    best_val_probs = va_probs

        train_time = (time.perf_counter() - t_fit0) + (extract_total_sec * 0.5 * (len(train_df) / max(len(full_df), 1)))
        y_prob = best_head.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= best_th).astype(int)

        infer_ms = _measure_single_pass_inference_ms(
            test_df, tokenizer, backbone, hc_scaler, scaler, best_head, hc_cols, mode, max_length, device
        )

        if save_ckpt_dir is not None:
            os.makedirs(save_ckpt_dir, exist_ok=True)
            bundle = {
                "model_name": model_checkpoint,
                "training_paradigm": "Frozen 12-Layer PhoBERT Backbone ([CLS] + MeanPool 1536d) + 12 Hand-crafted features + L2 LogisticRegression Head tuned on Validation",
                "clf_head": best_head,
                "scaler": scaler,
                "hc_scaler": hc_scaler,
                "best_C": best_C,
                "best_threshold": best_th,
                "max_length": max_length,
                "val_probs": best_val_probs,
                "test_probs": y_prob,
                "test_preds": y_pred,
                "infer_ms_per_sample": round(infer_ms, 3),
            }
            joblib.dump(bundle, os.path.join(save_ckpt_dir, "phobert_head.joblib"))

        metrics = compute_metrics(
            y_true=y_test,
            y_pred=y_pred,
            y_prob=y_prob,
            model_group="Pre-trained Transformer",
            model_name="PhoBERT-base-v2",
            input_type=input_label,
            train_time_sec=round(train_time, 2),
            infer_time_ms_per_sample=round(infer_ms, 3),
        )
        results_list.append(metrics)

        key_name = f"PhoBERT-base-v2 ({input_label})"
        predictions_dict[key_name] = {
            "y_pred": y_pred,
            "y_prob": y_prob,
            "macro_f1": metrics["macro_f1"],
        }

        print(
            f"     [VAL C={best_C}, th={best_th:.2f}, ValMF1={best_val_mf1:.4f}] -> "
            f"[TEST] Acc={metrics['accuracy']:.4f} | Prec(CB)={metrics['precision_clickbait']:.4f} | "
            f"Rec(CB)={metrics['recall_clickbait']:.4f} | Macro-F1={metrics['macro_f1']:.4f} | "
            f"AUC={metrics['roc_auc']:.4f} | Infer={infer_ms:.2f}ms/mẫu",
            flush=True,
        )

        if mode == "title_lead":
            error_summary = perform_error_analysis(test_df, y_pred, y_prob, results_dir=results_dir)

    del backbone
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results_list, predictions_dict, error_summary
