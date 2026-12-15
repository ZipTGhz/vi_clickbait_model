"""PhoBERT đóng băng, chỉ dùng backbone cục bộ. Chọn đầu phân loại trên validation."""
import os
import re
import time
import json
import joblib
from typing import Dict, Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from src import phobert_assets
from src.preprocess import HANDCRAFTED_FEATURE_COLS
from src.research import Fitted, TITLE, PB


class FrozenEmbeddings:
    """Cache trong RAM theo nội dung. Không dùng nhãn, không mở cache toàn corpus."""
    def __init__(self):
        from transformers import AutoTokenizer, AutoModel

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint = phobert_assets.CHECKPOINT
        phobert_assets.verify()
        options = dict(revision=phobert_assets.REVISION, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, **options)
        self.model = AutoModel.from_pretrained(
            self.checkpoint, add_pooling_layer=False, **options).to(self.device).eval()
        self.cache = {}

    def __call__(self, frame, mode):
        keys = [(mode, t, l) for t, l in zip(frame.title_seg.fillna(""), frame.lead_seg.fillna(""))]
        missing = [i for i, key in enumerate(keys) if key not in self.cache]
        if missing:
            matrix = extract_phobert_embeddings(frame.iloc[missing], self.tokenizer, self.model,
                                                mode=mode, max_length=96, device=self.device)
            for i, vector in zip(missing, matrix, strict=True):
                self.cache[keys[i]] = vector
        return np.stack([self.cache[key] for key in keys])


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



def fit_probe(train, val, variant, embeddings, output=None):
    mode = "only_title" if variant == TITLE else "title_lead"
    cols = [c for c in HANDCRAFTED_FEATURE_COLS if variant != TITLE or not c.startswith("lead_")]
    start = time.perf_counter()
    hc_scaler = StandardScaler().fit(train[cols].fillna(0))

    def features(frame):
        return np.hstack([embeddings(frame, mode), hc_scaler.transform(frame[cols].fillna(0))])

    scaler = StandardScaler()
    x = scaler.fit_transform(features(train))
    v = scaler.transform(features(val))
    best = -1.
    for c in (.001, .002, .005, .008, .01, .02, .05, .1):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(x, train.label_id)
        probs = clf.predict_proba(v)[:, 1]
        for th in np.round(np.linspace(.35, .65, 31), 2):
            value = f1_score(val.label_id, probs >= th, average="macro", zero_division=0)
            if value > best:
                best, head, threshold, best_probs = value, clf, float(th), probs

    seconds = time.perf_counter() - start
    settings = dict(backbone="vinai/phobert-base-v2", mode=mode, hc=cols, max_length=96, C=head.C)
    if output:
        joblib.dump(dict(settings=settings, clf_head=head, scaler=scaler, hc_scaler=hc_scaler,
                         best_threshold=threshold), output / f"research_probe_{mode}.joblib")

    def predict(frame):
        return head.predict_proba(scaler.transform(features(frame)))[:, 1]

    return {f"{PB} ({variant})": Fitted("Pre-trained Transformer", predict, threshold, settings,
                                       seconds, best_probs)}
