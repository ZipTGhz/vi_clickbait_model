"""
Script chẩn đoán tự động đầu ra XAI & Gợi ý tiêu đề (De-clickbait) trên 50 mẫu Clickbait từ tập Test (test.csv).
Lưu các chỉ số đo lường định lượng tự động có thể kiểm chứng vào:
- outputs/results/xai_declickbait_human_eval_50.csv (kèm cột PENDING_MANUAL_REVIEW cho chấm điểm thủ công độc lập của 2 thành viên)
- outputs/results/xai_declickbait_eval_summary.json
"""

import os
import json
import pandas as pd

from src.inference import ClickbaitInferenceEngine

VN_STOPWORDS = {
    "là", "của", "và", "các", "những", "có", "được", "trong", "cho", "với", "không",
    "một", "này", "khi", "về", "đã", "sẽ", "tại", "sau", "trên", "để", "người", "bị",
    "ra", "theo", "nhiều", "cùng", "như", "cũng", "vào", "lại", "ở", "do", "vì",
    "nhưng", "mỗi", "hơn", "từ", "đến",
}


def run_xai_diagnostics(
    data_dir: str = "data/processed",
    results_dir: str = "outputs/results",
    n_samples: int = 50,
    random_state: int = 42,
) -> dict:
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "xai_declickbait_human_eval_50.csv")
    summary_path = os.path.join(results_dir, "xai_declickbait_eval_summary.json")
    for path in (csv_path, summary_path):
        if os.path.lexists(path):
            raise FileExistsError(f"Đã có bằng chứng XAI tại {path}. Chọn thư mục mới.")
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), encoding="utf-8")
    cb_df = test_df[test_df["label_id"] == 1]
    sample_df = cb_df.sample(n=min(n_samples, len(cb_df)), random_state=random_state).reset_index(drop=True)

    engine = ClickbaitInferenceEngine(data_dir=data_dir, results_dir=results_dir)
    rows = []

    for idx, row in sample_df.iterrows():
        title = str(row["title_clean"])
        lead = str(row["lead_clean"]) if pd.notna(row["lead_clean"]) else ""
        pred = engine.predict_single(
            title=title,
            lead_paragraph=lead,
            model_choice="TF-IDF + Logistic Regression",
            sensitivity=0.50,
            include_phobert=False,
        )

        triggers = pred.get("trigger_words", [])
        kw_str = ", ".join(f"{t['word']} (+{t['weight']:.2f})" for t in triggers[:5])
        top1_word = triggers[0]["word"].strip().lower() if triggers else ""
        has_title_trigger = any(t["word"].strip().lower() in title.lower() for t in triggers)
        top1_in_title = bool(top1_word and top1_word in title.lower())
        top1_is_stopword = bool(top1_word and top1_word in VN_STOPWORDS)

        declick = pred.get("declickbait_title", title)
        unchanged = declick.strip() == title.strip()
        if unchanged:
            declick_mode = "unchanged"
        elif lead and len(lead.split()) >= 8:
            declick_mode = "sapo_extractive"
        else:
            declick_mode = "rule_cleaned"
        is_truncated_135 = bool(declick.endswith("...") and len(declick) >= 120)

        rows.append({
            "stt": idx + 1,
            "id": row["id"],
            "source": row["source"],
            "category": row["category"],
            "true_label": "clickbait",
            "pred_prob": pred["prob_clickbait"],
            "original_title": title,
            "lead_paragraph": lead,
            "highlighted_keywords": kw_str,
            "declickbait_title": declick,
            "has_title_trigger": int(has_title_trigger),
            "top1_in_title": int(top1_in_title),
            "top1_is_stopword": int(top1_is_stopword),
            "declickbait_mode": declick_mode,
            "is_truncated_135": int(is_truncated_135),
            "unchanged_from_title": int(unchanged),
            "annotator_1_xai": "PENDING_MANUAL_REVIEW",
            "annotator_2_xai": "PENDING_MANUAL_REVIEW",
            "annotator_1_event": "PENDING_MANUAL_REVIEW",
            "annotator_2_event": "PENDING_MANUAL_REVIEW",
            "annotator_1_neutral": "PENDING_MANUAL_REVIEW",
            "annotator_2_neutral": "PENDING_MANUAL_REVIEW",
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(csv_path, mode="x", index=False, encoding="utf-8")

    n_eval = len(out_df)
    summary = {
        "status": "AUTOMATIC_DIAGNOSTICS_ONLY_MANUAL_REVIEW_PENDING",
        "note": (
            "Số liệu dưới đây là các chỉ số chẩn đoán định lượng tự động đo trực tiếp từ mô hình "
            f"TF-IDF + Logistic Regression trên {n_eval} mẫu Clickbait từ test.csv. "
            "Phần đánh giá thủ công độc lập của 2 thành viên (Cohen's Kappa) cần được thực hiện "
            "lại thủ công vào các cột PENDING_MANUAL_REVIEW trong xai_declickbait_human_eval_50.csv."
        ),
        "n_evaluated_articles": n_eval,
        "sampling_method": f"Lấy mẫu ngẫu nhiên {n_eval} bài báo Clickbait từ test.csv (random_state={random_state}).",
        "model_used": "TF-IDF + Logistic Regression",
        "automated_diagnostics": {
            "has_title_trigger_count": int(out_df["has_title_trigger"].sum()),
            "has_title_trigger_rate": round(float(out_df["has_title_trigger"].mean()), 4),
            "top1_in_title_count": int(out_df["top1_in_title"].sum()),
            "top1_in_title_rate": round(float(out_df["top1_in_title"].mean()), 4),
            "top1_is_stopword_count": int(out_df["top1_is_stopword"].sum()),
            "top1_is_stopword_rate": round(float(out_df["top1_is_stopword"].mean()), 4),
            "sapo_extractive_count": int((out_df["declickbait_mode"] == "sapo_extractive").sum()),
            "rule_cleaned_count": int((out_df["declickbait_mode"] == "rule_cleaned").sum()),
            "unchanged_from_title_count": int(out_df["unchanged_from_title"].sum()),
            "is_truncated_135_count": int(out_df["is_truncated_135"].sum()),
            "is_truncated_135_rate": round(float(out_df["is_truncated_135"].mean()), 4),
        },
        "human_evaluation_status": "PENDING_MANUAL_REVIEW",
        "examples_sample": rows[:5],
    }

    with open(summary_path, "x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[XAI DIAGNOSTICS] Đã xuất chẩn đoán tự động {n_eval} mẫu: {summary['automated_diagnostics']}")
    return summary


if __name__ == "__main__":
    run_xai_diagnostics()
