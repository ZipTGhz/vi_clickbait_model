"""
Script điều phối toàn bộ Pipeline từ A đến Z cho Bài tập lớn NLP: Phát hiện Clickbait Tiếng Việt.
Thực hiện tuần tự:
1. Tiền xử lý dữ liệu đặc thù (Missing values, lỗi dính địa danh VnExpress, lỗi đuôi báo Báo Mới, chuẩn hóa Unicode/dấu thanh, tách từ PyVi, gom cụm tiêu đề & chia tập StratifiedGroupKFold 70/15/15).
2. Khám phá dữ liệu (EDA) và sinh 5 bộ biểu đồ phân tích lưu vào outputs/figures/.
3. Huấn luyện & đánh giá Nhóm 1 (Baseline ML: Naive Bayes, Logistic Regression, Linear SVM, Random Forest, XGBoost) + Feature Importance.
4. Huấn luyện & đánh giá Nhóm 2 (Deep Learning: BiLSTM, TextCNN).
5. Benchmark chi tiết tìm kiếm lưới hệ số alpha (0.50 -> 2.00) và trọng số Ensemble trên tập Validation.
6. Trích xuất đặc trưng & Linear Probe Nhóm 3 (Transformer SOTA: PhoBERT-base-v2 với Only Title & Title + Lead) + Error Analysis.
7. Tổng hợp kết quả Hybrid Ensemble tối ưu trên Validation, lưu model_benchmarks.json / all_metrics.json, vẽ biểu đồ đánh giá & chạy kiểm định thống kê (5-Fold CV, Bootstrap, LOSO).
"""

import os
import sys
import json
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

from src.preprocess import run_preprocessing_pipeline
from src.evaluate import compute_metrics, generate_eda_figures, plot_evaluation_charts
from src.models_ml import run_ml_experiments
from src.models_dl import run_dl_experiments
from src.models_bert import run_bert_experiments
from src.benchmark_val_selection import run_validation_selection_benchmarks
from src.statistical_evaluation import run_statistical_evaluation


def main():
    print("=" * 90)
    print("BẮT ĐẦU PIPELINE PHÁT HIỆN CLICKBAIT TIẾNG VIỆT (NLP CLICKBAIT DETECTION)")
    print("=" * 90)

    # Bước 1 & 2: Tiền xử lý dữ liệu và Khám phá dữ liệu (EDA)
    train_df, val_df, test_df = run_preprocessing_pipeline(
        raw_csv_path="clickbait_dataset_vietnamese.csv",
        output_dir="data/processed",
        raw_copy_dir="data/raw",
        results_dir="outputs/results",
        random_state=42,
    )

    full_df = pd.read_csv("data/processed/full_processed.csv", encoding="utf-8")
    generate_eda_figures(full_df, figures_dir="outputs/figures", results_dir="outputs/results")

    # Bước 3.1: Huấn luyện Nhóm 1 - Học máy truyền thống (ML Baselines)
    ml_results, ml_preds = run_ml_experiments(
        train_df, val_df, test_df, results_dir="outputs/results", figures_dir="outputs/figures"
    )

    # Bước 3.2: Huấn luyện Nhóm 2 - Học sâu truyền thống (BiLSTM, TextCNN)
    dl_results, dl_preds = run_dl_experiments(
        train_df, val_df, test_df, results_dir="outputs/results"
    )

    # Bước 3.2b: Benchmark chi tiết tìm kiếm lưới hệ số alpha (0.50 -> 2.00) và trọng số Ensemble trên tập Validation
    run_validation_selection_benchmarks(
        data_dir="data/processed", results_dir="outputs/results", figures_dir="outputs/figures"
    )

    # Bước 3.3: Trích xuất đặc trưng & Linear Probe Nhóm 3 - PhoBERT-base-v2 & Phân tích lỗi
    bert_results, bert_preds, _ = run_bert_experiments(
        train_df, val_df, test_df, results_dir="outputs/results", data_dir="data/processed"
    )

    # Bước 3.4: Tính Hybrid Ensemble trên tập Test từ bộ trọng số 4 mô hình tốt nhất trên Validation
    with open("outputs/results/val_hyperparameter_benchmarks.json", "r", encoding="utf-8") as f:
        val_bench = json.load(f)
    cfg_4m = next(c for c in val_bench["ensemble_comparison_configs"] if "Ràng buộc đủ 4 mô hình" in c["config_name"])
    w_svm, w_lr, w_lstm, w_cnn = [float(x) for x in cfg_4m["weights_str"].strip("()").split(",")]

    y_test = test_df["label_id"].values
    p_ens = (
        w_svm * ml_preds["TF-IDF + Linear SVM (Title + Lead)"]["y_prob"]
        + w_lr * ml_preds["TF-IDF + Logistic Regression (Title + Lead)"]["y_prob"]
        + w_lstm * dl_preds["BiLSTM (Title + Lead)"]["y_prob"]
        + w_cnn * dl_preds["TextCNN (Title + Lead)"]["y_prob"]
    )
    y_ens = (p_ens >= 0.50).astype(int)
    ens_infer_ms = (
        next(r["infer_ms_per_sample"] for r in ml_results if r["model"] == "TF-IDF + Linear SVM" and r["input_type"] == "Title + Lead")
        + next(r["infer_ms_per_sample"] for r in ml_results if r["model"] == "TF-IDF + Logistic Regression" and r["input_type"] == "Title + Lead")
        + next(r["infer_ms_per_sample"] for r in dl_results if r["model"] == "BiLSTM" and r["input_type"] == "Title + Lead")
        + next(r["infer_ms_per_sample"] for r in dl_results if r["model"] == "TextCNN" and r["input_type"] == "Title + Lead")
    )
    ens_metrics = compute_metrics(
        y_true=y_test,
        y_pred=y_ens,
        y_prob=p_ens,
        model_group="Hybrid Ensemble",
        model_name="Hybrid Ensemble (SVM + LR + BiLSTM + TextCNN)",
        input_type="Title + Lead",
        train_time_sec=0.0,
        infer_time_ms_per_sample=round(ens_infer_ms, 3),
    )

    # Bước 4: Tổng hợp kết quả và vẽ biểu đồ đánh giá
    all_results = ml_results + dl_results + bert_results + [ens_metrics]
    all_preds = {}
    all_preds.update(ml_preds)
    all_preds.update(dl_preds)
    all_preds.update(bert_preds)
    all_preds["Hybrid Ensemble (Title + Lead)"] = {
        "y_pred": y_ens,
        "y_prob": p_ens,
        "macro_f1": ens_metrics["macro_f1"],
    }

    selected_keys_for_plots = [
        "TF-IDF + Naive Bayes (Title + Lead)",
        "TF-IDF + Logistic Regression (Title + Lead)",
        "TF-IDF + Linear SVM (Title + Lead)",
        "TF-IDF + Random Forest (Title + Lead)",
        "TF-IDF + XGBoost (Title + Lead)",
        "BiLSTM (Title + Lead)",
        "TextCNN (Title + Lead)",
        "PhoBERT-base-v2 (Only Title)",
        "PhoBERT-base-v2 (Title + Lead)",
        "Hybrid Ensemble (Title + Lead)",
    ]
    filtered_preds = {k: all_preds[k] for k in selected_keys_for_plots if k in all_preds}

    plot_evaluation_charts(
        results_list=all_results,
        predictions_dict=filtered_preds,
        y_true=y_test,
        figures_dir="outputs/figures",
        results_dir="outputs/results",
    )

    for out_name in ("all_metrics.json", "model_benchmarks.json"):
        with open(os.path.join("outputs/results", out_name), "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

    # Bước 5: Chạy kiểm định thống kê & Ablation Study
    run_statistical_evaluation(
        data_dir="data/processed",
        results_dir="outputs/results",
        all_preds=all_preds,
    )

    print("\n" + "=" * 90)
    print("BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM TRÊN TẬP TEST:")
    print("=" * 90)
    with open("outputs/results/model_comparison.md", "r", encoding="utf-8") as f:
        print(f.read())
    print("=" * 90)
    print("HOÀN TẤT PIPELINE THÀNH CÔNG!")


if __name__ == "__main__":
    main()
