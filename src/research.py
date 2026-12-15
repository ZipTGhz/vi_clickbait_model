"""Hợp đồng dữ liệu nghiên cứu. Không đọc dữ liệu hoặc khởi tạo model khi import."""
from dataclasses import dataclass
import hashlib
import json
from typing import Callable

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.evaluate import compute_metrics

TITLE = "Only Title"
BOTH = "Title + Lead"
LR = "TF-IDF + Logistic Regression"
SVM = "TF-IDF + Linear SVM"
PB = "PhoBERT-base-v2"
ENSEMBLE = "Hybrid Ensemble (Title + Lead)"
COMPONENTS = tuple(f"{name} ({BOTH})" for name in (SVM, LR, "BiLSTM", "TextCNN"))


@dataclass(frozen=True)
class Fitted:
    group: str
    predict: Callable
    threshold: float
    settings: dict
    seconds: float
    validation_probabilities: np.ndarray | None = None


def validate_frame(frame):
    for col in ("id", "group_id"):
        if frame[col].isna().any() or frame[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Thiếu {col}")
    if frame.id.duplicated().any() or set(frame.label_id) != {0, 1}:
        raise ValueError("ID trùng hoặc thiếu một trong hai lớp 0/1")


def check_splits(*frames):
    ids, groups = set(), set()
    for frame in frames:
        validate_frame(frame)
        if ids.intersection(frame.id) or groups.intersection(frame.group_id):
            raise ValueError("Trùng id hoặc group_id giữa các phần dữ liệu")
        ids.update(frame.id)
        groups.update(frame.group_id)


def grouped_splits(frame, n, seed=42):
    validate_frame(frame)
    if frame.group_id.nunique() < n:
        raise ValueError("Không đủ nhóm để chia fold")
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    for a, b in splitter.split(frame, frame.label_id, frame.group_id):
        check_splits(frame.iloc[a], frame.iloc[b])
        yield a, b


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def lock_selection(directory, config):
    path = directory / "selection.lock.json"
    write_json(path, config)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_selection(directory, digest):
    data = (directory / "selection.lock.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Cấu hình đã thay đổi sau khi khóa")
    return json.loads(data)


def decisions(scores, threshold, n):
    p = np.asarray(scores, dtype=float)
    if p.shape != (n,) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Vector xác suất không hợp lệ")
    if not 0 <= threshold <= 1:
        raise ValueError("Ngưỡng không hợp lệ")
    return (p >= threshold).astype(int)


def score(y_true, scores, threshold, group="", model="", variant="", seconds=0., ms=0.):
    truth = np.asarray(y_true)
    if truth.ndim != 1 or set(truth) != {0, 1}:
        raise ValueError("Cần hai lớp để tính ROC-AUC")
    pred = decisions(scores, threshold, len(truth))
    row = compute_metrics(truth, pred, scores, group, model, variant, seconds, ms)
    (tn, fp), (fn, tp) = row["confusion_matrix"]
    if not np.array_equal([tn, fp, fn, tp], np.bincount(2*truth.astype(int) + pred, minlength=4)):
        raise AssertionError("Ma trận không khớp vector dự đoán")
    positive = 2*tp / (2*tp + fp + fn)
    negative = 2*tn / (2*tn + fp + fn)
    expected = dict(accuracy=(tn+tp)/len(truth), precision_clickbait=tp/max(tp+fp, 1),
                    recall_clickbait=tp/(tp+fn), f1_clickbait=positive,
                    f1_non_clickbait=negative, macro_f1=(positive+negative)/2)
    for key, value in expected.items():
        if not np.isclose(row[key], value, atol=1e-12, rtol=0):
            raise AssertionError(f"{key} không khớp confusion matrix")
    row["threshold"] = float(threshold)
    return row, pred


def prediction_pair(frame, predictions, name):
    validate_frame(frame)
    if not predictions or name not in predictions:
        raise ValueError(f"Thiếu prediction của {name}")
    record = predictions[name]
    fields = {"model", "ids", "y_true", "y_pred", "y_prob", "threshold"}
    if not isinstance(record, dict) or not fields.issubset(record) or record["model"] != name:
        raise ValueError(f"Sai hoặc thiếu dữ liệu của {name}")
    for column, key in (("id", "ids"), ("label_id", "y_true")):
        if not np.array_equal(frame[column].to_numpy(), record[key]):
            raise ValueError(f"{name}: sai {column} hoặc thứ tự")
    probs = np.asarray(record["y_prob"], dtype=float)
    pred = decisions(probs, record["threshold"], len(frame))
    if not np.array_equal(record["y_pred"], pred):
        raise ValueError(f"{name}: prediction không khớp ngưỡng")
    return probs, pred
