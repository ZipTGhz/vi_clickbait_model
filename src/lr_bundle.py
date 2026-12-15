"""Versioned local LR assets. Only the offline packager fits estimators."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from src.preprocess import D04_PREPROCESSING, HANDCRAFTED_FEATURE_COLS, HAS_PYVI

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "artifacts" / "phase3b"
LR_NAME = "TF-IDF + Logistic Regression"
LEGACY_LR = LR_NAME + " (legacy)"
MODEL_VERSION = "lr-h-d04-v2-1"
PACKAGES = ("scikit-learn", "numpy", "scipy", "pandas", "pyvi", "joblib")
TITLE_LIMIT, LEAD_LIMIT, BATCH_LIMIT = 500, 2500, 100
THRESHOLD_MIN, THRESHOLD_MAX = .2, .9


class InvalidInput(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    def __init__(self, requested_model, reason):
        self.requested_model = requested_model
        self.reason = reason
        super().__init__(f"{requested_model}: {reason}")


def validate_article(title, lead):
    if not isinstance(title, str) or not title.strip() or len(title) > TITLE_LIMIT:
        raise InvalidInput(f"Tiêu đề phải là văn bản có nội dung, tối đa {TITLE_LIMIT} ký tự.")
    if lead is not None and (not isinstance(lead, str) or len(lead) > LEAD_LIMIT):
        raise InvalidInput(f"Sapo phải là văn bản, tối đa {LEAD_LIMIT} ký tự.")
    return title.strip(), (lead or "").strip()


def validate_override(sensitivity):
    if sensitivity is not None and (
        isinstance(sensitivity, bool) or not isinstance(sensitivity, Real)
        or not THRESHOLD_MIN <= sensitivity <= THRESHOLD_MAX
    ):
        raise InvalidInput("Ngưỡng phải nằm trong khoảng 0,20–0,90.")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_metadata(directory):
    try:
        metadata = json.loads((Path(directory)/"metadata.json").read_text(encoding="utf-8"))
        if (metadata["schema"] != 1 or metadata["model_version"] != MODEL_VERSION
                or metadata["preprocessing"] != D04_PREPROCESSING
                or metadata["hc_order"] != HANDCRAFTED_FEATURE_COLS or metadata["dimensions"] != 15242
                or metadata["threshold_policy"]["name"] != "Balanced"):
            raise ValueError("metadata không tương thích")
        policy = metadata["threshold_policy"]
        if any(not THRESHOLD_MIN <= policy[key] <= THRESHOLD_MAX for key in ("full","masked")):
            raise ValueError("ngưỡng metadata không hợp lệ")
        if not HAS_PYVI:
            raise ValueError("thiếu PyVi")
        for package in PACKAGES:
            if version(package) != metadata["dependencies"][package]:
                raise ValueError(f"phiên bản {package} khác phiên bản đóng gói")
        return metadata
    except (OSError,ValueError,KeyError,TypeError,PackageNotFoundError) as exc:
        raise ModelUnavailable(LR_NAME,f"metadata gói LR không khả dụng ({exc})") from exc


def load_asset(directory, metadata, name, requested_model=LR_NAME):
    try:
        path = Path(directory)/name
        info = metadata["files"][name]
        if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
            raise ValueError("SHA-256/kích thước không khớp")
        return joblib.load(path)
    except Exception as exc:
        raise ModelUnavailable(requested_model,f"gói {name} không khả dụng ({type(exc).__name__}: {exc})") from exc


def load_production(directory=BUNDLE_DIR):
    metadata = read_metadata(directory)
    asset = load_asset(directory,metadata,"production.joblib")
    try:
        expected = len(asset["shared"].vocabulary_)+len(asset["title"].vocabulary_)+len(metadata["hc_order"])
        if (expected != metadata["dimensions"] or asset["lr"].coef_.shape != (1,expected)
                or list(asset["lr"].classes_) != [0,1] or asset["scaler"].n_features_in_ != len(metadata["hc_order"])
                or asset["alpha"] != metadata["alpha"]):
            raise ValueError("kích thước hoặc lớp mô hình không khớp")
        asset["feature_names"] = (
            *asset["shared"].get_feature_names_out(),*asset["title"].get_feature_names_out(),*metadata["hc_order"],
        )
    except (ValueError,AttributeError,KeyError,TypeError) as exc:
        raise ModelUnavailable(LR_NAME,str(exc)) from exc
    return metadata,asset


def matrix(asset, frame, hc_order):
    shared = asset["shared"].transform(frame["input_option_b"])
    title = asset["title"].transform(frame["title_seg"])*asset["alpha"]
    hc = asset["scaler"].transform(frame[hc_order])
    return hstack([shared,title,csr_matrix(hc)],format="csr")


def contributions(asset, row, hc_order):
    estimator = asset["lr"]
    counts = len(asset["shared"].vocabulary_),len(asset["title"].vocabulary_)
    names = asset["feature_names"]
    values = []
    for index,value in zip(row.indices,row.data,strict=True):
        weight = float(value*estimator.coef_[0,index])
        branch = "shared_tfidf" if index < counts[0] else "title_tfidf" if index < sum(counts) else "hc"
        values.append(dict(feature=str(names[index]),index=int(index),branch=branch,
                           value=float(value),contribution=weight))
    intercept = float(estimator.intercept_[0])
    logit = float(estimator.decision_function(row)[0])
    total = intercept + sum(x["contribution"] for x in values)
    if not np.isclose(logit,total,atol=1e-10,rtol=0):
        raise RuntimeError("Không tái dựng được logit LR")
    return dict(method="linear_logit_contribution",intercept=intercept,logit=logit,
                reconstructed_logit=total,positive=sorted((v for v in values if v["contribution"]>0),
                                                          key=lambda v:-v["contribution"]),
                negative=sorted((v for v in values if v["contribution"]<0),key=lambda v:v["contribution"]))
