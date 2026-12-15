"""
Module Suy diễn & Giải thích Mô hình (Unified Inference & Explainability Engine)
Phục vụ đồng thời cho:
1. Giao diện Demo Gradio (Trình diễn học thuật, so sánh đa mô hình, XAI, phân tích lỗi).
2. REST API Backend cho Chrome Extension (Quét hàng loạt tiêu đề trên trang báo & Trợ lý đọc bài chi tiết).
Extension dùng kết quả từ API cục bộ. Trọng số JavaScript chỉ là đối chứng lịch sử.
"""

import ipaddress
from importlib.util import find_spec
import json
from pathlib import Path
import re
import socket
from threading import RLock
import time
from typing import Dict, Any
import urllib.parse

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.sparse import csr_matrix, hstack

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

from src import phobert_assets
from src.lr_bundle import (BATCH_LIMIT, BUNDLE_DIR, LEGACY_LR, LR_NAME, ROOT, ModelUnavailable,
                           InvalidInput, contributions, digest, load_asset, load_production,
                           matrix, validate_article, validate_override)
from src.preprocess import (HANDCRAFTED_FEATURE_COLS, LEGACY_PREPROCESSING, prepare_article_text,
                            extract_handcrafted_features)

HANDCRAFTED_LABELS_VI = {
    "title_char_len": "Độ dài tiêu đề (ký tự)",
    "title_word_count": "Số từ đơn tiêu đề",
    "lead_char_len": "Độ dài sapo (ký tự)",
    "lead_word_count": "Số từ đơn sapo",
    "has_question": "Chứa dấu chấm hỏi (?)",
    "has_exclamation": "Chứa dấu chấm than (!)",
    "has_quotes": "Chứa dấu trích dẫn (\"...\")",
    "has_ellipsis": "Chứa dấu bỏ lửng (...)",
    "num_digits": "Số lượng con số",
    "has_number": "Có dùng con số gây chú ý",
    "all_caps_count": "Số từ viết HOA toàn bộ",
    "upper_ratio": "Tỷ lệ ký tự viết hoa",
}

SENSATIONAL_PATTERNS_VI = [
    r"\bbất\s*ngờ\b", r"\bxôn\s*xao\b", r"\bsự\s*thật\b", r"\bcái\s*kết\b",
    r"\bdanh\s*tính\b", r"\bhé\s*lộ\b", r"\btiết\s*lộ\b", r"\bngỡ\s*ngàng\b",
    r"\bchoáng\s*váng\b", r"\bsốc\b", r"\bgây\s*bão\b", r"\bdậy\s*sóng\b",
    r"\bchấn\s*động\b", r"\bkinh\s*hoàng\b", r"\bbí\s*mật\b", r"\bbí\s*ẩn\b",
    r"\bchưa\s*từng\b", r"\bít\s*ai\s*biết\b", r"\bkhông\s*ngờ\b",
    r"\bkhiến\s*ai\s*cũng\b", r"\bxót\s*xa\b", r"\brùng\s*mình\b",
    r"\bnguyên\s*nhân\s*thực\s*sự\b", r"\blý\s*do\s*khiến\b",
]

CURIOSITY_GAP_PRONOUNS = [
    "thứ này", "điều này", "người này", "cô gái này", "chàng trai này",
    "nơi này", "món ăn này", "loại quả này", "loại rau này", "hành động này",
    "câu nói này", "chi tiết này", "nhân vật này",
]


SVM = "TF-IDF + Linear SVM"
LSTM = "BiLSTM (Deep Learning)"
CNN = "TextCNN (Deep Learning)"
PHOBERT = "PhoBERT-base-v2 (Transformer)"
ENSEMBLE = "Ensemble (Đa mô hình)"
MODEL_IDS = {
    LR_NAME: "lr-h-d04-v2", LEGACY_LR: "lr-h-legacy", SVM: "linear-svm",
    LSTM: "bilstm", CNN: "textcnn", PHOBERT: "phobert-base-v2", ENSEMBLE: "ensemble-4",
}
MODELS = tuple(MODEL_IDS)
MODEL_NAMES = {identifier: name for name, identifier in MODEL_IDS.items()}
HISTORICAL_FILES = {
    SVM: "best_ml_linear_svm.joblib",
    LSTM: "best_dl_bilstm_title_lead.pt",
    CNN: "best_dl_textcnn_title_lead.pt",
    PHOBERT: "phobert_best_checkpoint/phobert_head.joblib",
    ENSEMBLE: "val_hyperparameter_benchmarks.json",
}
ENSEMBLE_MEMBERS = (SVM, LEGACY_LR, LSTM, CNN)
PHOBERT_CHECKPOINT = phobert_assets.CHECKPOINT
PHOBERT_THRESHOLD = .64  # best_threshold in the manifest-verified title+lead head.
UNVERIFIED_THRESHOLD = "Chưa xác minh ngưỡng khi thiếu sapo. Có thể dùng ngưỡng tùy chỉnh."
ARTICLE_COLUMNS = ["title_clean","lead_clean","title_seg","lead_seg","input_option_b"]
VALIDATION_THRESHOLDS = json.loads(Path(__file__).with_name("model_thresholds.json").read_text("utf-8"))


class ClickbaitInferenceEngine:
    """Load a versioned LR at startup and load explicitly requested historical models locally."""

    def __init__(self, data_dir="data/processed", results_dir="outputs/results", *, bundle_dir=BUNDLE_DIR):
        self.results_dir = Path(results_dir)
        self.bundle_dir = Path(bundle_dir)
        start = time.perf_counter()
        self.metadata,self.production = load_production(self.bundle_dir)
        self.model_load_ms = (time.perf_counter()-start)*1000
        self._lock = RLock()
        self.assets = {}
        self.load_errors = {}
        self.benchmarks = self._read_history("all_metrics.json", [])
        self.eda_stats = self._read_history("eda_statistics.json", {})
        self.feature_importance = self._read_history("feature_importance.json", {})

    def _read_history(self, name, default):
        try:
            return json.loads((self.results_dir/name).read_text("utf-8-sig"))
        except (OSError,ValueError):
            return default

    def _historical_file(self, name, model):
        # Historical joblib and Torch files are trusted only if covered by the frozen manifest.
        path = self.results_dir/name
        manifest = json.loads((ROOT/"BASELINE_ARTIFACT_MANIFEST.json").read_text("utf-8-sig"))
        expected = next((a["sha256"] for a in manifest["artifacts"] if a["path"]=="outputs/results/"+name),None)
        if not path.is_file():
            raise ModelUnavailable(model,"thiếu checkpoint "+name)
        if expected is None or digest(path)!=expected:
            raise ModelUnavailable(model,"checkpoint lỗi hoặc SHA-256 không khớp "+name)
        return path

    def _load_legacy(self, model):
        return self._load_cached(LEGACY_LR, model)

    def _threshold_policy(self, model):
        if model == LR_NAME:
            return self.metadata["threshold_policy"]
        documented = VALIDATION_THRESHOLDS["policies"].get(MODEL_IDS[model], {})
        if (documented.get("model_version") == self._model_version(model)
                and documented.get("preprocessing_version") == LEGACY_PREPROCESSING
                and {"full", "masked"} <= documented.keys()):
            return dict(name="Balanced validation 505", full=documented["full"], masked=documented["masked"],
                        source=VALIDATION_THRESHOLDS["source"])
        if model == LEGACY_LR:
            return dict(name="legacy", full=.5, masked=.5)
        threshold = PHOBERT_THRESHOLD if model == PHOBERT else .5
        return dict(name="validation-title-lead", full=threshold, masked=None)

    def _model_version(self, model):
        if model == LR_NAME:
            return self.metadata["model_version"]
        if model == LEGACY_LR:
            return self.metadata["legacy_lr_version"]
        return MODEL_IDS[model] + "-historical-1"

    def _availability_reason(self, model):
        if model in self.assets or model == LR_NAME:
            return None
        if model in self.load_errors:
            return self.load_errors[model]
        if model == LEGACY_LR and not (self.bundle_dir / "legacy.joblib").is_file():
            return "Thiếu gói legacy.joblib."
        if model in HISTORICAL_FILES and not (self.results_dir / HISTORICAL_FILES[model]).is_file():
            return "Thiếu checkpoint " + HISTORICAL_FILES[model]
        dependencies = {LSTM: (LEGACY_LR,), CNN: (LEGACY_LR,), ENSEMBLE: ENSEMBLE_MEMBERS}
        for member in dependencies.get(model, ()):
            reason = self._availability_reason(member)
            if reason:
                return f"{member}: {reason}"
        if model in (LSTM, CNN, PHOBERT) and find_spec("torch") is None:
            return "Thiếu thư viện PyTorch."
        if model == PHOBERT:
            if find_spec("transformers") is None or find_spec("huggingface_hub") is None:
                return "Thiếu thư viện Transformers hoặc huggingface_hub."
            for filename in phobert_assets.FILES:
                if phobert_assets.cached_file(filename) is None:
                    return f"Thiếu {filename} trong cache PhoBERT. Chạy python -m src.phobert_assets."
        return None

    def model_catalog(self):
        catalog = []
        for model, identifier in MODEL_IDS.items():
            try:
                reason = self._availability_reason(model)
            except (OSError, ImportError, ValueError) as exc:
                reason = f"Không kiểm tra được tài nguyên cục bộ ({type(exc).__name__})."
            loaded = model == LR_NAME or model in self.assets
            catalog.append(dict(id=identifier, name=model,
                                display_name="Logistic Regression H d04-v2" if model == LR_NAME else model,
                                model_version=self._model_version(model), status="unavailable" if reason else
                                "loaded" if loaded else "not_loaded", unavailable_reason=reason,
                                threshold_policy=self._threshold_policy(model),
                                preprocessing_version=self.metadata["preprocessing"] if model == LR_NAME else LEGACY_PREPROCESSING,
                                xai_supported=model == LR_NAME))
        return catalog

    def _load_cached(self, key, requested=None):
        requested = requested or key
        with self._lock:
            if key in self.assets:
                return self.assets[key]
            try:
                asset = self._open_legacy(key,requested)
            except ModelUnavailable as exc:
                self.load_errors[key] = exc.reason
                raise
            except Exception as exc:
                reason = f"{key} không khả dụng ({type(exc).__name__}: {exc})"
                self.load_errors[key] = reason
                raise ModelUnavailable(requested, reason) from exc
            self.assets[key] = asset
            self.load_errors.pop(key, None)
            return asset

    def _open_legacy(self, key, requested):
        if key==LEGACY_LR:
            return load_asset(self.bundle_dir,self.metadata,"legacy.joblib",requested)
        if key==SVM:
            bundle = joblib.load(self._historical_file(HISTORICAL_FILES[key], requested))
            return dict(shared=bundle["vectorizer"],title=bundle["title_vec"],scaler=bundle["scaler"],
                        alpha=bundle["title_alpha"],estimator=bundle["model"])
        if key==PHOBERT:
            bundle = joblib.load(self._historical_file(HISTORICAL_FILES[key], requested))
            from transformers import AutoTokenizer, AutoModel
            checkpoint = bundle["model_name"]
            if checkpoint != PHOBERT_CHECKPOINT or bundle["best_threshold"] != PHOBERT_THRESHOLD:
                raise ModelUnavailable(requested, "Metadata PhoBERT không khớp checkpoint lịch sử.")
            phobert_assets.verify()
            options = dict(revision=phobert_assets.REVISION, local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, **options)
            backbone = AutoModel.from_pretrained(checkpoint, add_pooling_layer=False, **options).cpu().eval()
            return bundle,tokenizer,backbone
        if key in (LSTM,CNN):
            path = self._historical_file(HISTORICAL_FILES[key], requested)
            import torch
            from src.models_dl import Vocabulary, BiLSTMClassifier, TextCNNClassifier
            legacy = self._load_legacy(requested)
            vocab = Vocabulary()
            vocab.word2idx = legacy["dl_words"]
            cls = BiLSTMClassifier if key==LSTM else TextCNNClassifier
            model = cls(vocab_size=len(vocab),hc_dim=len(HANDCRAFTED_FEATURE_COLS),dropout=.2)
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            return model.eval(),vocab,legacy["dl_scaler"]
        if key == ENSEMBLE:
            path = self._historical_file(HISTORICAL_FILES[key], requested)
            configs = json.loads(path.read_text("utf-8-sig"))["ensemble_comparison_configs"]
            config = next(r for r in configs if "Ràng buộc đủ 4 mô hình" in r["config_name"])
            weights = np.array([float(v) for v in config["weights_str"].strip("()").split(",")])
            if weights.shape != (4,) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
                raise ModelUnavailable(requested, "Trọng số Ensemble lịch sử không hợp lệ.")
            for member in ENSEMBLE_MEMBERS:
                self._load_cached(member, requested)
            return weights
        raise ModelUnavailable(requested,"model không có trong danh mục")

    def _legacy_scores(self, name, frame, hc):
        if name in (LEGACY_LR,SVM):
            asset = self._load_cached(name)
            estimator = asset["lr"] if name==LEGACY_LR else asset["estimator"]
            if name==SVM:
                # Historical artifact uses a scaler fitted on anonymous columns.
                return estimator.predict_proba(hstack([asset["shared"].transform(frame.input_option_b),
                    asset["title"].transform(frame.title_seg)*asset["alpha"],
                    csr_matrix(asset["scaler"].transform(hc.to_numpy()))],format="csr"))[:,1]
            return estimator.predict_proba(matrix(asset,frame.join(hc),HANDCRAFTED_FEATURE_COLS))[:,1]
        if name==ENSEMBLE:
            weights = self._load_cached(name)
            return weights @ np.vstack([self._legacy_scores(member, frame, hc) for member in ENSEMBLE_MEMBERS])
        if name==PHOBERT:
            bundle,tokenizer,backbone = self._load_cached(name)
            from src.models_bert import extract_phobert_embeddings
            emb = np.empty((len(frame), 1536), dtype=np.float32)
            has_lead = frame.lead_seg.ne("")
            for mask, mode in ((has_lead, "title_lead"), (~has_lead, "only_title")):
                if mask.any():
                    emb[mask] = extract_phobert_embeddings(frame[mask], tokenizer, backbone, mode=mode,
                                                           max_length=bundle["max_length"], batch_size=8)
            values = bundle["hc_scaler"].transform(hc.to_numpy())
            return bundle["clf_head"].predict_proba(bundle["scaler"].transform(np.hstack((emb,values))))[:,1]
        model,vocab,scaler = self._load_cached(name)
        import torch
        ids = [vocab.encode(s,max_len=128) for s in frame.input_option_b]
        with torch.inference_mode():
            return torch.sigmoid(model(torch.tensor(ids),torch.tensor(scaler.transform(hc.to_numpy()),
                                                                        dtype=torch.float32))).numpy().reshape(-1)

    def predict_single(self,title,lead_paragraph="",model_choice=LR_NAME,sensitivity=None,include_phobert=False,*,thresholds=None):
        # Keep include_phobert accepted for older callers. model_choice selects the only evaluated model.
        return self._predict([{"title":title,"lead_paragraph":lead_paragraph}],model_choice,sensitivity,thresholds)[0]

    def predict_batch(self,items,sensitivity=None,model_choice=LR_NAME,*,thresholds=None):
        if not isinstance(items,list) or not 1<=len(items)<=BATCH_LIMIT:
            raise InvalidInput(f"Lô phải có 1–{BATCH_LIMIT} bài.")
        return self._predict(items,model_choice,sensitivity,thresholds)

    def _predict(self,items,model,sensitivity,thresholds):
        start = time.perf_counter()
        validate_override(sensitivity)
        if thresholds is not None:
            if sensitivity is not None or not isinstance(thresholds,dict) or set(thresholds) - {"full","masked"}:
                raise InvalidInput("Dùng sensitivity hoặc thresholds gồm full và masked.")
            for override in thresholds.values():
                validate_override(override)
        model = MODEL_NAMES.get(model, model)
        if model not in MODELS:
            raise ModelUnavailable(model,"model không có trong danh mục")
        prep = self.metadata["preprocessing"] if model==LR_NAME else LEGACY_PREPROCESSING
        inputs = []
        for item in items:
            if not isinstance(item,dict):
                raise InvalidInput("Mỗi phần tử của lô phải là một bài báo.")
            if "id" in item and (not isinstance(item["id"],str) or not item["id"].strip() or len(item["id"])>128):
                raise InvalidInput("ID bài báo phải có nội dung và tối đa 128 ký tự.")
            inputs.append(validate_article(item.get("title"),item.get("lead_paragraph")))
        frame = pd.DataFrame([prepare_article_text(*x,version=prep) for x in inputs],columns=ARTICLE_COLUMNS)
        if frame.title_clean.str.strip().eq("").any():
            raise InvalidInput("Tiêu đề cần có nội dung sau khi làm sạch.")
        hc = extract_handcrafted_features(frame)[HANDCRAFTED_FEATURE_COLS]
        if model==LR_NAME:
            design = matrix(self.production,frame.join(hc),self.metadata["hc_order"])
            scores = self.production["lr"].predict_proba(design)[:,1]
        else:
            try:
                scores = self._legacy_scores(model,frame,hc)
            except ModelUnavailable:
                raise
            except Exception as exc:
                raise ModelUnavailable(model,f"suy diễn không khả dụng ({type(exc).__name__}: {exc})") from exc
        if np.shape(scores) != (len(items),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ModelUnavailable(model, "Mô hình trả điểm phân loại không hợp lệ.")
        results = []
        policy = self._threshold_policy(model)
        for i,(text,score) in enumerate(zip(frame.itertuples(index=False),scores,strict=True)):
            mode = "full" if text.lead_seg else "masked"
            override = sensitivity if thresholds is None else thresholds.get(mode)
            th = float(override) if override is not None else policy[mode]
            xai = contributions(self.production,design[i],self.metadata["hc_order"]) if model==LR_NAME else None
            result = self._response(model,prep,mode,float(score),th,override is not None,policy["name"],
                                    text,hc.iloc[i],xai,inputs[i])
            result["threshold_policy_reference"] = policy.get("source")
            if "id" in items[i]:
                result["id"] = items[i]["id"]
            results.append(result)
        elapsed = (time.perf_counter()-start)*1000
        for result in results:
            result["infer_time_ms"] = elapsed
        return results

    def _response(self,model,prep,mode,score,threshold,override,policy,text,hc,xai,raw):
        positive = score >= threshold if threshold is not None else None
        level = ("red" if score >= max(threshold + .12, .62) else "yellow") if positive else "green"
        verdict = "TIN GIẬT TÍT / CÂU VIEW" if positive else "TIN KHÔNG GIẬT TÍT"
        if positive is None:
            level, verdict = "unclassified", "Chưa có ngưỡng cảnh báo"
        triggers = []
        if xai:
            triggers = [{"word":v["feature"].replace("_"," "),"weight":v["contribution"],"branch":v["branch"]}
                        for v in xai["positive"] if v["branch"]!="hc"][:8]
        reasons = (["Đóng góp có dấu được tính trên logit từ đặc trưng và hệ số LR."] if xai
                   else ["Chưa cung cấp giải thích riêng cho mô hình lịch sử này."])
        label = ("clickbait" if positive else "non-clickbait") if positive is not None else None
        badge = "Chưa phân loại" if positive is None else "Cảnh báo" if positive else "Trung lập"
        return dict(label=label,is_clickbait=positive,score=score,
                    prob_clickbait=score,prob_non_clickbait=1-score,score_calibrated=False,
                    badge_level=level,badge_text=f"{badge} · điểm {score:.0%}",
                    verdict_vi=verdict,selected_model=model,model_scores={model:score},
                    requested_model=model,effective_model=model,model_id=MODEL_IDS[model],
                    model_version=self._model_version(model),fallback_reason=None,
                    preprocessing_version=prep,input_mode=mode,effective_threshold=threshold,
                    threshold_source="explicit_override" if override else "unverified" if threshold is None else "model_default",
                    threshold_policy=policy,threshold_warning=UNVERIFIED_THRESHOLD if threshold is None else None,
                    preprocessing=dict(raw_title=raw[0],raw_lead=raw[1],title_clean=text.title_clean,
                                       lead_clean=text.lead_clean,title_seg=text.title_seg,lead_seg=text.lead_seg),
                    handcrafted_features=[dict(key=k,name_vi=HANDCRAFTED_LABELS_VI[k],value=float(hc[k]))
                                          for k in HANDCRAFTED_FEATURE_COLS],
                    xai=xai,token_highlights=[(text.title_clean,None)],trigger_words=triggers,orthodox_words=[],
                    reasons_vi=reasons,semantic_gap=self._compute_semantic_gap(text.title_clean,text.lead_clean,score),
                    quick_summary=self._build_quick_summary(text.title_clean,text.lead_clean),
                    # Deprecated response fields. Keep the legacy strings for older clients.
                    declickbait_title="",rewrite_method="heuristic")

    def _compute_semantic_gap(self, title_clean: str, lead_clean: str, prob: float) -> Dict[str, Any]:
        """Phân tích độ tương đồng và độ lệch thông tin giữa Title và Lead Paragraph."""
        if not lead_clean or len(lead_clean.split()) < 6:
            return {
                "has_gap": False,
                "overlap_ratio": 1.0,
                "level": "Chưa có Sapo",
                "message": "Chưa có đoạn mở đầu (sapo) để đối chiếu ngữ nghĩa với tiêu đề.",
            }

        stop_words = {"của", "và", "các", "những", "trong", "với", "cho", "được", "một", "người", "khi", "đã", "là", "có", "tại", "về", "này"}
        t_words = {w.lower().strip(".,?!\"'()") for w in title_clean.split() if len(w) > 2} - stop_words
        l_words = {w.lower().strip(".,?!\"'()") for w in lead_clean.split() if len(w) > 2} - stop_words

        if not t_words:
            overlap = 0.5
        else:
            overlap = len(t_words & l_words) / len(t_words)

        has_sensational_title = any(re.search(pat, title_clean.lower()) for pat in SENSATIONAL_PATTERNS_VI)
        has_sensational_lead = any(re.search(pat, lead_clean.lower()) for pat in SENSATIONAL_PATTERNS_VI)

        if (has_sensational_title and not has_sensational_lead) or (prob >= 0.55 and overlap < 0.35):
            return {
                "has_gap": True,
                "overlap_ratio": round(overlap, 2),
                "level": "Độ lệch cao",
                "message": "Tiêu đề dùng từ ngữ phóng đại/giấu thông tin, trong khi đoạn mở đầu (sapo) trình bày sự việc bình thường và cụ thể hơn.",
            }
        elif prob >= 0.50:
            return {
                "has_gap": True,
                "overlap_ratio": round(overlap, 2),
                "level": "Cần lưu ý",
                "message": "Tiêu đề chỉ trích xuất một chi tiết gây tò mò nhất từ đoạn sapo để thu hút lượt nhấp.",
            }
        else:
            return {
                "has_gap": False,
                "overlap_ratio": round(overlap, 2),
                "level": "Nhất quán",
                "message": "Tiêu đề phản ánh trung thực và sát với nội dung tóm tắt ở đoạn mở đầu (sapo).",
            }

    def _build_quick_summary(self, title_clean: str, lead_clean: str) -> str:
        """Trích xuất tóm tắt ngắn gọn (1-2 câu) từ Sapo để người dùng đọc nhanh trên Hover Tooltip."""
        if lead_clean and len(lead_clean.strip()) >= 15:
            sentences = re.split(r"(?<=[.!?])\s+", lead_clean.strip())
            summary = sentences[0]
            if len(summary) < 65 and len(sentences) > 1:
                summary = f"{summary} {sentences[1]}"
            if len(summary) > 190:
                summary = summary[:187].rstrip() + "..."
            return summary
        return "Bài viết chưa cung cấp đoạn tóm tắt (sapo) đi kèm trên trang danh sách."

def _validate_public_http_url(url: str) -> str:
    """Xác thực URL là HTTP/HTTPS công cộng hợp lệ, chống SSRF vào loopback/private IP."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("URL không hợp lệ. Vui lòng nhập đường dẫn bắt đầu bằng http:// hoặc https://")

    host = parsed.hostname.strip().lower()
    if host in ("localhost", "localhost.localdomain"):
        raise ValueError("Từ chối truy cập địa chỉ nội bộ (SSRF protection).")

    try:
        addr_infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Không thể phân giải tên miền: {host}") from exc

    if not addr_infos:
        raise ValueError(f"Không tìm thấy địa chỉ IP cho tên miền: {host}")

    for info in addr_infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError("Từ chối truy cập địa chỉ IP nội bộ hoặc đặc biệt (SSRF protection).")
    return url


def extract_article_from_url(url: str, timeout: int = 8, max_bytes: int = 2 * 1024 * 1024) -> Dict[str, str]:
    """
    Tự động tải và bóc tách Tiêu đề (`title`), Đoạn mở đầu (`lead_paragraph`) và Nguồn báo (`source`)
    từ URL bài báo tiếng Việt (có kiểm tra chống SSRF và giới hạn dung lượng tải).
    """
    current_url = _validate_public_http_url(url)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
    }

    resp = None
    for _ in range(4):
        _validate_public_http_url(current_url)
        resp = requests.get(current_url, headers=headers, timeout=timeout, allow_redirects=False, stream=True)
        if 300 <= resp.status_code < 400 and resp.headers.get("Location"):
            next_url = urllib.parse.urljoin(current_url, resp.headers["Location"])
            resp.close()
            current_url = next_url
            continue
        break

    assert resp is not None
    resp.raise_for_status()
    chunks = []
    downloaded = 0
    for chunk in resp.iter_content(chunk_size=16384):
        if not chunk:
            continue
        chunks.append(chunk)
        downloaded += len(chunk)
        if downloaded >= max_bytes:
            break
    raw_bytes = b"".join(chunks)[:max_bytes]
    encoding = resp.encoding or resp.apparent_encoding or "utf-8"
    resp.close()
    html = raw_bytes.decode(encoding, errors="replace")

    domain = urllib.parse.urlparse(current_url).netloc.replace("www.", "")
    title = ""
    lead = ""

    if HAS_BS4:
        soup = BeautifulSoup(html, "html.parser")

        h1 = soup.select_one(
            "h1.title-detail, h1.article-title, h1.the-article-title, "
            "h1.kbwc-title, h1.detail-title, h1"
        )
        if h1 and h1.get_text(strip=True):
            title = h1.get_text(" ", strip=True)
        else:
            og_title = soup.find("meta", property="og:title") or soup.find("title")
            if og_title:
                title = og_title.get("content", "") if og_title.has_attr("content") else og_title.get_text(strip=True)

        sapo_el = soup.select_one(
            "p.description, h2.sapo, div.sapo, h2.detail-sapo, p.the-article-summary, "
            "h2.kbwc-sapo, .singular-sapo, .article-sapo, .summary, .cms-desc"
        )
        if sapo_el and sapo_el.get_text(strip=True):
            lead = sapo_el.get_text(" ", strip=True)
        else:
            og_desc = soup.find("meta", property="og:description") or soup.find("meta", attrs={"name": "description"})
            if og_desc and og_desc.has_attr("content"):
                lead = og_desc["content"].strip()
    else:
        m_title = re.search(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']', html, re.I)
        if m_title:
            title = m_title.group(1)
        m_desc = re.search(r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\']([^"\']+)["\']', html, re.I)
        if m_desc:
            lead = m_desc.group(1)

    return {"url":current_url,"source":domain,"title":title,"lead_paragraph":lead}
