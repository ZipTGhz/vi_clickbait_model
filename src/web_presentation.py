"""Presentation for the local Gradio interface. It consumes recorded results and model evidence."""
from html import escape
import json
from pathlib import Path

import pandas as pd

from src.lr_bundle import LR_NAME

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "runs"
BRANCHES = {
    "shared_tfidf": "TF-IDF tiêu đề và sapo",
    "title_tfidf": "TF-IDF riêng cho tiêu đề",
    "hc": "Đặc trưng thủ công",
}
SCOPE = "Điểm phân loại chưa hiệu chỉnh phản ánh dấu hiệu giật tít. Độ xác thực nội dung bài báo cần được kiểm chứng riêng."

MODEL_DISPLAY_NAMES = {
    "lr-h-d04-v2": "Logistic Regression H d04-v2",
    "lr-h-legacy": "TF-IDF + Logistic Regression (legacy)",
    "linear-svm": "TF-IDF + Linear SVM",
    "bilstm": "BiLSTM (Deep Learning)",
    "textcnn": "TextCNN (Deep Learning)",
    "phobert-base-v2": "PhoBERT-base-v2 (giữ nguyên tham số) + LR",
    "ensemble-4": "Tổ hợp có trọng số (4 mô hình)",
}

MODEL_WARM_LATENCY = {
    "lr-h-d04-v2": "~10 ms",
    "lr-h-legacy": "~10 ms",
    "linear-svm": "~10 ms",
    "bilstm": "~6 ms",
    "textcnn": "~6 ms",
    "phobert-base-v2": "~89 ms",
    "ensemble-4": "~14 ms",
}

MODEL_COLD_HINT = {
    "phobert-base-v2": "ước tính 8–10 giây lần đầu",
    "bilstm": "ước tính 2–3 giây lần đầu",
    "textcnn": "ước tính 2–3 giây lần đầu",
    "ensemble-4": "ước tính 2–4 giây lần đầu",
}


def number(value, digits=3):
    if value is None:
        return "Chưa xác minh"
    return f"{float(value):.{digits}f}".replace(".", ",")


def pct_int(value):
    if value is None:
        return "Chưa xác minh"
    return f"{round(float(value) * 100)}%"


def verdict(result):
    if result["is_clickbait"] is None:
        return "Chưa có ngưỡng cảnh báo"
    return "Có dấu hiệu clickbait" if result["is_clickbait"] else "Dưới ngưỡng cảnh báo"


def severity_badge(result):
    if result["is_clickbait"] is None:
        return "Chỉ có điểm", "neutral"
    level = result.get("badge_level", "green")
    if level == "red":
        return "Cảnh báo · Mức cao", "red"
    if level == "yellow":
        return "Chú ý · Đạt ngưỡng", "yellow"
    return "Dưới ngưỡng", "green"


def threshold_source(result):
    if result["threshold_source"] == "unverified":
        return result["threshold_warning"]
    return "Tùy chỉnh" if result["threshold_source"] == "explicit_override" else result["threshold_policy"]


def error_card(title, message):
    return (
        '<section class="acb-state acb-state-error" role="alert">'
        '<div class="acb-error-row">'
        '<span class="acb-error-mark" aria-hidden="true">'
        '<svg class="acb-icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9.5"/><line x1="12" y1="8" x2="12" y2="12.5"/>'
        '<line x1="12" y1="16" x2="12.01" y2="16"/></svg></span>'
        f'<div class="acb-error-copy"><h3>{escape(title)}</h3><p>{escape(message)}</p></div>'
        '</div></section>'
    )


EMPTY_RESULT = """
<section class="acb-state acb-state-empty">
  <div class="acb-empty-head">
    <span class="acb-empty-mark" aria-hidden="true">
      <svg class="acb-icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 2.5 4.5 5.5v5.7c0 4.9 3.2 9.3 7.5 10.6 4.3-1.3 7.5-5.7 7.5-10.6V5.5L12 2.5Z"/>
        <path d="M8.5 12.2h7"/>
      </svg>
    </span>
    <div>
      <h3>Sẵn sàng phân tích tiêu đề</h3>
      <p>Dán URL, nhập tiêu đề thủ công hoặc bấm <strong>Nạp bài mẫu</strong> để kiểm tra điểm phân loại, ngưỡng cảnh báo và các dấu hiệu mô hình sử dụng.</p>
    </div>
  </div>
  <div class="acb-empty-steps">
    <div class="acb-empty-step"><strong>1. Nhập hoặc dán URL</strong><span>Hỗ trợ độc lập cả chế độ có sapo và thiếu sapo.</span></div>
    <div class="acb-empty-step"><strong>2. Chọn 1 trong 7 mô hình</strong><span>Mặc định LR H d04-v2 (có XAI, ~10 ms).</span></div>
    <div class="acb-empty-step"><strong>3. Xem điểm và giải thích</strong><span>Điểm, ngưỡng và đóng góp của đặc trưng với LR mặc định.</span></div>
  </div>
</section>
"""


def model_status_html(catalog_item, mode, full_pct, masked_pct):
    if not catalog_item:
        return ""
    model_id = catalog_item.get("id", "")
    display_name = catalog_item.get("display_name") or catalog_item.get("name") or model_id
    status = catalog_item["status"]
    xai = catalog_item.get("xai_supported", False)
    policy = catalog_item.get("threshold_policy") or {}
    def_full = number(policy.get("full"), 2)
    def_masked = number(policy.get("masked"), 2)
    warm_ms = MODEL_WARM_LATENCY.get(model_id, "")
    cold_hint = MODEL_COLD_HINT.get(model_id, "")

    if status == "loaded":
        loaded_text = f"Đã nạp · {warm_ms}" if warm_ms else "Đã nạp sẵn"
        status_pill = f'<span class="acb-mini-pill is-green"><span class="acb-dot" aria-hidden="true"></span>{loaded_text}</span>'
    elif status == "unavailable":
        status_pill = '<span class="acb-mini-pill is-red"><span class="acb-dot" aria-hidden="true"></span>Không khả dụng</span>'
    else:
        status_pill = '<span class="acb-mini-pill is-amber"><span class="acb-dot" aria-hidden="true"></span>Nạp lần đầu khi phân tích</span>'
    xai_pill = '<span class="acb-mini-pill is-slate">Hỗ trợ XAI</span>' if xai else '<span class="acb-mini-pill is-neutral">Chưa có XAI</span>'
    meta_note = f'<span class="acb-meta-hint">{escape(cold_hint) if status == "not_loaded" and cold_hint else "7 cấu hình (ML, DL, PhoBERT và tổ hợp)"}</span>'

    is_custom = mode is True or mode == "Tùy chỉnh"
    full_custom_val = number(float(full_pct) / 100.0, 2)
    masked_custom_val = number(float(masked_pct) / 100.0, 2)
    if is_custom:
        full_box = f'<span class="acb-thresh-val is-custom">Tùy chỉnh: {int(round(full_pct))}%</span>'
        masked_box = f'<span class="acb-thresh-val is-custom">Tùy chỉnh: {int(round(masked_pct))}%</span>'
    else:
        full_box = f'<span class="acb-thresh-val">Mặc định: {def_full}</span>'
        masked_box = f'<span class="acb-thresh-val">Mặc định: {def_masked}</span>'

    reason = ""
    if status == "unavailable" and catalog_item.get("unavailable_reason"):
        reason = f'<p class="acb-model-warn">{escape(catalog_item["unavailable_reason"])}</p>'

    return (
        f'<div class="acb-model-meta" data-model-id="{escape(model_id)}" data-model-status="{escape(status)}" data-model-name="{escape(display_name)}" '
        f'data-cold-hint="{escape(cold_hint)}">'
        f'<div class="acb-model-pills">{status_pill}{xai_pill}{meta_note}</div>'
        f'<div class="acb-dual-thresh-grid">'
        f'<div class="acb-thresh-box"><span>Có sapo</span>{full_box}</div>'
        f'<div class="acb-thresh-box"><span>Thiếu sapo</span>{masked_box}</div>'
        f'</div>'
        f'{reason}</div>'
    )


def _hc_label(item):
    labels = {"has_number": "Có chữ số", "num_digits": "Số cụm chữ số"}
    return labels.get(item["key"], item["name_vi"])


def _explanation(result):
    xai = result.get("xai")
    if result["effective_model"] != LR_NAME or not xai or xai["method"] != "linear_logit_contribution":
        return '<p class="acb-muted">Mô hình này chưa cung cấp đóng góp đặc trưng.</p>', ""
    names = {item["key"]: _hc_label(item) for item in result["handcrafted_features"]}
    all_rows = list(xai["positive"][:5]) + list(xai["negative"][:5])
    max_abs = max((abs(item["contribution"]) for item in all_rows), default=1.0) or 1.0
    groups, table = [], []
    for key, heading, sign in (("positive", "Làm tăng điểm giật tít", "+"), ("negative", "Làm giảm điểm giật tít", "−")):
        rows = xai[key][:5]
        chips_html = []
        seen = set()
        for item in rows:
            branch, name = item["branch"], item["feature"]
            label = names.get(name, name) if branch == "hc" else f'“{name.replace("_", " ")}”'
            contrib = item["contribution"]
            bar_pct = min(100.0, max(6.0, abs(contrib) / max_abs * 100.0))
            sign_cls = "is-pos" if contrib >= 0 else "is-neg"
            table.append(
                f'<tr>'
                f'<th scope="row">{escape(label if branch == "hc" else name.replace("_", " "))}</th>'
                f'<td><span class="acb-branch-tag">{escape(BRANCHES[branch])}</span></td>'
                f'<td class="acb-num"><div class="acb-contrib-flex">'
                f'<div class="acb-contrib-bar-wrap"><span class="acb-contrib-bar {sign_cls}" style="width:{bar_pct:.1f}%"></span></div>'
                f'<span class="acb-contrib-val {sign_cls}">{contrib:+.4f}</span>'
                f'</div></td></tr>'
            )
            if label not in seen and len(chips_html) < 4:
                seen.add(label)
                weight = f'{contrib:+.2f}'.replace(".", ",")
                chips_html.append(
                    f'<li class="acb-token-chip"><span>{escape(label)}</span>'
                    f'<span class="acb-token-weight is-{key}">{weight}</span></li>'
                )
        body = f'<ul class="acb-chips">{"".join(chips_html)}</ul>' if chips_html else '<p class="acb-muted">Không có trong kết quả này.</p>'
        groups.append(
            f'<section class="acb-panel-block acb-{key}">'
            f'<h4 class="acb-subblock-title"><span>{heading}</span><span class="acb-sign" aria-hidden="true">{sign}</span></h4>'
            f'{body}</section>'
        )
    simple = (
        '<div class="acb-xai-head"><h3>Dấu hiệu mô hình sử dụng (XAI)</h3>'
        '<span class="acb-muted">Đóng góp vào logit của bài đang xét</span></div>'
        f'<div class="acb-evidence-grid">{"".join(groups)}</div>'
    )
    technical = (
        '<div class="acb-tech-section">'
        '<div class="acb-tech-section-head"><h4>Đóng góp có dấu vào logit của Logistic Regression</h4>'
        f'<span class="acb-tech-stat">Logit {number(xai["logit"], 4)} · Intercept {number(xai["intercept"], 4)}</span></div>'
        '<div class="acb-scroll" tabindex="0" role="region" aria-label="Bảng đóng góp XAI">'
        '<table class="acb-ed-table acb-xai-table"><thead><tr><th>Feature (Đặc trưng)</th><th>Branch (Nhánh)</th><th class="acb-num">Logit contribution</th></tr></thead>'
        f'<tbody>{"".join(table)}</tbody></table></div>'
        '<p class="acb-tech-note">Đóng góp tuyến tính cục bộ vào logit của mô hình Logistic Regression. Dấu và độ lớn không cho biết quan hệ nhân quả.</p>'
        '</div>'
    )
    return simple, technical


def build_verdict_card_html(result):
    level = result["badge_level"]
    threshold = result["effective_threshold"]
    marker = (
        f'<span class="acb-score-marker" style="left:{threshold:.4%}" aria-hidden="true">'
        f'<span class="acb-marker-cap">Ngưỡng {pct_int(threshold)}</span></span>'
        if threshold is not None else ""
    )
    score = result["score"]
    percentage = number(score * 100, 2) + "%"
    sev_label, sev_cls = severity_badge(result)
    simple, technical = _explanation(result)
    prep = result["preprocessing"]
    mode = "Có sapo" if result["input_mode"] == "full" else "Thiếu sapo"
    source_label = threshold_source(result)
    gap_label = {
        "Chưa có Sapo": "Thiếu hoặc quá ít từ",
        "Độ lệch cao": "Cần đối chiếu từ ngữ",
        "Nhất quán": "Chưa thấy dấu hiệu lệch",
    }.get(result["semantic_gap"]["level"], "Cần lưu ý")
    summary = ""
    if result["input_mode"] == "full" and result.get("quick_summary"):
        gap = result.get("semantic_gap", {})
        gap_badge = ""
        if gap.get("level"):
            is_gap = "cao" in gap["level"].lower() or "lệch" in gap["level"].lower()
            gap_badge = f'<span class="acb-gap-badge {"is-gap" if is_gap else "is-aligned"}">{escape(gap_label)}</span>'
        summary = (
            f'<section class="acb-panel-block">'
            f'<div class="acb-gap-header"><h3 class="acb-subblock-title">Trích đoạn sapo</h3>{gap_badge}</div>'
            f'<p class="acb-sapo-summary">{escape(result["quick_summary"])}</p></section>'
        )
    score_only_note = ""
    if threshold is None:
        score_only_note = (
            '<div class="acb-panel-block acb-score-only-note">'
            '<strong class="acb-subblock-title">Vì sao chưa có kết luận nhãn?</strong>'
            f'<p class="acb-muted">{escape(source_label)}. Bạn có thể bật tùy chỉnh ngưỡng (20–90%) ở cột trái nếu muốn tự đặt mức lọc.</p>'
            '</div>'
        )
    hc_rows = "".join(
        f'<tr><th scope="row">{escape(_hc_label(item))}</th><td class="acb-num">{number(item["value"])}</td></tr>'
        for item in result["handcrafted_features"]
    )
    delta_note = ""
    if threshold is not None:
        diff = (score - threshold) * 100
        prefix = "Đạt ngưỡng +" if diff >= 0 else "Dưới ngưỡng −"
        delta_note = f'<span>{prefix}{abs(diff):.2f} điểm %</span>'.replace(".", ",")
    score_caption = "Không vẽ vạch ngưỡng" if threshold is None else "Điểm chưa hiệu chỉnh"
    threshold_inline = (
        f'{mode} · Ngưỡng {number(threshold, 2)} ({escape(source_label)})'
        if threshold is not None
        else f'{mode} · Chưa có ngưỡng xác minh'
    )
    tech_meta_tag = f'{escape(result["model_version"])} · {escape(result["preprocessing_version"])} · {escape(result["threshold_source"])}'

    return f"""
<article class="acb-verdict-card acb-level-{level}">
  <header class="acb-verdict-header" role="status">
    <div class="acb-verdict-main">
      <div class="acb-verdict-badges">
        <span class="acb-sev-pill is-{sev_cls}"><span class="acb-dot" aria-hidden="true"></span>{sev_label}</span>
        <span class="acb-mode-pill">{mode}</span>
      </div>
      <h3 class="acb-verdict-heading">{verdict(result)}</h3>
      <div class="acb-verdict-sub">{escape(result["effective_model"])} · {number(result["infer_time_ms"], 1)} ms · {threshold_inline}</div>
    </div>
    <div class="acb-score-aside">
      <span class="acb-status-pill">{percentage}</span>
      <span class="acb-score-caption">{score_caption}</span>
    </div>
  </header>
  <p class="acb-original-title">“{escape(prep["raw_title"])}”</p>
  <div class="acb-result-body">
    <div class="acb-meter-section{" is-no-marker" if threshold is None else ""}">
      <div class="acb-meter-row">
        <span class="acb-meter-label">Điểm phân loại (0% – 100%)</span>
        <span class="acb-meter-delta">{delta_note}</span>
      </div>
      <div class="acb-meter-track" role="meter" aria-label="Điểm phân loại chưa hiệu chỉnh"
           aria-valuemin="0" aria-valuemax="100" aria-valuenow="{score * 100:.2f}">
        <div class="acb-meter-fill" style="transform:scaleX({score:.6f})"></div>
        {marker}
      </div>
    </div>
    {score_only_note}
    <section class="acb-result-section">{simple}</section>
    {summary}
    <details class="acb-details">
      <summary>
        <span class="acb-details-summary-left">
          <svg class="acb-icon acb-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg>
          <span>Chi tiết kỹ thuật và tiền xử lý</span>
        </span>
        <span class="acb-details-meta">{tech_meta_tag}</span>
      </summary>
      <div class="acb-details-body">
        <dl class="acb-metadata">
          <div><dt>Mô hình</dt><dd>{escape(result["effective_model"])}</dd></div>
          <div><dt>Phiên bản mô hình</dt><dd>{escape(result["model_version"])}</dd></div>
          <div><dt>Tiền xử lý</dt><dd>{escape(result["preprocessing_version"])}</dd></div>
          <div><dt>Điểm gốc</dt><dd>{number(score, 4)}</dd></div>
          <div><dt>Nguồn ngưỡng {number(threshold, 2)}</dt><dd>{escape(result["threshold_source"])}</dd></div>
          <div><dt>Thời gian suy diễn</dt><dd>{number(result["infer_time_ms"], 1)} ms</dd></div>
        </dl>
        {technical}
        <div class="acb-tech-section">
          <div class="acb-tech-section-head">
            <h4>Văn bản đã tách từ bằng PyVi</h4>
            <span class="acb-tech-stat">Đối chiếu từ vựng · {escape(gap_label)}</span>
          </div>
          <dl class="acb-metadata acb-metadata-tokens">
            <div><dt>Tiêu đề</dt><dd><code>{escape(prep["title_seg"])}</code></dd></div>
            <div><dt>Sapo</dt><dd><code>{escape(prep["lead_seg"] or "Trống")}</code></dd></div>
          </dl>
        </div>
        <div class="acb-tech-section">
          <h4>12 đặc trưng thiết kế thủ công</h4>
          <div class="acb-scroll" tabindex="0" role="region" aria-label="Đặc trưng thủ công">
            <table class="acb-ed-table acb-hc-table">
              <thead><tr><th>Feature (Đặc trưng)</th><th class="acb-num">Value</th></tr></thead>
              <tbody>{hc_rows}</tbody>
            </table>
          </div>
        </div>
      </div>
    </details>
  </div>
</article>
"""


_ABLATION_BASE_DESC = {
    "H": "TF-IDF nhánh chung / nhánh tiêu đề 10k/6k",
    "M": "TF-IDF nhánh chung / nhánh tiêu đề 5k/2k",
    "R": "TF-IDF nhánh chung / nhánh tiêu đề 3k/1k",
    "C": "TF-IDF tiêu đề và sapo 2k",
    "S3": "TF-IDF tiêu đề và sapo 3k",
    "S5": "TF-IDF tiêu đề và sapo 5k",
    "S10": "TF-IDF tiêu đề và sapo 10k",
    "S20": "TF-IDF tiêu đề và sapo 20k",
    "D5": "TF-IDF nhánh chung / nhánh tiêu đề 5k/3k",
    "D20": "TF-IDF nhánh chung / nhánh tiêu đề 20k/12k",
    "T": "TF-IDF chỉ tiêu đề, 10k",
}
_ABLATION_FACTOR_DESC = {
    "uni": "Chỉ unigram",
    "df1": "min_df=1",
    "df3": "min_df=3",
    "df5": "min_df=5",
    "none": "Bỏ đặc trưng thủ công",
    "nolead": "Bỏ độ dài sapo",
    "nopunct": "Bỏ dấu câu",
    "mix": "Kết hợp các thay đổi",
}
_HC_MODE_LABELS = {
    "all": "Đủ 12 đặc trưng",
    "nolead": "10 (bỏ độ dài sapo)",
    "nopunct": "8 (bỏ dấu câu)",
    "none": "Không dùng (0)",
}
_INPUT_MODE_LABELS = {
    "full": "Title + Sapo",
    "masked": "Title only (masked sapo)",
}
_POLICY_CAPS = {"Strict": 53, "Balanced": 70, "Sensitive": 87}


def _ablation_config_label(code: str) -> str:
    if "-" in code:
        base, suffix = code.split("-", 1)
        desc = _ABLATION_FACTOR_DESC.get(suffix)
        return f"{code} ({desc})" if desc else code
    desc = _ABLATION_BASE_DESC.get(code)
    return f"{code} ({desc})" if desc else code


def validation_tables():
    """Load aggregate run tables (legacy contract preserved for existing unit tests)."""
    definitions = [
        (
            "Thực nghiệm TF-IDF · Validation N = 505",
            "rq01-20261213-1649-01/analysis/results.csv",
            {"config": "Giới hạn từ vựng (nhánh chung / nhánh tiêu đề)", "dimensions": "Số chiều", "macro_f1": "Macro-F1",
             "recall_clickbait": "Recall", "fp": "FP"},
            {},
        ),
        (
            "Thực nghiệm đặc trưng (n-gram, min_df, HC và sapo) · Validation N = 505",
            "rq02-06-20261213-1707-01/ablation/results.csv",
            {"model": "Biến thể", "mode": "Sapo", "gram": "n-gram tối đa", "df": "min_df",
             "hc": "HC", "title_only": "Huấn luyện chỉ với tiêu đề", "dimensions": "Số chiều",
             "macro_f1": "Macro-F1", "recall_clickbait": "Recall", "fp": "FP"},
            {},
        ),
        (
            "Thực nghiệm ngưỡng LR H d04-v2 · Validation N = 505",
            "phase3a-20261213-02/confirmation/budgets.csv",
            {"budget": "Chính sách", "mode": "Sapo", "threshold": "Ngưỡng", "tn": "TN",
             "fp": "FP", "fn": "FN", "tp": "TP", "precision": "Precision", "recall": "Recall",
             "macro_f1": "Macro-F1", "fpr": "FPR"},
            {"preprocessing": "d04-v2", "model": "H"},
        ),
    ]
    for heading, path, columns, filters in definitions:
        try:
            frame = pd.read_csv(RUNS / path)
            for key, value in filters.items():
                frame = frame.loc[frame[key] == value]
            table = frame[list(columns)].rename(columns=columns).copy()
            if "Sapo" in table:
                table["Sapo"] = table["Sapo"].replace({"full": "Có", "masked": "Che"})
            yield heading, table.round(4), path
        except (OSError, ValueError, KeyError):
            yield heading, None, path


def validation_tables_display():
    """Standardized scientific presentation tables for Tab 2 Research accordions."""
    tfidf_path = "rq01-20261213-1649-01/analysis/results.csv"
    tfidf_note = (
        "<strong>Giải thích tham số (scikit-learn TfidfVectorizer):</strong> "
        "<code>Giới hạn từ vựng (tiêu đề và sapo)</code> và <code>Giới hạn từ vựng (tiêu đề riêng)</code> là giới hạn tối đa "
        "<code>max_features</code> cho hai vectorizer TF-IDF (<code>0</code> nghĩa là không dùng nhánh tiêu đề riêng). "
        "<code>Số chiều thực tế</code> đếm các cột của ma trận đặc trưng "
        "(<code>từ vựng chung + từ vựng tiêu đề + 12 đặc trưng thủ công</code>), khác với tổng hai giới hạn "
        "(ví dụ hàng Phase 2A với giới hạn <code>10.000 / 6.000</code> và <code>min_df=2</code> có <code>15.245</code> chiều. "
        "Mô hình production LR H d04-v2 đã khóa có <code>15.242</code> chiều)."
    )
    try:
        df1 = pd.read_csv(RUNS / tfidf_path)
        t1 = pd.DataFrame({
            "Giới hạn từ vựng (tiêu đề và sapo)": df1["shared_limit"].astype(int),
            "Giới hạn từ vựng (tiêu đề riêng)": df1["title_limit"].astype(int),
            "Số chiều thực tế": df1["dimensions"].astype(int),
            "Macro-F1": df1["macro_f1"].map(lambda v: f"{float(v):.4f}"),
            "Recall": df1["recall_clickbait"].map(lambda v: f"{float(v):.4f}"),
            "FP": df1["fp"].astype(int),
        })
    except (OSError, ValueError, KeyError):
        t1 = None
    yield "Thực nghiệm TF-IDF (max_features và số chiều thực tế) · Validation N = 505", t1, tfidf_path, tfidf_note, None

    ablation_path = "rq02-06-20261213-1707-01/ablation/results.csv"
    ablation_note = (
        "<strong>Thay đổi từng nhóm đặc trưng ở ngưỡng 0,50.</strong> "
        "<strong>Training input:</strong> <code>T</code> được huấn luyện chỉ bằng tiêu đề, bỏ đặc trưng độ dài sapo. "
        "Các cấu hình còn lại được huấn luyện với tiêu đề và sapo. "
        "<strong>Inference input:</strong> Trên cùng 505 bài Validation, <code>Title + Sapo</code> dùng đầu vào đầy đủ. "
        "<code>Title only (masked sapo)</code> mô phỏng thiếu sapo khi suy diễn bằng cách xóa văn bản sapo và đặt các đặc trưng độ dài sapo đang dùng về 0. "
        "<code>T</code> chỉ có kết quả suy diễn ở chế độ thiếu sapo. "
        "Mã gốc giữ để truy xuất: <code>H/M/R/C</code> (4 họ chính), <code>S3/S5/S10/S20</code> (một bộ TF-IDF trên tiêu đề kèm sapo, như C), "
        "<code>D5/D20</code> (TF-IDF trên tiêu đề kèm sapo và TF-IDF riêng trên tiêu đề, như H/M/R) và <code>T</code>."
    )
    try:
        df2 = pd.read_csv(RUNS / ablation_path)
        t2 = pd.DataFrame({
            "Feature configuration": df2["model"].astype(str).map(_ablation_config_label),
            "Inference input configuration": df2["mode"].astype(str).map(lambda m: _INPUT_MODE_LABELS.get(m, m)),
            "N-gram range": df2["gram"].astype(int).map(lambda g: "(1, 1) Unigram" if g == 1 else f"(1, {g}) Unigram + Bigram"),
            "min_df": df2["df"].astype(int),
            "Đặc trưng thủ công": df2["hc"].astype(str).map(lambda h: _HC_MODE_LABELS.get(h, h)),
            "Số chiều thực tế": df2["dimensions"].astype(int),
            "Macro-F1": df2["macro_f1"].map(lambda v: f"{float(v):.4f}"),
            "Recall": df2["recall_clickbait"].map(lambda v: f"{float(v):.4f}"),
            "FP": df2["fp"].astype(int),
        })
    except (OSError, ValueError, KeyError):
        t2 = None
    yield "Thực nghiệm đặc trưng (n-gram, min_df, đặc trưng thủ công và sapo) · Validation N = 505", t2, ablation_path, ablation_note, None

    thresh_path = "phase3a-20261213-02/confirmation/budgets.csv"
    thresh_note = (
        "<strong>Quy tắc chọn ngưỡng trên Validation:</strong> "
        "<code>Strict (FP ≤ 53)</code>, <code>Balanced (FP ≤ 70)</code> và <code>Sensitive (FP ≤ 87)</code> là "
        "ba giới hạn False Positive (FP) do đồ án đặt trên 348 bài non-clickbait (Validation N = 505). "
        "Với mỗi chế độ suy diễn, khảo sát ngưỡng từ 0.00 đến 1.00 theo bước 0.01 (cảnh báo khi điểm ≥ ngưỡng) "
        "và tối đa hóa Recall trong giới hạn FP. "
        "Nếu Recall bằng nhau, ưu tiên ít FP hơn. Nếu FP vẫn bằng nhau, ưu tiên ngưỡng cao hơn. "
        "Production LR H d04-v2 dùng cặp Balanced đã khóa 0.40 (có sapo) và 0.53 (thiếu sapo). "
        "Các mức Strict và Sensitive trong bảng là phương án khảo sát trên Validation."
    )
    try:
        df3 = pd.read_csv(RUNS / thresh_path)
        df3 = df3.loc[(df3["preprocessing"] == "d04-v2") & (df3["model"] == "H")].copy()
        t3 = pd.DataFrame({
            "Threshold policy": df3.apply(
                lambda r: f"{r['budget']} (FP ≤ {int(r['cap']) if pd.notna(r.get('cap')) else _POLICY_CAPS.get(r['budget'], '')})",
                axis=1,
            ),
            "Input configuration": df3["mode"].astype(str).map(lambda m: _INPUT_MODE_LABELS.get(m, m)),
            "Classification threshold": df3["threshold"].map(lambda v: f"{float(v):.2f}"),
            "TN": df3["tn"].astype(int),
            "FP": df3["fp"].astype(int),
            "FN": df3["fn"].astype(int),
            "TP": df3["tp"].astype(int),
            "Precision": df3["precision"].map(lambda v: f"{float(v):.4f}"),
            "Recall": df3["recall"].map(lambda v: f"{float(v):.4f}"),
            "Macro-F1": df3["macro_f1"].map(lambda v: f"{float(v):.4f}"),
            "FPR": df3["fpr"].map(lambda v: f"{float(v):.4f}"),
        })
        bal_rows = df3.loc[df3["budget"] == "Balanced"].to_dict("records")
    except (OSError, ValueError, KeyError):
        t3, bal_rows = None, None
    yield "Thực nghiệm ngưỡng LR H d04-v2 · Validation N = 505", t3, thresh_path, thresh_note, bal_rows


def build_final_test_summary_html():
    """Render locked final Test N = 506 results directly from FINAL_TEST_METRICS.json."""
    final_path = ROOT / "FINAL_TEST_METRICS.json"
    if not final_path.is_file():
        return '<div class="acb-state"><p>Chưa có tệp kết quả đánh giá cuối trên tập Test trong bản local.</p></div>'
    recorded = json.loads(final_path.read_text(encoding="utf-8"))
    full = recorded["metrics"]["full"]
    masked = recorded["metrics"]["masked"]
    rows_html = ""
    for label, row, is_hl in (("Title + Sapo", full, True), ("Title only (masked)", masked, False)):
        cls = ' class="is-highlight"' if is_hl else ""
        rows_html += (
            f'<tr{cls}><th scope="row"><strong>{label}</strong></th>'
            f'<td class="acb-num">{float(row["threshold"]):.2f}</td>'
            f'<td class="acb-num">{float(row["accuracy"]):.4f}</td>'
            f'<td class="acb-num">{float(row["f1_positive"]):.4f}</td>'
            f'<td class="acb-num">{float(row["macro_f1"]):.4f}</td>'
            f'<td class="acb-num">{float(row["roc_auc"]):.4f}</td>'
            f'<td class="acb-num">{float(row["fpr"]):.4f}</td></tr>'
        )
    return f"""
<section class="acb-research-card">
  <div class="acb-research-head">
    <div>
      <h3>Kết quả đánh giá trên tập Test đã khóa · Test N = {int(full["n"])}</h3>
      <p class="acb-muted">Mô hình production <strong>Logistic Regression H d04-v2</strong> (thang điểm 0–1, 4 chữ số thập phân, áp dụng cặp ngưỡng cố định đã chọn trên Validation).</p>
    </div>
    <span class="acb-mini-pill is-green"><span class="acb-dot" aria-hidden="true"></span>Đã khóa SHA-256</span>
  </div>
  <div class="acb-eval-grid">
    <div class="acb-eval-left">
      <div class="acb-kpi-strip">
        <div class="acb-kpi-box"><div class="acb-kpi-val">{float(full["macro_f1"]):.4f}</div><div class="acb-kpi-lbl">Macro-F1 · Title + Sapo</div></div>
        <div class="acb-kpi-box"><div class="acb-kpi-val">{float(full["roc_auc"]):.4f}</div><div class="acb-kpi-lbl">ROC-AUC · Title + Sapo</div></div>
        <div class="acb-kpi-box"><div class="acb-kpi-val">{float(full["recall"]):.4f}</div><div class="acb-kpi-lbl">Recall · Title + Sapo</div></div>
        <div class="acb-kpi-box"><div class="acb-kpi-val">{float(masked["macro_f1"]):.4f}</div><div class="acb-kpi-lbl">Macro-F1 · Masked sapo</div></div>
      </div>
      <div class="acb-scroll" tabindex="0" role="region" aria-label="Bảng kết quả Test đã khóa">
        <table class="acb-ed-table acb-test-table">
          <thead><tr><th title="Input configuration">Input</th><th class="acb-num" title="Classification threshold">t</th><th class="acb-num">Accuracy</th><th class="acb-num" title="F1-score (Clickbait class)">F1 (CB)</th><th class="acb-num">Macro-F1</th><th class="acb-num">ROC-AUC</th><th class="acb-num" title="False Positive Rate">FPR</th></tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
      </div>
      <details class="acb-source-details">
        <summary>Truy xuất bằng chứng &amp; lưu ý tập Test</summary>
        <p>Tệp khóa: <code>FINAL_TEST_METRICS.json</code> · Phiên bản mô hình: <code>{escape(recorded["model_version"])}</code>. Tập Test (N = {int(full["n"])}) dùng các cụm tiêu đề trùng hoặc gần trùng tách biệt với Train/Validation theo quy trình chia tập. Đây là tập kiểm thử cố định đã từng được dùng trong các lượt đối chiếu lịch sử.</p>
      </details>
    </div>
    <div class="acb-cm-pair">
      {confusion_html(full["confusion_matrix"], f"Title + Sapo · t = {float(full['threshold']):.2f}", f"Test N = {int(full['n'])}")}
      {confusion_html(masked["confusion_matrix"], f"Masked sapo · t = {float(masked['threshold']):.2f}", f"Test N = {int(masked['n'])}")}
    </div>
  </div>
</section>
"""


def build_seven_model_validation_html():
    """Render verified 7-model Balanced threshold table from Validation N = 505 experiment."""
    budget_path = RUNS / "multi-model-threshold-20261214" / "results" / "budget_selection.csv"
    if not budget_path.is_file():
        return '<div class="acb-state"><p>Chưa có tệp tổng hợp ngưỡng 7 mô hình trong bản local.</p></div>'
    frame = pd.read_csv(budget_path)
    bal = frame.loc[frame["budget"] == "Balanced"]
    order = ["lr-h-d04-v2", "phobert-base-v2", "ensemble-4", "linear-svm", "bilstm", "textcnn", "lr-h-legacy"]
    rows_html = ""
    for model_id in order:
        full_df = bal.loc[(bal["model"] == model_id) & (bal["mode"] == "full")]
        masked_df = bal.loc[(bal["model"] == model_id) & (bal["mode"] == "masked")]
        if full_df.empty or masked_df.empty:
            continue
        f = full_df.iloc[0]
        m = masked_df.iloc[0]
        is_main = model_id == "lr-h-d04-v2"
        cls = ' class="is-highlight"' if is_main else ""
        label_txt = MODEL_DISPLAY_NAMES.get(model_id, model_id) + (" (mặc định)" if is_main else "")
        name_html = f'<strong>{escape(label_txt)}</strong>' if is_main else escape(label_txt)
        xai = '<span class="acb-mini-pill is-green">Đóng góp logit</span>' if is_main else '<span class="acb-muted">Chưa hỗ trợ</span>'
        rows_html += (
            f'<tr{cls}>'
            f'<th scope="row">{name_html}</th>'
            f'<td class="acb-num">{float(f["threshold"]):.2f}</td>'
            f'<td class="acb-num">{float(m["threshold"]):.2f}</td>'
            f'<td class="acb-num">{float(f["recall"]):.4f} / {float(m["recall"]):.4f}</td>'
            f'<td class="acb-num">{float(f["macro_f1"]):.4f} / {float(m["macro_f1"]):.4f}</td>'
            f'<td class="acb-num">{float(f["roc_auc"]):.4f} / {float(m["roc_auc"]):.4f}</td>'
            f'<td class="acb-num">{int(f["tp"])}/{int(f["fp"])} · {int(m["tp"])}/{int(m["fp"])}</td>'
            f'<td>{xai}</td></tr>'
        )
    return f"""
<section class="acb-research-card">
  <div class="acb-research-head">
    <div>
      <h3>So sánh 7 mô hình theo chính sách Balanced (Validation N = 505 · FP ≤ 70)</h3>
      <p class="acb-muted">Đánh giá trên tập Validation (157 clickbait, 348 non-clickbait) ở hai cấu hình <strong>Title + Sapo</strong> / <strong>Title only (masked sapo)</strong>. Toàn bộ chỉ số dùng thang 0–1 (4 chữ số thập phân). Balanced là chính sách chọn ngưỡng theo giới hạn FP ≤ 70 do đồ án định nghĩa.</p>
    </div>
    <span class="acb-mini-pill is-neutral">7 mô hình đã đánh giá</span>
  </div>
  <div class="acb-scroll" tabindex="0" role="region" aria-label="Bảng ngưỡng Balanced của 7 mô hình trên Validation N = 505">
    <table class="acb-ed-table acb-7m-table">
      <thead>
        <tr>
          <th>Model</th>
          <th class="acb-num" title="Classification threshold · Title + Sapo">t (Full)</th>
          <th class="acb-num" title="Classification threshold · Title only (masked sapo)">t (Masked)</th>
          <th class="acb-num" title="Recall (Clickbait) · Title + Sapo / Masked sapo">Recall (Full / Masked)</th>
          <th class="acb-num" title="Macro-F1 · Title + Sapo / Masked sapo">Macro-F1</th>
          <th class="acb-num" title="ROC-AUC · Title + Sapo / Masked sapo">ROC-AUC</th>
          <th class="acb-num" title="TP/FP counts · Full · Masked">TP/FP</th>
          <th>XAI</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>
  <details class="acb-source-details">
    <summary>Truy xuất bằng chứng nguồn dữ liệu</summary>
    <p>Nguồn: <code>src/model_thresholds.json</code> và <code>experiments/runs/multi-model-threshold-20261214/results/budget_selection.csv</code> (Validation N = 505, tách biệt với bảng Test N = 506 ở trên).</p>
  </details>
</section>
"""


def confusion_html(matrix, label, meta=""):
    (tn, fp), (fn, tp) = matrix
    meta_html = f'<span class="acb-cm-meta">{escape(meta)}</span>' if meta else ""
    return f"""
    <div class="acb-matrix" role="region" aria-label="Confusion Matrix">
      <table>
        <caption><span class="acb-cm-cap-row"><span>{escape(label)}</span>{meta_html}</span></caption>
        <colgroup><col class="acb-cm-col-lbl"><col><col></colgroup>
        <thead><tr><th scope="col" aria-label="Actual vs Predicted"></th><th scope="col">Pred. Neg</th><th scope="col">Pred. Pos</th></tr></thead>
        <tbody>
          <tr><th scope="row">Actual Neg</th><td class="acb-cm-good"><span>TN</span><strong>{int(tn)}</strong></td><td class="acb-cm-bad"><span>FP</span><strong>{int(fp)}</strong></td></tr>
          <tr><th scope="row">Actual Pos</th><td class="acb-cm-bad"><span>FN</span><strong>{int(fn)}</strong></td><td class="acb-cm-good"><span>TP</span><strong>{int(tp)}</strong></td></tr>
        </tbody>
      </table>
    </div>
    """
