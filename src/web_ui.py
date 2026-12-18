"""Gradio reading and research screens (2-tab Editorial Refinement layout)."""
from html import escape

import gradio as gr
import pandas as pd

from src.inference import MODELS
from src.lr_bundle import LR_NAME, InvalidInput, ModelUnavailable
from src.web_presentation import (
    EMPTY_RESULT, ROOT, RUNS, SCOPE, build_final_test_summary_html,
    build_five_model_validation_html, build_verdict_card_html, confusion_html,
    error_card, model_status_html, number, threshold_source, validation_tables,
    validation_tables_display, verdict,
)

MODEL_CHOICES = [(("Logistic Regression (mặc định)" if name == LR_NAME else name), name) for name in MODELS]
HEALTH_JS = """
document.documentElement.lang = "vi";
const button = element.querySelector("#acb-health");
const status = button.querySelector("[role=status]");
async function check() {
  button.disabled = true;
  status.textContent = "Đang kiểm tra backend local…";
  try {
    const response = await fetch("/api/health", {signal: AbortSignal.timeout(4000)});
    const data = response.ok ? await response.json() : null;
    if (data?.status !== "ok") throw new Error("Backend unavailable");
    button.dataset.state = "online";
    status.textContent = "Backend local đã kết nối";
  } catch {
    button.dataset.state = "offline";
    status.textContent = "Backend local không khả dụng";
  } finally {
    button.disabled = false;
  }
}
button.addEventListener("click", check);
void check();

// Editorial Loading State enhancement on Gradio status-tracker (Demo 02 B)
const root = element.closest("#acb-workspace") || document;
function enhanceResultTracker() {
  const resultEl = root.querySelector("#article-result");
  if (!resultEl) return;
  const tracker = resultEl.querySelector('[data-testid="status-tracker"]');
  if (!tracker) return;
  const isActive = !tracker.classList.contains("hide") && (
    tracker.classList.contains("translucent") ||
    tracker.classList.contains("generating") ||
    tracker.querySelector(".progress-text, .eta-bar, svg")
  );
  let card = tracker.querySelector(".acb-loading-card");
  if (!isActive) {
    if (card) card.remove();
    return;
  }
  const meta = root.querySelector("#article-model-meta .acb-model-meta");
  const modelStatus = meta?.dataset?.modelStatus || "loaded";
  const modelName = meta?.dataset?.modelName || "Logistic Regression";
  const coldHint = meta?.dataset?.coldHint || "ước tính 2–10 giây";
  const isCold = modelStatus === "not_loaded";
  if (!card) {
    card = document.createElement("div");
    card.className = "acb-loading-card" + (isCold ? " is-cold" : "");
    card.setAttribute("role", "status");
    card.setAttribute("aria-live", "polite");
    card.innerHTML = isCold
      ? '<div class="acb-loading-head">' +
          '<span class="acb-mini-pill is-amber"><span class="acb-dot" aria-hidden="true"></span>Đang nạp mô hình lần đầu</span>' +
          '<span class="acb-loading-meta"></span>' +
        '</div>' +
        '<div class="acb-loading-title">Đang phân tích và nạp trọng số từ bộ nhớ cục bộ…</div>' +
        '<div class="acb-loading-track"><div class="acb-loading-bar is-amber"></div></div>' +
        '<div class="acb-loading-note">Chỉ nạp một lần trong phiên backend. Các lượt tiếp theo sẽ phản hồi nhanh.</div>'
      : '<div class="acb-loading-head">' +
          '<span class="acb-mini-pill is-slate"><span class="acb-dot" aria-hidden="true"></span>Đang phân tích bài báo</span>' +
          '<span class="acb-loading-meta"></span>' +
        '</div>' +
        '<div class="acb-loading-track"><div class="acb-loading-bar"></div></div>';
    const metaSpan = card.querySelector(".acb-loading-meta");
    if (metaSpan) metaSpan.textContent = isCold ? (modelName + " · " + coldHint) : modelName;
    tracker.prepend(card);
  }
}
const resultObserver = new MutationObserver(() => enhanceResultTracker());
function attachObserver() {
  const resultEl = root.querySelector("#article-result");
  if (resultEl) {
    resultObserver.observe(resultEl, { childList: true, subtree: true, attributes: true, attributeFilter: ["class"] });
    enhanceResultTracker();
  } else {
    setTimeout(attachObserver, 250);
  }
}
attachObserver();

// Dropdown & MultiSelect interaction polish: 2nd-click toggle close, Escape close, outside click, clear placeholder
const suppressUntil = new WeakMap();
function isDropdownOpen(wrap) {
  if (!wrap) return false;
  const inner = wrap.querySelector(".wrap-inner");
  if (inner?.classList.contains("show_options")) return true;
  const list = wrap.querySelector('ul.options, [role="listbox"]');
  return Boolean(list && list.getBoundingClientRect().height > 4 && getComputedStyle(list).display !== "none");
}
function closeDropdown(wrap, restoreFocus = false) {
  if (!wrap) return;
  const inner = wrap.querySelector(".wrap-inner");
  const inp = wrap.querySelector("input");
  if (inp && document.activeElement === inp) inp.blur();
  // Trigger Gradio Svelte click-outside listener cleanly without mutating selected values
  const outsideTarget = document.querySelector(".acb-masthead") || document.body;
  outsideTarget.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, cancelable: true }));
  outsideTarget.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
  if (restoreFocus && inner) {
    setTimeout(() => {
      if (!isDropdownOpen(wrap)) {
        inner.setAttribute("tabindex", "-1");
        inner.focus({ preventScroll: true });
      }
    }, 30);
  }
}
function enhanceDropdowns() {
  const cmpInput = root.querySelector("#compare-models input");
  if (cmpInput && !cmpInput.getAttribute("placeholder")) {
    cmpInput.setAttribute("placeholder", "+ Thêm hoặc tìm mô hình…");
    cmpInput.setAttribute("aria-label", "Thêm hoặc tìm kiếm mô hình để so sánh");
  }
}
document.addEventListener("pointerdown", event => {
  const inner = event.target?.closest?.("#acb-workspace .wrap-inner");
  if (!inner) return;
  if (event.target.closest(".token-remove")) return;
  const wrap = inner.closest(".wrap");
  if (!wrap) return;
  const inp = inner.querySelector("input");
  const isMulti = Boolean(inner.closest("#compare-models"));
  const clickedIcon = Boolean(event.target.closest(".icon-wrap"));
  const clickedInput = event.target === inp;
  const clickedToken = Boolean(event.target.closest(".token"));
  if (!isDropdownOpen(wrap)) {
    if (isMulti && !clickedInput && inp) {
      event.preventDefault();
      event.stopImmediatePropagation();
      inp.focus();
      inp.click();
    }
    return;
  }
  // Single dropdown: clicking anywhere on trigger when open closes it.
  // MultiSelect: clicking chevron, empty box, token body, or empty search input toggles closed without losing selection.
  const shouldToggleClose = !isMulti
    ? true
    : (clickedIcon || !clickedInput || (!clickedToken && inp && !inp.value.trim()));
  if (shouldToggleClose) {
    event.preventDefault();
    event.stopImmediatePropagation();
    suppressUntil.set(inner, Date.now() + 120);
    closeDropdown(wrap, false);
  }
}, true);
document.addEventListener("click", event => {
  const inner = event.target?.closest?.("#acb-workspace .wrap-inner");
  if (!inner) return;
  const untilTs = suppressUntil.get(inner) || 0;
  if (Date.now() < untilTs) {
    event.preventDefault();
    event.stopImmediatePropagation();
  }
}, true);
document.addEventListener("keydown", event => {
  if (event.key === "Escape") {
    const openWraps = [...root.querySelectorAll("#acb-workspace .wrap")].filter(isDropdownOpen);
    if (openWraps.length) {
      event.preventDefault();
      event.stopImmediatePropagation();
      for (const w of openWraps) closeDropdown(w, true);
    }
    return;
  }
  if (event.key === "Enter" || event.key === " " || event.key === "ArrowDown") {
    const active = document.activeElement;
    const inner = active?.closest?.("#acb-workspace .wrap-inner");
    if (!inner) return;
    const wrap = inner.closest(".wrap");
    if (!wrap || isDropdownOpen(wrap)) return;
    const inp = inner.querySelector("input");
    if (active === inner && inp) {
      event.preventDefault();
      inp.click();
      inp.focus();
    }
  }
}, true);
const ddObserver = new MutationObserver(() => enhanceDropdowns());
ddObserver.observe(root, { childList: true, subtree: true });
enhanceDropdowns();
"""

HEAD_HTML = """
<meta name="color-scheme" content="light dark">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Newsreader:opsz,wght@6..72,500&display=swap" rel="stylesheet">
"""


def _svg_icon(name: str, size: int = 16) -> str:
    icons = {
        "shield": (
            '<path d="M12 2.5 4.5 5.5v5.7c0 4.9 3.2 9.3 7.5 10.6 4.3-1.3 7.5-5.7 7.5-10.6V5.5L12 2.5Z"/>'
            '<path d="M8.5 12.2h7"/>'
        ),
        "external-link": (
            '<path d="M15 3h6v6"/>'
            '<path d="M10 14 21 3"/>'
            '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>'
        ),
    }
    body = icons.get(name, icons["shield"])
    return (
        f'<svg class="acb-icon" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="1.5" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


MASTHEAD_HTML = f"""
<header class="acb-masthead">
    <div class="acb-masthead-copy">
        <div class="acb-masthead-kicker">
            {_svg_icon("shield", 16)}
            <span>VN Anti-Clickbait · Nghiên cứu NLP tiếng Việt</span>
        </div>
        <h1 class="acb-masthead-title">Phân tích và giải thích tin giật tít tiếng Việt</h1>
        <p class="acb-masthead-desc">
            Phân tích tiêu đề và sapo bằng 5 mô hình. Chỉ Logistic Regression giải thích đóng góp của từng đặc trưng (XAI).
        </p>
    </div>
    <div class="acb-masthead-actions">
        <button class="acb-health-btn" id="acb-health" type="button" title="Kiểm tra lại kết nối">
            <span class="acb-dot" aria-hidden="true"></span><span role="status">Đang kiểm tra backend local…</span>
        </button>
        <a class="acb-masthead-action" href="/demo-news" target="_blank" rel="noopener noreferrer">
            {_svg_icon("external-link", 16)}
            <span>Mở trang báo thử nghiệm</span>
        </a>
    </div>
</header>
"""

THEME = gr.themes.Base(
    font=["Be Vietnam Pro", "IBM Plex Sans", "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=["JetBrains Mono", "IBM Plex Mono", "ui-monospace", "Consolas", "monospace"],
    radius_size=gr.themes.sizes.radius_md,
    spacing_size=gr.themes.sizes.spacing_md,
).set(
    body_background_fill="#f7f4ee",
    body_background_fill_dark="#161513",
    background_fill_primary="#fdfbf7",
    background_fill_primary_dark="#1d1b18",
    background_fill_secondary="#efe9df",
    background_fill_secondary_dark="#272420",
    block_background_fill="#fdfbf7",
    block_background_fill_dark="#1d1b18",
    block_border_color="rgba(31, 27, 22, 0.11)",
    block_border_color_dark="rgba(239, 233, 222, 0.10)",
    border_color_primary="rgba(31, 27, 22, 0.12)",
    border_color_primary_dark="rgba(239, 233, 222, 0.12)",
    border_color_accent="#2b5075",
    border_color_accent_dark="#7ca6d8",
    body_text_color="#1f1b16",
    body_text_color_dark="#efe9de",
    body_text_color_subdued="#574f45",
    body_text_color_subdued_dark="#b6afa2",
    block_label_text_color="#574f45",
    block_label_text_color_dark="#b6afa2",
    block_title_text_color="#1f1b16",
    block_title_text_color_dark="#efe9de",
    block_label_text_weight="500",
    block_title_text_weight="500",
    block_label_text_size="12.5px",
    prose_header_text_weight="500",
    color_accent="#b83227",
    color_accent_soft="rgba(184, 50, 39, 0.10)",
    color_accent_soft_dark="rgba(224, 90, 79, 0.15)",
    slider_color="#b83227",
    slider_color_dark="#e05a4f",
    input_background_fill="#fdfbf7",
    input_background_fill_dark="#272420",
    input_border_color="rgba(31, 27, 22, 0.22)",
    input_border_color_dark="rgba(239, 233, 222, 0.22)",
    input_border_color_focus="#2b5075",
    input_border_color_focus_dark="#7ca6d8",
    input_border_width="1px",
    input_border_width_dark="1px",
    checkbox_border_width="1px",
    checkbox_border_width_dark="1px",
    button_border_width="1px",
    button_border_width_dark="1px",
    button_large_text_size="14px",
    button_medium_text_size="13px",
    button_small_text_size="12px",
    button_primary_background_fill="#1f1b16",
    button_primary_background_fill_hover="#332d25",
    button_primary_border_color="#1f1b16",
    button_primary_border_color_hover="#332d25",
    button_primary_text_color="#fdfbf7",
    button_primary_background_fill_dark="#efe9de",
    button_primary_background_fill_hover_dark="#d9d1c4",
    button_primary_border_color_dark="#efe9de",
    button_primary_border_color_hover_dark="#d9d1c4",
    button_primary_text_color_dark="#161513",
    button_secondary_background_fill="#efe9df",
    button_secondary_background_fill_hover="#e5ddd0",
    button_secondary_border_color="rgba(31, 27, 22, 0.14)",
    button_secondary_border_color_hover="rgba(31, 27, 22, 0.24)",
    button_secondary_text_color="#1f1b16",
    button_secondary_background_fill_dark="#272420",
    button_secondary_background_fill_hover_dark="#332f29",
    button_secondary_border_color_dark="rgba(239, 233, 222, 0.14)",
    button_secondary_border_color_hover_dark="rgba(239, 233, 222, 0.24)",
    button_secondary_text_color_dark="#efe9de",
    button_large_text_weight="500",
    button_medium_text_weight="500",
    block_radius="12px",
    input_radius="8px",
    button_large_radius="8px",
    button_medium_radius="8px",
    button_small_radius="6px",
    block_shadow="0 1px 2px rgba(31, 27, 22, 0.04)",
    block_shadow_dark="none",
    button_primary_shadow="none",
    button_secondary_shadow="none",
    table_odd_background_fill="#fdfbf7",
    table_even_background_fill="#f7f4ee",
    table_odd_background_fill_dark="#1d1b18",
    table_even_background_fill_dark="#161513",
    table_row_focus="#efe9df",
    table_row_focus_dark="#272420",
    table_border_color="rgba(31, 27, 22, 0.11)",
    table_border_color_dark="rgba(239, 233, 222, 0.10)",
)
CSS = (ROOT / "src" / "web.css").read_text(encoding="utf-8")
HEAD_HTML += "<script>" + (ROOT / "src" / "web_threshold_state.js").read_text(encoding="utf-8") + "</script>"

TEXT_PROFILE_JS = """
(title, lead, shownFull, model, shownMasked, _custom) => {
  const [custom, full, masked] = clickbaitWebThresholds.inputs(model, shownFull, shownMasked);
  return [title, lead, full, model, masked, custom];
}
"""
URL_PROFILE_JS = """
(url, shownFull, model, shownMasked, _custom) => {
  const [custom, full, masked] = clickbaitWebThresholds.inputs(model, shownFull, shownMasked);
  return [url, full, model, masked, custom];
}
"""
COMPARE_PROFILE_JS = """
(models, title, lead, shownFull, model, shownMasked, _custom, _drafts) => {
  const [custom, full, masked] = clickbaitWebThresholds.inputs(model, shownFull, shownMasked);
  return [models, title, lead, full, model, masked, custom, clickbaitWebThresholds.drafts()];
}
"""


def parse_threshold(text):
    if text is None:
        return None
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        value = float(text)
        if 20 <= value <= 90:
            value = round(value / 100.0, 4)
        if not 0.2 <= value <= 0.9:
            raise InvalidInput("Nhập ngưỡng từ 0,20 đến 0,90 hoặc để trống để dùng ngưỡng mô hình.")
        return value
    if not str(text).strip():
        return None
    try:
        threshold = float(str(text).strip().replace(",", "."))
    except ValueError as exc:
        raise InvalidInput("Nhập ngưỡng từ 0,20 đến 0,90 hoặc để trống để dùng ngưỡng mô hình.") from exc
    if not 0.2 <= threshold <= 0.9:
        raise InvalidInput("Nhập ngưỡng từ 0,20 đến 0,90 hoặc để trống để dùng ngưỡng mô hình.")
    return threshold


def parse_thresholds(full, masked):
    return {"full": parse_threshold(full), "masked": parse_threshold(masked)}


def _slider_pair_to_overrides(custom_mode, full_pct, masked_pct):
    is_custom = custom_mode is True or custom_mode == "Tùy chỉnh"
    if not is_custom:
        return {"full": None, "masked": None}
    return {
        "full": parse_threshold(full_pct),
        "masked": parse_threshold(masked_pct),
    }


def _model_default_pcts(item):
    policy = (item or {}).get("threshold_policy") or {}
    full_val = policy.get("full")
    masked_val = policy.get("masked")
    full_pct = int(round((full_val if full_val is not None else 0.40) * 100))
    masked_pct = int(round((masked_val if masked_val is not None else 0.53) * 100))
    return max(20, min(90, full_pct)), max(20, min(90, masked_pct))


def _threshold_catalog(engine):
    catalog = {}
    for item in engine.model_catalog():
        full, masked = _model_default_pcts(item)
        html = {"initial": model_status_html(item, False, full, masked)}
        if item["status"] == "not_loaded":
            html["loaded"] = model_status_html({**item, "status": "loaded"}, False, full, masked)
        catalog[item["name"]] = dict(id=item["id"], status=item["status"], full=full, masked=masked, html=html)
    return catalog


def _analysis(engine, title, lead, threshold, model=LR_NAME, *, thresholds=None):
    policy = {"sensitivity": threshold} if thresholds is None else {"thresholds": thresholds}
    return engine.predict_single(title=title, lead_paragraph=lead, model_choice=model, **policy)


def _prediction_error(exc):
    if isinstance(exc, ModelUnavailable):
        return error_card("Mô hình không khả dụng", str(exc))
    return error_card("Dữ liệu chưa hợp lệ", str(exc))


def _historical_name(row):
    return row["model"]


def _historical_table(rows):
    return pd.DataFrame([{
        "Model group": row["group"],
        "Historical model": _historical_name(row),
        "Input configuration": "Title + Sapo" if row["input_type"] == "Title + Lead" else "Title only",
        "Accuracy": f"{float(row['accuracy']):.4f}",
        "Precision": f"{float(row['precision_clickbait']):.4f}",
        "Recall": f"{float(row['recall_clickbait']):.4f}",
        "F1-score (Clickbait)": f"{float(row['f1_clickbait']):.4f}",
        "Macro-F1": f"{float(row['macro_f1']):.4f}",
        "ROC-AUC": f"{float(row['roc_auc']):.4f}",
        "Inference latency (ms/sample)": f"{float(row['infer_ms_per_sample']):.2f}",
    } for row in rows])


def _dataframe(value):
    return gr.Dataframe(
        value=value,
        interactive=False,
        show_label=False,
        wrap=False,
        show_search="filter",
        max_height=360,
        elem_classes=["acb-df"],
    )


def _progress_label(engine, model_name, prefix="Đang phân tích bài báo"):
    if model_name != LR_NAME and model_name not in getattr(engine, "assets", {}):
        return f"Đang nạp mô hình {model_name} từ bộ nhớ cục bộ và phân tích…"
    return f"{prefix}…"


def _recorded_research(engine, compare_block_fn):
    metadata = engine.metadata
    params = metadata["parameters"]

    gr.HTML(build_final_test_summary_html())

    gr.HTML(build_five_model_validation_html())

    compare_block_fn()

    with gr.Column(elem_classes=["acb-research-card"]):
        gr.Markdown("### Biểu đồ dữ liệu và kết quả nghiên cứu\nCác biểu đồ trích xuất từ dữ liệu và thực nghiệm đã khóa. Bấm vào từng ảnh để phóng to.")
        figure_files = [
            (RUNS / "multi-model-threshold-20261214" / "results" / "recall_fpr.png", "Đối chiếu Recall và FPR của 5 mô hình (Validation N = 505)"),
            (ROOT / "outputs" / "figures" / "01_label_distribution.png", "Phân phối nhãn Clickbait và Non-Clickbait"),
            (ROOT / "outputs" / "figures" / "02_source_category_distribution.png", "Phân bố theo nguồn báo và chuyên mục"),
            (ROOT / "outputs" / "figures" / "03_text_length_distribution.png", "Độ dài tiêu đề và đoạn mở đầu (Sapo)"),
            (ROOT / "outputs" / "figures" / "04_punctuation_features.png", "Đặc trưng dấu câu và chữ số"),
            (ROOT / "outputs" / "figures" / "05_wordcloud_comparison.png", "Từ vựng đặc trưng hai nhãn"),
            (ROOT / "outputs" / "figures" / "09_feature_importance_top20.png", "Top 20 đặc trưng n-gram của Logistic Regression"),
        ]
        figures = [(str(path), label) for path, label in figure_files if path.is_file()]
        if figures:
            gr.Gallery(
                value=figures,
                label="Biểu đồ nghiên cứu đã lưu",
                show_label=False,
                columns=3,
                object_fit="contain",
                height="auto",
                allow_preview=True,
                elem_classes=["acb-eda-gallery"],
            )
        else:
            gr.Markdown("Chưa có ảnh biểu đồ trong bản local.")

    gr.Markdown(
        "### Thực nghiệm chi tiết trên tập Validation (N = 505)\n"
        "Các bảng dưới đây dùng kết quả đã lưu trên tập **Validation (N = 505)**, tách biệt với bảng Test ở trên. "
        "Các dòng đánh giá thiếu sapo dùng cùng 505 bài Validation với sapo được che ở bước suy diễn."
    )
    for heading, frame, path, note_html, bal_rows in validation_tables_display():
        with gr.Accordion(heading, open=False):
            if frame is None or frame.empty:
                gr.Markdown("Tệp kết quả tương ứng chưa có trong bản local.")
                continue
            gr.HTML(f'<p class="acb-exp-note">{note_html}</p>')
            _dataframe(frame)
            if bal_rows:
                matrices = []
                for row in bal_rows:
                    mat = ((row["tn"], row["fp"]), (row["fn"], row["tp"]))
                    mode_lbl = "Title + Sapo" if row["mode"] == "full" else "Title only (masked sapo)"
                    matrices.append(confusion_html(mat, f"Balanced · {mode_lbl}", "Validation N = 505"))
                if matrices:
                    gr.HTML(f'<div class="acb-cm-pair">{"".join(matrices)}</div>')
            gr.HTML(
                f'<details class="acb-source-details"><summary>Truy xuất bằng chứng nguồn dữ liệu</summary>'
                f'<p>Tệp thực nghiệm: <code>experiments/runs/{escape(path)}</code></p></details>'
            )

    with gr.Accordion("Đối chiếu kết quả lịch sử trên tập Test (N = 506 · tham khảo lịch sử)", open=False):
        gr.Markdown(
            "Tám kết quả của bốn mô hình đối chiếu, mỗi mô hình có hai dạng đầu vào. Các kết quả được lưu từ pipeline lịch sử với cấu hình và tiền xử lý thời điểm đó, chỉ dùng để đối chiếu tham khảo. "
            "**Lưu ý:** Tập Test (N = 506) đã từng được quan sát trong các lượt đánh giá lịch sử nên **không phải tập test hoàn toàn độc lập**; "
            "kết quả production đã khóa của **Logistic Regression** được trình bày tách biệt ở đầu trang."
        )
        if engine.benchmarks:
            _dataframe(_historical_table(engine.benchmarks))
            choices = [(f"{_historical_name(row)} · {'Title + Sapo' if row['input_type'] == 'Title + Lead' else 'Title only'}", str(index))
                       for index, row in enumerate(engine.benchmarks) if row.get("confusion_matrix")]
            if choices:
                def historical_matrix(index):
                    label = next((label for label, value in choices if value == index), None)
                    if label is None:
                        return EMPTY_RESULT
                    return confusion_html(engine.benchmarks[int(index)]["confusion_matrix"], label, "Historical Test N = 506")
                option = gr.Dropdown(
                    label="Chọn Confusion Matrix lịch sử",
                    choices=choices,
                    value=choices[0][1],
                    filterable=False,
                    elem_id="historical-matrix-select",
                )
                matrix = gr.HTML(historical_matrix(choices[0][1]))
                option.change(historical_matrix, option, matrix, queue=False)
        else:
            gr.Markdown("Chưa có dữ liệu benchmark lịch sử trong bản local.")

    with gr.Accordion("Thông số kỹ thuật, phân chia dữ liệu và giới hạn phương pháp", open=False):
        gr.Markdown(
            "**Phân chia theo cụm tiêu đề trùng hoặc gần trùng:** Train `2.364` · Validation `505` · Test `506` "
            "(đánh giá ổn định bằng 5-fold StratifiedGroupKFold Cross-validation trên Train).\n\n"
            f"**Mô hình production:** `{metadata['model_version']}` · Tiền xử lý `{metadata['preprocessing']}` · "
            f"TF-IDF `max_features`: `{params['shared']:,}` (Title + Sapo) / `{params['title']:,}` (Title) · "
            f"**Số chiều thực tế:** `{metadata['dimensions']:,}` · "
            f"`ngram_range=({params['ngram_range'][0]}, {params['ngram_range'][1]})` · `min_df={params['min_df']}` · "
            f"`{len(metadata['hc_order'])}` đặc trưng thiết kế thủ công.\n\n"
            "**Giới hạn:** Cụm dựa trên độ giống tiêu đề. Chưa xác minh tính tách biệt theo sự kiện, thời gian hoặc nguồn báo. "
            "**Điểm giật tít** được so sánh với ngưỡng cảnh báo."
        )


def build_web_ui(engine, extract_url, examples):
    def analyze(title, lead, threshold, progress=gr.Progress()):
        return analyze_text(title, lead, threshold, LR_NAME, None, progress, legacy=True)

    def analyze_selected(title, lead, threshold, model, masked_threshold, threshold_mode="Tùy chỉnh", progress=gr.Progress()):
        return analyze_text(title, lead, threshold, model, masked_threshold, progress, threshold_mode=threshold_mode)

    def analyze_text(title, lead, threshold, model, masked_threshold, progress, *, legacy=False, threshold_mode="Tùy chỉnh"):
        progress(None, desc=_progress_label(engine, model))
        try:
            if legacy:
                result = _analysis(engine, title, lead, parse_threshold(threshold), model)
            else:
                overrides = _slider_pair_to_overrides(threshold_mode, threshold, masked_threshold)
                result = _analysis(engine, title, lead, None, model, thresholds=overrides)
        except (InvalidInput, ModelUnavailable) as exc:
            return _prediction_error(exc)
        return build_verdict_card_html(result)

    def analyze_url(url, threshold, progress=gr.Progress()):
        return analyze_url_text(url, threshold, LR_NAME, None, progress, legacy=True)

    def analyze_url_selected(url, threshold, model, masked_threshold, threshold_mode="Tùy chỉnh", progress=gr.Progress()):
        return analyze_url_text(url, threshold, model, masked_threshold, progress, threshold_mode=threshold_mode)

    def analyze_url_text(url, threshold, model, masked_threshold, progress, *, legacy=False, threshold_mode="Tùy chỉnh"):
        progress(None, desc=_progress_label(engine, model, "Đang đọc bài từ URL và phân tích"))
        try:
            overrides = None if legacy else _slider_pair_to_overrides(threshold_mode, threshold, masked_threshold)
            override = parse_threshold(threshold) if overrides is None else None
            if not url or not url.strip():
                raise InvalidInput("Dán đường dẫn đầy đủ của bài báo, ví dụ https://vnexpress.net/…")
        except InvalidInput as exc:
            return gr.skip(), gr.skip(), _prediction_error(exc)
        try:
            article = extract_url(url.strip())
        except Exception as exc:
            return gr.skip(), gr.skip(), error_card(
                "Không trích xuất được bài báo", f"{exc} Bạn có thể dán tiêu đề và sapo thủ công."
            )
        title, lead = article["title"], article["lead_paragraph"]
        try:
            result = _analysis(engine, title, lead, override, model, thresholds=overrides)
        except (InvalidInput, ModelUnavailable) as exc:
            return title, lead, _prediction_error(exc)
        return title, lead, build_verdict_card_html(result)

    def compare(models, title, lead, threshold, progress=gr.Progress()):
        return compare_models(models, title, lead, threshold, LR_NAME, None, "Tùy chỉnh", {}, progress, legacy=True)

    def compare_selected(models, title, lead, threshold, active_model, masked_threshold, threshold_mode, drafts, progress=gr.Progress()):
        frame, panels = compare_models(models, title, lead, threshold, active_model, masked_threshold, threshold_mode, drafts, progress)
        return gr.update(value=frame, visible=not frame.empty), panels

    def compare_browser(models, title, lead, threshold, active_model, masked_threshold, threshold_mode, drafts, progress=gr.Progress()):
        frame, panels = compare_models(models, title, lead, threshold, active_model, masked_threshold, threshold_mode, drafts, progress)
        # Keep the existing column name in both public Gradio callbacks.
        frame = frame.rename(columns={"Điểm chưa hiệu chỉnh": "Điểm giật tít"})
        return gr.update(value=frame, visible=not frame.empty), panels

    def compare_models(models, title, lead, threshold, active_model, masked_threshold, threshold_mode, drafts, progress, *, legacy=False):
        if not models:
            return pd.DataFrame(), error_card("Chưa chọn mô hình", "Chọn ít nhất một mô hình để chạy trên bài đang nhập.")
        rows, panels = [], []
        for model in dict.fromkeys(models):
            progress(None, desc=_progress_label(engine, model, f"Đang chạy {model}"))
            try:
                if legacy:
                    result = _analysis(engine, title, lead, parse_threshold(threshold), model)
                else:
                    if model == active_model:
                        overrides = _slider_pair_to_overrides(threshold_mode, threshold, masked_threshold)
                    elif model in drafts:
                        m_mode, m_full, m_masked = drafts[model]
                        overrides = _slider_pair_to_overrides(m_mode, m_full, m_masked)
                    else:
                        overrides = {"full": None, "masked": None}
                    result = _analysis(engine, title, lead, None, model, thresholds=overrides)
            except InvalidInput as exc:
                return pd.DataFrame(), _prediction_error(exc)
            except ModelUnavailable as exc:
                rows.append({"Mô hình": model, "Trạng thái": "Không khả dụng"})
                panels.append(_prediction_error(exc))
                continue
            rows.append({
                "Mô hình": result["effective_model"], "Trạng thái": verdict(result),
                "Điểm chưa hiệu chỉnh": number(result["score"] * 100, 2) + "%",
                "Ngưỡng": number(result["effective_threshold"], 2), "Nguồn ngưỡng": threshold_source(result),
                "Mô hình / tiền xử lý": f"{result['model_version']} / {result['preprocessing_version']}",
            })
            panels.append(build_verdict_card_html(result))
        return pd.DataFrame(rows).fillna("—"), "".join(panels)

    # Preserve simulator backend callbacks for existing Gradio API clients & regression tests.
    def extension_demo(blur, threshold, progress=gr.Progress()):
        return render_demo(blur, threshold, None, progress, legacy=True)

    def extension_demo_selected(blur, threshold, masked_threshold, progress=gr.Progress()):
        return render_demo(blur, threshold, masked_threshold, progress)

    def render_demo(blur, threshold, masked_threshold, progress, *, legacy=False):
        progress(None, desc="Đang phân tích mẫu…")
        items = [{"id": str(i), "title": title, "lead_paragraph": lead}
                 for i, (title, lead, *_) in enumerate(examples[:4])]
        try:
            policy = ({"sensitivity": parse_threshold(threshold)} if legacy
                      else {"thresholds": parse_thresholds(threshold, masked_threshold)})
            results = engine.predict_batch(items, **policy)
        except (InvalidInput, ModelUnavailable) as exc:
            return _prediction_error(exc)
        panels = []
        for item, result in zip(items, results, strict=True):
            level = result["badge_level"]
            title_esc = escape(item["title"])
            headline = f"<h3>{title_esc}</h3>"
            if result["is_clickbait"] and blur:
                headline = (f'<details class="acb-details acb-sim-blur"><summary>'
                            f'<span class="acb-sim-blurred">{title_esc}</span>Xem lại tiêu đề</summary></details>')
            panels.append(
                f'<article class="acb-sim-card">'
                f'<header class="acb-sim-card-head"><span class="acb-sim-badge acb-sim-badge-{level}">'
                f'<span class="acb-dot" aria-hidden="true"></span>{verdict(result)} · '
                f'{number(result["score"] * 100, 2)}%</span></header>{headline}'
                f'<details class="acb-details"><summary>Sapo và dấu hiệu</summary>'
                f'<p>{escape(item["lead_paragraph"])}</p>{build_verdict_card_html(result)}</details></article>'
            )
        warnings = sum(result["is_clickbait"] for result in results)
        return (f'<div class="acb-sim-shell"><section class="acb-sim-feed"><h3 class="acb-sim-panel-title">'
                f'Trang chủ báo điện tử</h3><div class="acb-sim-list">{"".join(panels)}</div></section>'
                f'<aside class="acb-sim-popup"><h3 class="acb-sim-popup-name">VN Anti-Clickbait Shield</h3>'
                f'<p role="status">{warnings} cảnh báo trên {len(results)} mẫu đã phân loại</p>'
                '<a class="acb-sim-link" href="/demo-news">Mở trang báo thử nghiệm</a></aside></div>')

    catalog = _threshold_catalog(engine)
    lr_profile = catalog[LR_NAME]
    def_full_lr, def_masked_lr = lr_profile["full"], lr_profile["masked"]

    with gr.Blocks(title="VN Anti-Clickbait · Phát hiện tiêu đề giật tít", analytics_enabled=False) as ui:
        threshold_catalog = gr.JSON(catalog, visible=False)
        browser_drafts = gr.JSON(visible=False)
        api_drafts = gr.State({})
        sample_cursor = gr.State(0)

        with gr.Column(elem_id="acb-workspace"):
            gr.HTML(MASTHEAD_HTML, js_on_load=HEALTH_JS)
            with gr.Tabs(elem_id="acb-tabs"):
                with gr.Tab("Phân tích bài báo & XAI", id="read"):
                    with gr.Row(elem_classes=["acb-grid"]):
                        with gr.Column(scale=5, elem_classes=["acb-form"]):
                            gr.Markdown("## Đầu vào bài báo")
                            with gr.Row(elem_classes=["acb-url-row"]):
                                url = gr.Textbox(
                                    label="URL bài báo điện tử (tùy chọn)",
                                    placeholder="https://vnexpress.net/… hoặc kenh14.vn, tuoitre.vn",
                                    lines=1,
                                    max_lines=2,
                                    elem_id="article-url",
                                    scale=4,
                                )
                                url_button = gr.Button("Trích xuất URL", variant="secondary", scale=1, elem_id="analyze-url")

                            title = gr.Textbox(
                                label="Tiêu đề bài báo",
                                placeholder="Nhập tiêu đề bài báo tiếng Việt",
                                lines=1,
                                max_lines=3,
                                elem_id="article-title",
                            )
                            lead = gr.Textbox(
                                label="Đoạn mở đầu / Sapo (tùy chọn)",
                                placeholder="Nhập đoạn sapo tóm tắt ở đầu bài báo",
                                lines=2,
                                max_lines=4,
                                elem_id="article-lead",
                            )

                            with gr.Column(elem_classes=["acb-config-card"]):
                                model = gr.Dropdown(
                                    label="Mô hình suy diễn (5 mô hình)",
                                    choices=MODEL_CHOICES,
                                    value=LR_NAME,
                                    filterable=False,
                                    elem_id="article-model",
                                )
                                model_meta = gr.HTML(
                                    lr_profile["html"]["initial"],
                                    elem_id="article-model-meta",
                                )
                                with gr.Row(elem_classes=["acb-mode-row"]):
                                    threshold_mode = gr.Checkbox(
                                        value=False,
                                        label="Tùy chỉnh hai ngưỡng",
                                        elem_id="article-threshold-mode",
                                        scale=3,
                                    )
                                    reset_thresholds = gr.Button(
                                        "Khôi phục mặc định",
                                        variant="secondary",
                                        size="sm",
                                        elem_id="article-reset-thresholds",
                                        scale=1,
                                    )
                                with gr.Row(elem_classes=["acb-sliders-row"]):
                                    threshold = gr.Slider(
                                        minimum=20,
                                        maximum=90,
                                        step=1,
                                        value=def_full_lr,
                                        label="Có sapo (%)",
                                        interactive=False,
                                        elem_id="article-threshold",
                                    )
                                    masked_threshold = gr.Slider(
                                        minimum=20,
                                        maximum=90,
                                        step=1,
                                        value=def_masked_lr,
                                        label="Thiếu sapo (%)",
                                        interactive=False,
                                        elem_id="article-threshold-masked",
                                    )

                            with gr.Row(elem_classes=["acb-cta-row"]):
                                analyze_button = gr.Button("Phân tích bài báo", variant="primary", size="lg", elem_id="analyze-text", scale=3)
                                load_sample_btn = gr.Button("Nạp bài mẫu", variant="secondary", size="lg", elem_id="load-sample-article", scale=1)

                            gr.Examples(
                                label="Mẫu bài báo thử nhanh (chọn để điền, chưa tự chạy)",
                                examples=[[row[0], row[1]] for row in examples],
                                inputs=[title, lead],
                                elem_id="article-examples",
                            )

                        with gr.Column(scale=6, elem_classes=["acb-results"]):
                            gr.Markdown("## Kết quả phân loại và giải thích")
                            result_box = gr.HTML(EMPTY_RESULT, elem_id="article-result")

                with gr.Tab("Kết quả nghiên cứu", id="research"):
                    with gr.Column(elem_classes=["acb-research"]):
                        gr.Markdown("## Kết quả nghiên cứu, so sánh mô hình và biểu đồ")
                        compare_refs = {}

                        def _mount_compare():
                            with gr.Column(elem_classes=["acb-research-card"]):
                                gr.Markdown("### So sánh nhiều mô hình trên cùng bài báo\nSử dụng tiêu đề, sapo và cặp ngưỡng đang cấu hình tại tab Phân tích.")
                                with gr.Row(elem_classes=["acb-compare-row"]):
                                    compare_refs["models"] = gr.Dropdown(
                                        choices=MODEL_CHOICES,
                                        value=[LR_NAME],
                                        multiselect=True,
                                        label="Mô hình so sánh",
                                        elem_id="compare-models",
                                        scale=4,
                                    )
                                    compare_refs["btn"] = gr.Button(
                                        "Chạy mô hình đã chọn",
                                        variant="primary",
                                        elem_id="compare-run",
                                        scale=1,
                                    )
                                compare_refs["table"] = gr.Dataframe(
                                    interactive=False,
                                    show_label=False,
                                    wrap=False,
                                    visible=False,
                                    elem_classes=["acb-df"],
                                )
                                compare_refs["details"] = gr.HTML(elem_id="compare-results")

                        _recorded_research(engine, _mount_compare)

            gr.Markdown(SCOPE, elem_classes=["acb-help"])

            # Hidden legacy simulator components kept ONLY for backward-compatible Gradio API & tests.
            with gr.Group(visible=False):
                demo_blur = gr.Checkbox(value=False, visible=False)
                demo_threshold = gr.Textbox(value="", visible=False)
                demo_masked = gr.Textbox(value="", visible=False)
                demo_output = gr.HTML(visible=False)

        models_cmp = compare_refs["models"]
        compare_btn = compare_refs["btn"]
        compare_table = compare_refs["table"]
        compare_details = compare_refs["details"]

        arguments = dict(concurrency_id="article-analysis", show_progress_on=result_box)

        # Keep the original Gradio endpoints and their exact input arity for existing clients & tests.
        gr.Button(visible=False).click(analyze, [title, lead, threshold], result_box, **arguments)
        gr.Button(visible=False).click(analyze_url, [url, threshold], [title, lead, result_box], **arguments)
        gr.Button(visible=False).click(extension_demo, [demo_blur, demo_threshold], demo_output)
        gr.Button(visible=False).click(extension_demo_selected, [demo_blur, demo_threshold, demo_masked], demo_output)
        gr.Button(visible=False).click(compare, [models_cmp, title, lead, threshold], [compare_table, compare_details])

        def load_next_sample(idx):
            if not examples:
                return gr.skip(), gr.skip(), idx
            row = examples[idx % len(examples)]
            return row[0], row[1], (idx + 1) % len(examples)

        load_sample_btn.click(load_next_sample, [sample_cursor], [title, lead, sample_cursor], queue=False, api_name=False)

        controls = [threshold_mode, threshold, masked_threshold, model_meta]
        ui.load(None, [threshold_catalog], None, queue=False, api_name=False,
                js="catalog => clickbaitWebThresholds.init(catalog)")
        for event, action, extra in (
            (model.input, "select", []),
            (threshold_mode.input, "mode", [threshold_mode]),
            (threshold.input, "full", [threshold]),
            (masked_threshold.input, "masked", [masked_threshold]),
            (reset_thresholds.click, "reset", []),
        ):
            event(None, [threshold_catalog, model, *extra], controls, queue=False, api_name=False,
                  js=f"(catalog, model, value) => clickbaitWebThresholds.update(catalog, model, '{action}', value)")

        fields = [title, lead, threshold, model, masked_threshold, threshold_mode]
        url_fields = [url, threshold, model, masked_threshold, threshold_mode]
        analyze_button.click(analyze_selected, fields, result_box, js=TEXT_PROFILE_JS, **arguments)
        title.submit(analyze_selected, fields, result_box, js=TEXT_PROFILE_JS, **arguments, api_name=False)
        url_button.click(analyze_url_selected, url_fields, [title, lead, result_box], js=URL_PROFILE_JS, **arguments)
        url.submit(analyze_url_selected, url_fields, [title, lead, result_box], js=URL_PROFILE_JS, **arguments, api_name=False)
        compare_fields = [models_cmp, title, lead, threshold, model, masked_threshold, threshold_mode]
        gr.Button(visible=False).click(compare_selected, [*compare_fields, api_drafts], [compare_table, compare_details])
        compare_btn.click(
            compare_browser, [*compare_fields, browser_drafts], [compare_table, compare_details],
            js=COMPARE_PROFILE_JS, api_name=False,
        )
    return ui
