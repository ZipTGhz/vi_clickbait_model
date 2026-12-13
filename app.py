"""
Ứng dụng Web Demo Gradio & Backend API cho Hệ thống Phát hiện Clickbait Tiếng Việt.
Chạy đồng thời trên cùng một cổng (mặc định http://127.0.0.1:7860):
1. Giao diện Gradio (Phục vụ thuyết trình, kiểm thử đa mô hình, XAI Highlight, xem báo cáo EDA & Benchmark).
2. REST API (FastAPI + CORS) phục vụ trực tiếp cho Chrome Extension (Tầng 1 Quét trang báo, Tầng 2 Trợ lý đọc bài, Tầng 3 Popup).
3. Trang báo điện tử giả lập (/demo-news) để kiểm thử trực quan Chrome Extension ngay lập tức.
"""

import os
import sys
import html
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Optional

import pandas as pd
import gradio as gr
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field

sys.stdout.reconfigure(encoding="utf-8")

from src.inference import ClickbaitInferenceEngine, extract_article_from_url


# ==============================================================================
# 1. KHỞI TẠO ENGINE SUY DIỄN & XUẤT TRỌNG SỐ CHO EXTENSION
# ==============================================================================
print("[SERVER] Đang khởi tạo ClickbaitInferenceEngine...")
ENGINE = ClickbaitInferenceEngine()
ENGINE.export_client_weights_for_extension("extension/model_weights.json")
print("[SERVER] Đã nạp thành công các mô hình ML/DL và xuất extension/model_weights.json!")


# ==============================================================================
# 2. CÁC MẪU BÀI BÁO THỰC TẾ ĐỂ DEMO NHANH (EXAMPLES)
# ==============================================================================
DEMO_EXAMPLES = [
    [
        "Hé lộ danh tính người đàn ông bí ẩn xuất hiện cùng nữ diễn viên lúc nửa đêm khiến MXH xôn xao!",
        "Tối 25/10, đoàn làm phim xác nhận người đi cùng nữ diễn viên tại sân bay Tân Sơn Nhất là trợ lý sản xuất hỗ trợ lịch trình quay quảng cáo.",
        "TF-IDF + Logistic Regression",
        0.50,
    ],
    [
        "Bất ngờ với thứ quả mọc dại đầy ở quê Việt Nam nhưng được bán giá tiền triệu tại nước ngoài, biết công dụng ai cũng ngỡ ngàng",
        "Quả tầm bóp (hay còn gọi là thù lù) từng mọc hoang ở nhiều vùng nông thôn Việt Nam hiện được xuất khẩu sang thị trường Nhật Bản và châu Âu nhờ giàu vitamin C.",
        "TF-IDF + Logistic Regression",
        0.50,
    ],
    [
        "Cảng hàng không Vinh tạm dừng khai thác từ ngày 1/7 để nâng cấp đường băng",
        "Nghệ AnCảng hàng không quốc tế Vinh sẽ đóng cửa tạm thời trong 6 tháng nhằm sửa chữa đường cất hạ cánh và mở rộng sân đỗ tàu bay theo quy hoạch của Bộ Giao thông Vận tải.",
        "TF-IDF + Logistic Regression",
        0.50,
    ],
    [
        "Ngân hàng Nhà nước giữ nguyên lãi suất điều hành nhằm ổn định thị trường tiền tệ quý IV - Báo Điện tử Chính phủ",
        "TTO - Ngày 26/10, Ngân hàng Nhà nước Việt Nam công bố báo cáo điều hành chính sách tiền tệ, tiếp tục duy trì mặt bằng lãi suất hỗ trợ doanh nghiệp phục hồi sản xuất.",
        "TF-IDF + Logistic Regression",
        0.50,
    ],
    [
        "Chỉ vì một thói quen vào buổi sáng mà 90% người Việt mắc phải, người đàn ông 35 tuổi nhận cái kết đắng!",
        "Các bác sĩ Bệnh viện Bạch Mai vừa tiếp nhận một bệnh nhân nam 35 tuổi nhập viện do viêm loét dạ dày cấp tính vì thường xuyên bỏ bữa sáng và uống cà phê đặc khi bụng đói.",
        "TF-IDF + Logistic Regression",
        0.50,
    ],
]


# ==============================================================================
# 3. THÀNH PHẦN GIAO DIỆN ĐÃ ÁP DỤNG MODERN WEB GUIDANCE & UNSLOP
# ==============================================================================
HEAD_HTML = """
<meta name="color-scheme" content="light dark">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Newsreader:opsz,wght@6..72,500&display=swap" rel="stylesheet">
"""


def _svg_icon(name: str, size: int = 16) -> str:
    """Trả về SVG nội tuyến chuẩn 16px, stroke 1.5, dùng currentColor (không emoji)."""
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
        "clock": (
            '<circle cx="12" cy="12" r="9"/>'
            '<path d="M12 7v5l3 2"/>'
        ),
        "pen-line": (
            '<path d="M12 20h9"/>'
            '<path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>'
        ),
        "check": '<path d="M20 6 9 17l-5-5"/>',
        "alert-circle": (
            '<circle cx="12" cy="12" r="9"/>'
            '<path d="M12 8v4"/>'
            '<path d="M12 16h.01"/>'
        ),
        "sliders": (
            '<path d="M4 21v-7"/>'
            '<path d="M4 10V3"/>'
            '<path d="M12 21v-9"/>'
            '<path d="M12 8V3"/>'
            '<path d="M20 21v-5"/>'
            '<path d="M20 12V3"/>'
            '<path d="M2 14h4"/>'
            '<path d="M10 8h4"/>'
            '<path d="M18 16h4"/>'
        ),
    }
    body = icons.get(name, icons["shield"])
    return (
        f'<svg class="acb-icon" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="1.5" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


def build_verdict_card_html(res: Dict[str, Any]) -> str:
    prob_pct = round(float(res.get("prob_clickbait", 0.0)) * 100.0, 1)
    prob_ratio = min(max(float(res.get("prob_clickbait", 0.0)), 0.015), 1.0)
    level = res.get("badge_level", "green")
    if level not in ("red", "yellow", "green"):
        level = "green"

    if level == "red":
        verdict_text = "Tin giật tít mức cao"
        pill_label = f"Giật tít · {prob_pct:.1f}%"
    elif level == "yellow":
        verdict_text = "Có yếu tố gây tò mò"
        pill_label = f"Chú ý · {prob_pct:.1f}%"
    else:
        verdict_text = "Tin không giật tít"
        pill_label = f"Trung lập · {prob_pct:.1f}%"

    reasons = res.get("reasons_vi", [])
    if reasons:
        reasons_html = "".join(
            f'<li class="acb-reason-item">{html.escape(str(r))}</li>'
            for r in reasons
        )
    else:
        reasons_html = '<li class="acb-reason-item">Không ghi nhận dấu hiệu bất thường trên tiêu đề và sapo</li>'

    triggers = res.get("trigger_words", [])
    if triggers:
        trigger_chips = "".join(
            f'<span class="acb-token-chip">{html.escape(str(t["word"]))}'
            f' <span class="acb-token-weight">+{float(t["weight"]):.2f}</span></span>'
            for t in triggers
        )
    else:
        trigger_chips = '<span class="acb-muted-note">Không phát hiện từ khóa kích thích nổi bật</span>'

    declickbait_block = ""
    if res.get("is_clickbait") or level == "yellow":
        safe_declickbait = html.escape(str(res.get("declickbait_title", "")))
        declickbait_block = f"""
        <div class="acb-declickbait">
            <div class="acb-declickbait-label">
                {_svg_icon("pen-line", 16)}
                <span>Tiêu đề trung lập gợi ý (rút trích từ sapo)</span>
            </div>
            <p class="acb-declickbait-text">{safe_declickbait}</p>
        </div>
        """

    gap = res.get("semantic_gap", {})
    gap_state_cls = "is-gap" if gap.get("has_gap") else "is-aligned"
    safe_badge_text = html.escape(pill_label)
    safe_verdict_vi = html.escape(verdict_text)
    safe_selected_model = html.escape(str(res.get("selected_model", "")))
    safe_gap_level = html.escape(str(gap.get("level", "Nhất quán")))
    safe_quick_summary = html.escape(str(res.get("quick_summary", "")))
    infer_ms = float(res.get("infer_time_ms", 0.0))

    return f"""
    <article class="acb-verdict-card acb-level-{level}">
        <header class="acb-verdict-header">
            <div class="acb-verdict-title-group">
                <span class="acb-status-pill">
                    <span class="acb-dot" aria-hidden="true"></span>
                    <span>{safe_badge_text}</span>
                </span>
                <h3 class="acb-verdict-heading">{safe_verdict_vi}</h3>
            </div>
            <div class="acb-meta-chip">
                {_svg_icon("clock", 16)}
                <span>{infer_ms:.1f} ms · {safe_selected_model}</span>
            </div>
        </header>

        <div class="acb-meter-section">
            <div class="acb-meter-row">
                <span class="acb-meter-label">Xác suất giật tít</span>
                <span class="acb-meter-value">{prob_pct:.1f}%</span>
            </div>
            <div class="acb-meter-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{prob_pct:.1f}" aria-label="Xác suất giật tít">
                <div class="acb-meter-fill" style="transform: scaleX({prob_ratio:.4f});"></div>
            </div>
        </div>

        <section class="acb-panel-block">
            <h4 class="acb-subblock-title">Lý do đánh giá</h4>
            <ul class="acb-reason-list">
                {reasons_html}
            </ul>
        </section>

        <div class="acb-evidence-grid">
            <section class="acb-panel-block">
                <h4 class="acb-subblock-title">Từ khóa nổi bật</h4>
                <div class="acb-chip-wrap">{trigger_chips}</div>
            </section>
            <section class="acb-panel-block">
                <div class="acb-gap-header">
                    <h4 class="acb-subblock-title">Đối chiếu Tiêu đề và Sapo</h4>
                    <span class="acb-gap-badge {gap_state_cls}">
                        <span class="acb-dot" aria-hidden="true"></span>
                        <span>{safe_gap_level}</span>
                    </span>
                </div>
                <p class="acb-sapo-summary"><strong>Tóm tắt Sapo:</strong> {safe_quick_summary}</p>
            </section>
        </div>

        {declickbait_block}
    </article>
    """


def build_preprocessing_html(prep: Dict[str, Any]) -> str:
    badges = []
    if prep.get("vnexpress_location_fixed"):
        badges.append('<span class="acb-prep-tag is-info">Tách địa danh dính đầu câu (VnExpress)</span>')
    if prep.get("baomoi_suffix_removed"):
        badges.append('<span class="acb-prep-tag is-warn">Cắt hậu tố tên báo (Báo Mới)</span>')
    if not badges:
        badges.append('<span class="acb-prep-tag">Chuẩn hóa Unicode NFC, dấu thanh và tách từ PyVi</span>')

    badges_html = " ".join(badges)
    safe_title_seg = html.escape(str(prep.get("title_seg", "")))
    safe_lead_seg = html.escape(str(prep.get("lead_seg", "") or "(Trống)"))

    return f"""
    <div class="acb-prep-card">
        <div class="acb-prep-header">
            <span class="acb-prep-label">Trạng thái tiền xử lý</span>
            <div class="acb-prep-tags">{badges_html}</div>
        </div>
        <div class="acb-prep-row">
            <span class="acb-prep-key">Tiêu đề sau tách từ (PyVi)</span>
            <code class="acb-prep-code">{safe_title_seg}</code>
        </div>
        <div class="acb-prep-row">
            <span class="acb-prep-key">Sapo sau tách từ (PyVi)</span>
            <code class="acb-prep-code">{safe_lead_seg}</code>
        </div>
    </div>
    """


def run_gradio_analysis(
    title: str,
    lead_paragraph: str,
    model_choice: str,
    sensitivity: float,
):
    if not title or not title.strip():
        empty_html = (
            '<div class="acb-empty-state">'
            "Nhập tiêu đề bài báo hoặc chọn một mẫu thử bên dưới để phân tích."
            "</div>"
        )
        return empty_html, [], {}, pd.DataFrame(), ""

    res = ENGINE.predict_single(
        title=title,
        lead_paragraph=lead_paragraph,
        model_choice=model_choice,
        sensitivity=sensitivity,
    )

    verdict_html = build_verdict_card_html(res)
    highlights = res["token_highlights"]
    model_scores = {f"{k} (Clickbait)": float(v) for k, v in res["model_scores"].items()}
    hc_df = pd.DataFrame(res["handcrafted_features"])[["name_vi", "value"]].rename(
        columns={"name_vi": "Đặc trưng ngôn ngữ (Hand-crafted)", "value": "Giá trị"}
    )
    prep_html = build_preprocessing_html(res["preprocessing"])

    return verdict_html, highlights, model_scores, hc_df, prep_html


def handle_url_fetch(url: str, model_choice: str, sensitivity: float):
    if not url or not url.strip():
        raise gr.Error("Vui lòng nhập đường dẫn URL bài báo (ví dụ: https://vnexpress.net/...)")
    try:
        scraped = extract_article_from_url(url.strip())
    except Exception as e:
        raise gr.Error(f"Không thể trích xuất tự động từ URL này: {str(e)}")

    title = scraped["title"]
    lead = scraped["lead_paragraph"]
    v_html, hl, scores, hc_df, p_html = run_gradio_analysis(title, lead, model_choice, sensitivity)
    return title, lead, v_html, hl, scores, hc_df, p_html


def get_benchmark_dataframe() -> pd.DataFrame:
    rows = []
    for b in ENGINE.benchmarks:
        rows.append({
            "Nhóm mô hình": b["group"],
            "Tên mô hình": b["model"],
            "Đầu vào": b["input_type"],
            "Accuracy": f"{b['accuracy']*100:.2f}%",
            "Precision (CB)": f"{b['precision_clickbait']*100:.2f}%",
            "Recall (CB)": f"{b['recall_clickbait']*100:.2f}%",
            "F1 (CB)": f"{b['f1_clickbait']*100:.2f}%",
            "Macro-F1": f"{b['macro_f1']*100:.2f}%",
            "ROC-AUC": f"{b['roc_auc']*100:.2f}%",
            "Trễ (ms/mẫu)": f"{b['infer_ms_per_sample']:.3f} ms",
        })
    return pd.DataFrame(rows)


def build_extension_simulator_html(blur_mode: bool = False, sensitivity: float = 0.50) -> str:
    """
    Mô phỏng trực quan giao diện Chrome Extension (Warm Newsprint + Late-Edition Desk)
    bên trong Gradio để trình bày cách Tầng 1 và Tầng 3 phối hợp trên trang báo.
    """
    sample_feed = [
        {
            "category": "Giải trí · Showbiz",
            "time": "15 phút trước",
            "title": "Hé lộ danh tính người đàn ông bí ẩn xuất hiện cùng nữ diễn viên lúc nửa đêm khiến MXH xôn xao!",
            "lead": "Tối 25/10, đoàn làm phim xác nhận người đi cùng nữ diễn viên tại sân bay Tân Sơn Nhất là trợ lý sản xuất hỗ trợ lịch trình quay quảng cáo.",
        },
        {
            "category": "Kinh tế · Vĩ mô",
            "time": "32 phút trước",
            "title": "Ngân hàng Nhà nước giữ nguyên lãi suất điều hành nhằm ổn định thị trường tiền tệ quý IV",
            "lead": "Ngày 26/10, Ngân hàng Nhà nước Việt Nam công bố báo cáo điều hành chính sách tiền tệ, tiếp tục duy trì mặt bằng lãi suất hỗ trợ doanh nghiệp phục hồi sản xuất.",
        },
        {
            "category": "Sức khỏe · Đời sống",
            "time": "1 giờ trước",
            "title": "Chỉ vì một thói quen vào buổi sáng mà 90% người Việt mắc phải, người đàn ông 35 tuổi nhận cái kết đắng!",
            "lead": "Các bác sĩ Bệnh viện Bạch Mai vừa tiếp nhận một bệnh nhân nam 35 tuổi nhập viện do viêm loét dạ dày cấp tính vì thường xuyên bỏ bữa sáng và uống cà phê đặc khi bụng đói.",
        },
        {
            "category": "Hạ tầng · Giao thông",
            "time": "2 giờ trước",
            "title": "Cảng hàng không Vinh tạm dừng khai thác từ ngày 1/7 để nâng cấp đường băng",
            "lead": "Cảng hàng không quốc tế Vinh sẽ đóng cửa tạm thời trong 6 tháng nhằm sửa chữa đường cất hạ cánh và mở rộng sân đỗ tàu bay theo quy hoạch của Bộ Giao thông Vận tải.",
        },
    ]

    cards_html = ""
    cb_count = 0
    for art in sample_feed:
        pred = ENGINE.predict_single(
            art["title"],
            art["lead"],
            model_choice="TF-IDF + Logistic Regression",
            sensitivity=sensitivity,
            include_phobert=False,
        )
        lvl = pred.get("badge_level", "green")
        if lvl not in ("red", "yellow", "green"):
            lvl = "green"
        if pred.get("is_clickbait"):
            cb_count += 1

        prob_pct = round(float(pred.get("prob_clickbait", 0.0)) * 100.0)
        if lvl == "red":
            badge_label = f"Giật tít · {prob_pct}%"
        elif lvl == "yellow":
            badge_label = f"Chú ý · {prob_pct}%"
        else:
            badge_label = "Trung lập"

        is_blurred = bool(blur_mode and pred.get("is_clickbait"))
        title_cls = "acb-sim-title acb-sim-title-blurred" if is_blurred else "acb-sim-title"
        blur_hint = (
            '<div class="acb-sim-blur-hint">Đã làm mờ tiêu đề giật tít (rê chuột hoặc Tab vào để đọc)</div>'
            if is_blurred
            else ""
        )

        trig_str = ", ".join(f'"{t["word"]}"' for t in pred.get("trigger_words", [])[:3]) or "Không có"
        safe_category = html.escape(art["category"])
        safe_time = html.escape(art["time"])
        safe_badge = html.escape(badge_label)
        safe_title = html.escape(art["title"])
        safe_trigs = html.escape(trig_str)
        safe_summary = html.escape(str(pred.get("quick_summary", "")))
        safe_declick = html.escape(str(pred.get("declickbait_title", "")))

        declick_row = (
            f'<div class="acb-sim-note-row is-neutralized"><strong>Tiêu đề trung lập:</strong> {safe_declick}</div>'
            if pred.get("is_clickbait")
            else ""
        )
        focus_attr = ' tabindex="0"' if is_blurred else ""

        cards_html += f"""
        <article class="acb-sim-card">
            <header class="acb-sim-card-head">
                <span class="acb-sim-meta">{safe_category} · {safe_time}</span>
                <span class="acb-sim-badge acb-sim-badge-{lvl}">
                    <span class="acb-dot" aria-hidden="true"></span>
                    <span>{safe_badge}</span>
                </span>
            </header>
            {blur_hint}
            <h4 class="{title_cls}"{focus_attr}>{safe_title}</h4>
            <div class="acb-sim-hovercard acb-sim-hover-{lvl}">
                <div class="acb-sim-note-row"><strong>Từ khóa chú ý:</strong> {safe_trigs}</div>
                <div class="acb-sim-note-row"><strong>Tóm tắt Sapo:</strong> {safe_summary}</div>
                {declick_row}
            </div>
        </article>
        """

    clean_count = 4 - cb_count
    clean_pct = int(clean_count / 4 * 100)
    sens_pct = int(sensitivity * 100)

    return f"""
    <div class="acb-sim-shell">
        <section class="acb-sim-feed" aria-label="Mô phỏng Tầng 1 trên trang báo">
            <header class="acb-sim-feed-header">
                <div>
                    <h3 class="acb-sim-panel-title">Trang chủ báo điện tử (Tầng 1: Ambient Badges)</h3>
                    <p class="acb-sim-panel-desc">Nhãn phân loại và khung đọc nhanh Sapo tự động gắn cạnh tiêu đề</p>
                </div>
                <a class="acb-sim-link" href="/demo-news" target="_blank" rel="noopener noreferrer">
                    {_svg_icon("external-link", 16)}
                    <span>Mở trang báo giả lập</span>
                </a>
            </header>
            <div class="acb-sim-list">
                {cards_html}
            </div>
        </section>

        <aside class="acb-sim-popup" aria-label="Mô phỏng Tầng 3 Action Popup">
            <header class="acb-sim-popup-head">
                <div class="acb-sim-popup-brand">
                    <span class="acb-sim-popup-mark">{_svg_icon("shield", 16)}</span>
                    <div>
                        <div class="acb-sim-popup-name">VN Anti-Clickbait Shield</div>
                        <div class="acb-sim-popup-sub">Tầng 3 · Action Popup (Late-Edition Desk)</div>
                    </div>
                </div>
                <span class="acb-sim-popup-status">
                    <span class="acb-dot" aria-hidden="true"></span>
                    <span>Đang bật</span>
                </span>
            </header>

            <div class="acb-sim-section-label">Thống kê phiên đọc</div>
            <div class="acb-sim-kpi-grid">
                <div class="acb-sim-kpi">
                    <div class="acb-sim-kpi-val is-warn">{cb_count}</div>
                    <div class="acb-sim-kpi-label">Bài cảnh báo</div>
                </div>
                <div class="acb-sim-kpi">
                    <div class="acb-sim-kpi-val">{cb_count * 2} phút</div>
                    <div class="acb-sim-kpi-label">Thời gian tiết kiệm</div>
                </div>
            </div>

            <div class="acb-sim-meter-card">
                <div class="acb-sim-meter-title">Chỉ số độ sạch trang hiện tại</div>
                <div class="acb-sim-stat-row">
                    <span>Tỷ lệ tin trung lập</span>
                    <span class="acb-sim-stat-val is-clean">{clean_pct}% ({clean_count}/4 bài)</span>
                </div>
                <div class="acb-sim-stat-row">
                    <span>Ngưỡng nhạy bộ lọc</span>
                    <span class="acb-sim-stat-val">{sens_pct}%</span>
                </div>
            </div>

            <div class="acb-sim-guide">
                <div class="acb-sim-guide-title">Cài đặt Extension trên Chrome / Edge</div>
                <ol class="acb-sim-guide-list">
                    <li>Mở <code>chrome://extensions</code></li>
                    <li>Bật chế độ Developer mode</li>
                    <li>Chọn Load unpacked và trỏ tới thư mục <code>extension/</code></li>
                </ol>
            </div>
        </aside>
    </div>
    """


# ==============================================================================
# 4. XÂY DỰNG GIAO DIỆN GRADIO BLOCKS (WARM NEWSPRINT & LATE-EDITION DESK)
# ==============================================================================
EDITORIAL_THEME = gr.themes.Base(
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
    border_color_accent="#b83227",
    border_color_accent_dark="#e05a4f",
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
    prose_header_text_weight="500",
    color_accent="#b83227",
    color_accent_soft="rgba(184, 50, 39, 0.10)",
    color_accent_soft_dark="rgba(224, 90, 79, 0.15)",
    slider_color="#b83227",
    slider_color_dark="#e05a4f",
    input_background_fill="#fdfbf7",
    input_background_fill_dark="#272420",
    input_border_color="rgba(31, 27, 22, 0.16)",
    input_border_color_dark="rgba(239, 233, 222, 0.16)",
    input_border_color_focus="#b83227",
    input_border_color_focus_dark="#e05a4f",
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

CUSTOM_CSS = """
:root {
  color-scheme: light dark;
  --acb-font-sans: "Be Vietnam Pro", "IBM Plex Sans", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --acb-font-serif: "Newsreader", Georgia, "Times New Roman", serif;
  --acb-font-mono: "JetBrains Mono", "IBM Plex Mono", ui-monospace, SFMono-Regular, Consolas, monospace;

  --acb-bg-light: #f7f4ee;
  --acb-surface-light: #fdfbf7;
  --acb-raised-light: #efe9df;
  --acb-hairline-light: rgb(31 27 22 / 0.11);
  --acb-border-strong-light: rgb(31 27 22 / 0.20);
  --acb-text-light: #1f1b16;
  --acb-text-secondary-light: #574f45;
  --acb-text-muted-light: #70675b;
  --acb-accent-light: #b83227;
  --acb-accent-soft-light: rgb(184 50 39 / 0.10);
  --acb-clean-light: #1e7a46;
  --acb-clean-soft-light: rgb(30 122 70 / 0.11);
  --acb-caution-light: #9a6008;
  --acb-caution-soft-light: rgb(154 96 8 / 0.12);
  --acb-red-light: #b83227;
  --acb-red-soft-light: rgb(184 50 39 / 0.10);
  --acb-shadow-light: 0 1px 2px rgb(31 27 22 / 0.05);

  --acb-bg-dark: #161513;
  --acb-surface-dark: #1d1b18;
  --acb-raised-dark: #272420;
  --acb-hairline-dark: rgb(239 233 222 / 0.10);
  --acb-border-strong-dark: rgb(239 233 222 / 0.22);
  --acb-text-dark: #efe9de;
  --acb-text-secondary-dark: #b6afa2;
  --acb-text-muted-dark: #938c80;
  --acb-accent-dark: #e05a4f;
  --acb-accent-soft-dark: rgb(224 90 79 / 0.15);
  --acb-clean-dark: #4cc38a;
  --acb-clean-soft-dark: rgb(76 195 138 / 0.14);
  --acb-caution-dark: #e5a93c;
  --acb-caution-soft-dark: rgb(229 169 60 / 0.14);
  --acb-red-dark: #e05a4f;
  --acb-red-soft-dark: rgb(224 90 79 / 0.14);
  --acb-shadow-dark: none;

  --acb-bg: var(--acb-bg-light);
  --acb-surface: var(--acb-surface-light);
  --acb-raised: var(--acb-raised-light);
  --acb-hairline: var(--acb-hairline-light);
  --acb-border-strong: var(--acb-border-strong-light);
  --acb-text: var(--acb-text-light);
  --acb-text-secondary: var(--acb-text-secondary-light);
  --acb-text-muted: var(--acb-text-muted-light);
  --acb-accent: var(--acb-accent-light);
  --acb-accent-soft: var(--acb-accent-soft-light);
  --acb-clean: var(--acb-clean-light);
  --acb-clean-soft: var(--acb-clean-soft-light);
  --acb-caution: var(--acb-caution-light);
  --acb-caution-soft: var(--acb-caution-soft-light);
  --acb-red: var(--acb-red-light);
  --acb-red-soft: var(--acb-red-soft-light);
  --acb-shadow: var(--acb-shadow-light);

  --acb-ease: cubic-bezier(0.22, 1, 0.36, 1);
  accent-color: var(--acb-accent);
  scrollbar-color: var(--acb-text-muted) var(--acb-bg);
}

@supports (color: light-dark(white, black)) {
  :root {
    --acb-bg: light-dark(var(--acb-bg-light), var(--acb-bg-dark));
    --acb-surface: light-dark(var(--acb-surface-light), var(--acb-surface-dark));
    --acb-raised: light-dark(var(--acb-raised-light), var(--acb-raised-dark));
    --acb-hairline: light-dark(var(--acb-hairline-light), var(--acb-hairline-dark));
    --acb-border-strong: light-dark(var(--acb-border-strong-light), var(--acb-border-strong-dark));
    --acb-text: light-dark(var(--acb-text-light), var(--acb-text-dark));
    --acb-text-secondary: light-dark(var(--acb-text-secondary-light), var(--acb-text-secondary-dark));
    --acb-text-muted: light-dark(var(--acb-text-muted-light), var(--acb-text-muted-dark));
    --acb-accent: light-dark(var(--acb-accent-light), var(--acb-accent-dark));
    --acb-accent-soft: light-dark(var(--acb-accent-soft-light), var(--acb-accent-soft-dark));
    --acb-clean: light-dark(var(--acb-clean-light), var(--acb-clean-dark));
    --acb-clean-soft: light-dark(var(--acb-clean-soft-light), var(--acb-clean-soft-dark));
    --acb-caution: light-dark(var(--acb-caution-light), var(--acb-caution-dark));
    --acb-caution-soft: light-dark(var(--acb-caution-soft-light), var(--acb-caution-soft-dark));
    --acb-red: light-dark(var(--acb-red-light), var(--acb-red-dark));
    --acb-red-soft: light-dark(var(--acb-red-soft-light), var(--acb-red-soft-dark));
  }
}

@media (prefers-color-scheme: dark) {
  :root {
    --acb-bg: var(--acb-bg-dark);
    --acb-surface: var(--acb-surface-dark);
    --acb-raised: var(--acb-raised-dark);
    --acb-hairline: var(--acb-hairline-dark);
    --acb-border-strong: var(--acb-border-strong-dark);
    --acb-text: var(--acb-text-dark);
    --acb-text-secondary: var(--acb-text-secondary-dark);
    --acb-text-muted: var(--acb-text-muted-dark);
    --acb-accent: var(--acb-accent-dark);
    --acb-accent-soft: var(--acb-accent-soft-dark);
    --acb-clean: var(--acb-clean-dark);
    --acb-clean-soft: var(--acb-clean-soft-dark);
    --acb-caution: var(--acb-caution-dark);
    --acb-caution-soft: var(--acb-caution-soft-dark);
    --acb-red: var(--acb-red-dark);
    --acb-red-soft: var(--acb-red-soft-dark);
    --acb-shadow: var(--acb-shadow-dark);
  }
}

body.dark,
.dark {
  --acb-bg: var(--acb-bg-dark);
  --acb-surface: var(--acb-surface-dark);
  --acb-raised: var(--acb-raised-dark);
  --acb-hairline: var(--acb-hairline-dark);
  --acb-border-strong: var(--acb-border-strong-dark);
  --acb-text: var(--acb-text-dark);
  --acb-text-secondary: var(--acb-text-secondary-dark);
  --acb-text-muted: var(--acb-text-muted-dark);
  --acb-accent: var(--acb-accent-dark);
  --acb-accent-soft: var(--acb-accent-soft-dark);
  --acb-clean: var(--acb-clean-dark);
  --acb-clean-soft: var(--acb-clean-soft-dark);
  --acb-caution: var(--acb-caution-dark);
  --acb-caution-soft: var(--acb-caution-soft-dark);
  --acb-red: var(--acb-red-dark);
  --acb-red-soft: var(--acb-red-soft-dark);
  --acb-shadow: var(--acb-shadow-dark);
  color-scheme: dark;
}

@supports not (scrollbar-color: auto) {
  ::-webkit-scrollbar { width: 10px; height: 10px; }
  ::-webkit-scrollbar-thumb { background: var(--acb-text-muted); border-radius: 6px; }
  ::-webkit-scrollbar-track { background: var(--acb-bg); }
}

body {
  font-family: var(--acb-font-sans);
  background-color: var(--acb-bg);
  color: var(--acb-text);
  scrollbar-gutter: stable;
}

.gradio-container {
  max-inline-size: 1360px !important;
  margin-inline: auto !important;
  padding-inline: clamp(16px, 2.5vw, 28px) !important;
  padding-block: 16px 36px !important;
  font-family: var(--acb-font-sans) !important;
}

.gradio-container .contain {
  max-inline-size: 100% !important;
}

.acb-icon {
  display: inline-block;
  flex-shrink: 0;
  vertical-align: middle;
}

.acb-dot {
  display: inline-block;
  inline-size: 6px;
  block-size: 6px;
  border-radius: 50%;
  flex-shrink: 0;
  background-color: currentColor;
}

/* Focus indicators */
.gradio-container :is(button, a, input, textarea, select, [role="tab"], [tabindex="0"]):focus-visible {
  outline: 2px solid var(--acb-accent) !important;
  outline-offset: 2px !important;
}

/* Masthead header */
.acb-masthead {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px 24px;
  padding: 16px 24px;
  margin-block-end: 16px;
  background-color: var(--acb-surface);
  border: 1px solid var(--acb-hairline);
  border-block-start: 2px solid var(--acb-accent);
  border-radius: 12px;
  box-shadow: var(--acb-shadow);
}

.acb-masthead-copy {
  flex: 1 1 420px;
  max-inline-size: 66ch;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.acb-masthead-kicker {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-family: var(--acb-font-mono);
  font-size: 12px;
  font-weight: 500;
  color: var(--acb-text-secondary);
}

.acb-masthead-title {
  margin: 0;
  font-family: var(--acb-font-serif);
  font-size: clamp(24px, 2.4vw, 30px);
  font-weight: 500;
  line-height: 1.18;
  letter-spacing: -0.015em;
  color: var(--acb-text);
}

.acb-masthead-desc {
  margin: 0;
  font-size: 14px;
  font-weight: 400;
  line-height: 1.5;
  color: var(--acb-text-secondary);
}

.acb-masthead-action,
.acb-sim-link {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  min-block-size: 36px;
  padding: 8px 16px;
  border-radius: 8px;
  background-color: var(--acb-raised);
  border: 1px solid var(--acb-hairline);
  color: var(--acb-text) !important;
  text-decoration: none !important;
  font-size: 13.5px;
  font-weight: 500;
  white-space: nowrap;
  transition: background-color 150ms var(--acb-ease), border-color 150ms var(--acb-ease);
}

.acb-masthead-action:hover,
.acb-sim-link:hover {
  background-color: var(--acb-surface);
  border-color: var(--acb-border-strong);
}

/* Gradio tabs & headings */
.gradio-container .tabs > .tab-nav {
  border-block-end: 1px solid var(--acb-hairline) !important;
  gap: 4px !important;
  margin-block-end: 16px !important;
}

.gradio-container .tabs > .tab-nav button {
  min-block-size: 40px !important;
  padding: 8px 16px !important;
  font-size: 14px !important;
  font-weight: 500 !important;
  color: var(--acb-text-secondary) !important;
  background: transparent !important;
  border-width: 0 0 2px 0 !important;
  border-style: solid !important;
  border-color: transparent !important;
  border-radius: 0 !important;
  transition: color 150ms var(--acb-ease), border-color 150ms var(--acb-ease) !important;
}

.gradio-container .tabs > .tab-nav button.selected {
  color: var(--acb-text) !important;
  background: transparent !important;
  border-color: transparent transparent var(--acb-accent) transparent !important;
}

.acb-url-row {
  align-items: flex-end !important;
}

.gradio-container .prose h2 {
  font-family: var(--acb-font-sans) !important;
  font-size: 16px !important;
  font-weight: 600 !important;
  color: var(--acb-text) !important;
  margin-block: 0 8px !important;
}

.gradio-container button.primary {
  min-block-size: 44px !important;
  transition: background-color 150ms var(--acb-ease), transform 120ms var(--acb-ease) !important;
}

@media (prefers-reduced-motion: no-preference) {
  .gradio-container button.primary:active {
    transform: scale(0.98);
  }
}

.acb-empty-state {
  padding: 24px;
  border: 1px dashed var(--acb-border-strong);
  border-radius: 12px;
  background-color: var(--acb-surface);
  color: var(--acb-text-secondary);
  font-size: 14px;
  text-align: center;
}

/* Verdict proof card */
.acb-verdict-card {
  container: verdict / inline-size;
  background-color: var(--acb-surface);
  border: 1px solid var(--acb-hairline);
  border-block-start: 2px solid var(--acb-sem-color, var(--acb-accent));
  border-radius: 12px;
  padding: 16px 20px;
  display: flex;
  flex-direction: column;
  gap: 12px;
  box-shadow: var(--acb-shadow);
  color: var(--acb-text);
}

.acb-verdict-card.acb-level-red {
  --acb-sem-color: var(--acb-red);
  --acb-sem-soft: var(--acb-red-soft);
}

.acb-verdict-card.acb-level-yellow {
  --acb-sem-color: var(--acb-caution);
  --acb-sem-soft: var(--acb-caution-soft);
}

.acb-verdict-card.acb-level-green {
  --acb-sem-color: var(--acb-clean);
  --acb-sem-soft: var(--acb-clean-soft);
}

.acb-verdict-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding-block-end: 12px;
  border-block-end: 1px solid var(--acb-hairline);
}

.acb-verdict-title-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
}

.acb-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 4px 12px;
  border-radius: 6px;
  background-color: var(--acb-sem-soft);
  color: var(--acb-sem-color);
  border: 1px solid color-mix(in oklab, var(--acb-sem-color) 28%, transparent);
  font-family: var(--acb-font-mono);
  font-size: 13px;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
}

.acb-verdict-heading {
  margin: 0;
  font-size: 18px;
  font-weight: 600;
  line-height: 1.25;
  color: var(--acb-text);
}

.acb-meta-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 6px;
  background-color: var(--acb-raised);
  border: 1px solid var(--acb-hairline);
  color: var(--acb-text-secondary);
  font-family: var(--acb-font-mono);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}

.acb-meter-section {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.acb-meter-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 13.5px;
  font-weight: 500;
}

.acb-meter-label {
  color: var(--acb-text-secondary);
}

.acb-meter-value {
  font-family: var(--acb-font-mono);
  font-size: 16px;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  color: var(--acb-sem-color);
}

.acb-meter-track {
  inline-size: 100%;
  block-size: 8px;
  border-radius: 4px;
  background-color: var(--acb-raised);
  border: 1px solid var(--acb-hairline);
  overflow: clip;
}

.acb-meter-fill {
  inline-size: 100%;
  block-size: 100%;
  background-color: var(--acb-sem-color);
  transform-origin: left center;
}

@media (prefers-reduced-motion: no-preference) {
  .acb-meter-fill {
    transition: transform 220ms var(--acb-ease);
  }
}

.acb-panel-block {
  background-color: var(--acb-bg);
  border: 1px solid var(--acb-hairline);
  border-radius: 8px;
  padding: 12px 16px;
}

.acb-subblock-title {
  margin: 0 0 8px 0;
  font-size: 13px;
  font-weight: 500;
  color: var(--acb-text-secondary);
}

.acb-reason-list {
  margin: 0;
  padding-inline-start: 18px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.acb-reason-item {
  font-size: 14px;
  line-height: 1.5;
  color: var(--acb-text);
}

.acb-evidence-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}

@container verdict (inline-size < 540px) {
  .acb-evidence-grid {
    grid-template-columns: 1fr;
  }
}

.acb-chip-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.acb-token-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 6px;
  background-color: var(--acb-surface);
  border: 1px solid var(--acb-hairline);
  font-size: 12.5px;
  font-weight: 500;
  color: var(--acb-text);
}

.acb-token-weight {
  font-family: var(--acb-font-mono);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  color: var(--acb-accent);
}

.acb-muted-note {
  font-size: 13px;
  color: var(--acb-text-muted);
}

.acb-gap-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-block-end: 8px;
}

.acb-gap-header .acb-subblock-title {
  margin-block-end: 0;
}

.acb-gap-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 2px 8px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 500;
}

.acb-gap-badge.is-gap {
  background-color: var(--acb-red-soft);
  color: var(--acb-red);
}

.acb-gap-badge.is-aligned {
  background-color: var(--acb-clean-soft);
  color: var(--acb-clean);
}

.acb-sapo-summary {
  margin: 0;
  font-size: 13.5px;
  line-height: 1.5;
  color: var(--acb-text);
}

.acb-sapo-summary strong {
  font-weight: 500;
  color: var(--acb-text-secondary);
}

.acb-declickbait {
  padding: 12px 16px;
  background-color: var(--acb-surface);
  border: 1px solid var(--acb-hairline);
  border-inline-start: 3px solid var(--acb-accent);
  border-radius: 8px;
}

.acb-declickbait-label {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--acb-accent);
  margin-block-end: 6px;
}

.acb-declickbait-text {
  margin: 0;
  font-family: var(--acb-font-serif);
  font-size: 17px;
  font-weight: 500;
  line-height: 1.4;
  color: var(--acb-text);
}

/* Preprocessing detail card */
.acb-prep-card {
  background-color: var(--acb-surface);
  border: 1px solid var(--acb-hairline);
  border-radius: 8px;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.acb-prep-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
}

.acb-prep-label {
  font-size: 13px;
  font-weight: 500;
  color: var(--acb-text);
}

.acb-prep-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.acb-prep-tag {
  padding: 3px 10px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 500;
  background-color: var(--acb-raised);
  border: 1px solid var(--acb-hairline);
  color: var(--acb-text-secondary);
}

.acb-prep-tag.is-info {
  background-color: var(--acb-clean-soft);
  color: var(--acb-clean);
}

.acb-prep-tag.is-warn {
  background-color: var(--acb-caution-soft);
  color: var(--acb-caution);
}

.acb-prep-row {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.acb-prep-key {
  font-size: 12.5px;
  font-weight: 500;
  color: var(--acb-text-secondary);
}

.acb-prep-code {
  display: block;
  padding: 8px 10px;
  border-radius: 6px;
  background-color: var(--acb-raised);
  border: 1px solid var(--acb-hairline);
  font-family: var(--acb-font-mono);
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--acb-text);
  overflow-wrap: anywhere;
}

/* Tab 2: Extension simulator */
.acb-sim-shell {
  container: extsim / inline-size;
  display: grid;
  grid-template-columns: minmax(0, 2fr) minmax(300px, 1fr);
  gap: 20px;
  align-items: start;
}

@container extsim (inline-size < 780px) {
  .acb-sim-shell {
    grid-template-columns: 1fr;
  }
}

.acb-sim-feed {
  background-color: var(--acb-bg);
  border: 1px solid var(--acb-hairline);
  border-radius: 12px;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.acb-sim-feed-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
}

.acb-sim-feed-header > div {
  flex: 1 1 260px;
}

.acb-sim-panel-title {
  margin: 0;
  font-size: 16px;
  font-weight: 600;
  color: var(--acb-text);
}

.acb-sim-panel-desc {
  margin: 4px 0 0 0;
  font-size: 13px;
  color: var(--acb-text-secondary);
}

.acb-sim-list {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.acb-sim-card {
  background-color: var(--acb-surface);
  border: 1px solid var(--acb-hairline);
  border-radius: 10px;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.acb-sim-card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.acb-sim-meta {
  font-size: 12.5px;
  color: var(--acb-text-muted);
}

.acb-sim-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 6px;
  font-family: var(--acb-font-mono);
  font-size: 12px;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
}

.acb-sim-badge-red {
  background-color: var(--acb-red-soft);
  color: var(--acb-red);
  border: 1px solid color-mix(in oklab, var(--acb-red) 28%, transparent);
}

.acb-sim-badge-yellow {
  background-color: var(--acb-caution-soft);
  color: var(--acb-caution);
  border: 1px solid color-mix(in oklab, var(--acb-caution) 28%, transparent);
}

.acb-sim-badge-green {
  background-color: var(--acb-clean-soft);
  color: var(--acb-clean);
  border: 1px solid color-mix(in oklab, var(--acb-clean) 28%, transparent);
}

.acb-sim-blur-hint {
  font-size: 12px;
  font-weight: 500;
  color: var(--acb-red);
}

.acb-sim-title {
  margin: 0;
  font-size: 15.5px;
  font-weight: 600;
  line-height: 1.4;
  color: var(--acb-text);
  transition: opacity 160ms var(--acb-ease);
}

.acb-sim-title-blurred {
  filter: blur(4px);
  opacity: 0.55;
  cursor: pointer;
}

.acb-sim-title-blurred:hover,
.acb-sim-title-blurred:focus-visible {
  filter: none;
  opacity: 1;
}

.acb-sim-hovercard {
  background-color: var(--acb-raised);
  border-inline-start: 2px solid var(--acb-hairline);
  border-radius: 6px;
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 13px;
  line-height: 1.45;
  color: var(--acb-text);
}

.acb-sim-hover-red { border-inline-start-color: var(--acb-red); }
.acb-sim-hover-yellow { border-inline-start-color: var(--acb-caution); }
.acb-sim-hover-green { border-inline-start-color: var(--acb-clean); }

.acb-sim-note-row strong {
  font-weight: 500;
  color: var(--acb-text-secondary);
}

.acb-sim-note-row.is-neutralized {
  color: var(--acb-accent);
}

/* Extension popup preview in Late-Edition Desk surface */
.acb-sim-popup {
  color-scheme: dark;
  background-color: var(--acb-surface-dark) !important;
  color: var(--acb-text-dark) !important;
  border: 1px solid var(--acb-hairline-dark);
  border-radius: 12px;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.acb-sim-popup :where(div, p, ol, li, span, strong) {
  color: inherit;
}

.acb-sim-popup-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding-block-end: 12px;
  border-block-end: 1px solid var(--acb-hairline-dark);
}

.acb-sim-popup-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  min-inline-size: 0;
}

.acb-sim-popup-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  inline-size: 32px;
  block-size: 32px;
  flex-shrink: 0;
  border-radius: 8px;
  background-color: var(--acb-raised-dark);
  border: 1px solid var(--acb-hairline-dark);
  color: var(--acb-text-dark) !important;
}

.acb-sim-popup-mark svg {
  color: var(--acb-text-dark) !important;
  stroke: currentColor !important;
}

.acb-sim-popup-name {
  font-size: 14px;
  font-weight: 600;
  color: var(--acb-text-dark) !important;
}

.acb-sim-popup-sub {
  font-size: 12px;
  color: var(--acb-text-secondary-dark) !important;
}

.acb-sim-popup-status {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
  white-space: nowrap;
  padding: 4px 10px;
  border-radius: 6px;
  background-color: var(--acb-clean-soft-dark) !important;
  color: var(--acb-clean-dark) !important;
  border: 1px solid color-mix(in oklab, var(--acb-clean-dark) 28%, transparent);
  font-size: 12px;
  font-weight: 500;
}

.acb-sim-section-label {
  font-size: 12.5px;
  font-weight: 500;
  color: var(--acb-text-secondary-dark) !important;
}

.acb-sim-kpi-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

.acb-sim-kpi {
  background-color: var(--acb-raised-dark);
  border: 1px solid var(--acb-hairline-dark);
  border-radius: 8px;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.acb-sim-kpi-val {
  font-family: var(--acb-font-mono);
  font-size: 22px;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  line-height: 1.1;
  color: var(--acb-text-dark) !important;
}

.acb-sim-kpi-val.is-warn {
  color: var(--acb-red-dark) !important;
}

.acb-sim-kpi-label {
  font-size: 12px;
  color: var(--acb-text-secondary-dark) !important;
}

.acb-sim-meter-card {
  background-color: var(--acb-raised-dark);
  border: 1px solid var(--acb-hairline-dark);
  border-radius: 8px;
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.acb-sim-meter-title {
  font-size: 13px;
  font-weight: 500;
  color: var(--acb-text-dark) !important;
}

.acb-sim-stat-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 12.5px;
  color: var(--acb-text-secondary-dark) !important;
}

.acb-sim-stat-val {
  font-family: var(--acb-font-mono);
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  color: var(--acb-text-dark) !important;
}

.acb-sim-stat-val.is-clean {
  color: var(--acb-clean-dark) !important;
}

.acb-sim-guide {
  border-block-start: 1px solid var(--acb-hairline-dark);
  padding-block-start: 12px;
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--acb-text-secondary-dark) !important;
}

.acb-sim-guide-title {
  font-weight: 500;
  color: var(--acb-text-dark) !important;
  margin-block-end: 6px;
}

.acb-sim-guide-list {
  margin: 0;
  padding-inline-start: 18px;
  color: var(--acb-text-secondary-dark) !important;
}

.acb-sim-guide-list li {
  color: var(--acb-text-secondary-dark) !important;
  margin-block-end: 2px;
}

.acb-sim-guide code {
  font-family: var(--acb-font-mono);
  font-size: 12px;
  color: var(--acb-text-dark) !important;
  background-color: var(--acb-raised-dark) !important;
  padding: 1px 5px;
  border-radius: 4px;
}

@media (forced-colors: active) {
  .acb-masthead,
  .acb-verdict-card,
  .acb-panel-block,
  .acb-declickbait,
  .acb-prep-card,
  .acb-sim-feed,
  .acb-sim-card,
  .acb-sim-popup,
  .acb-sim-kpi,
  .acb-sim-meter-card,
  .acb-meter-track {
    border: 1px solid CanvasText !important;
    background: Canvas !important;
    color: CanvasText !important;
  }

  .acb-meter-fill {
    background-color: Highlight !important;
  }

  :is(button, a, input, textarea, select, [role="tab"]):focus-visible {
    outline: 2px solid Highlight !important;
    outline-offset: 2px !important;
  }
}
"""

MASTHEAD_HTML = f"""
<header class="acb-masthead">
    <div class="acb-masthead-copy">
        <div class="acb-masthead-kicker">
            {_svg_icon("shield", 16)}
            <span>VN Anti-Clickbait · Nghiên cứu NLP tiếng Việt</span>
        </div>
        <h1 class="acb-masthead-title">Phân tích và giải thích tin giật tít tiếng Việt</h1>
        <p class="acb-masthead-desc">
            Đối chiếu Tiêu đề (Title) và Đoạn mở đầu (Sapo) qua 6 mô hình ML, Deep Learning và PhoBERT-base-v2 kèm trích xuất tiêu đề trung lập.
        </p>
    </div>
    <div>
        <a class="acb-masthead-action" href="/demo-news" target="_blank" rel="noopener noreferrer">
            {_svg_icon("external-link", 16)}
            <span>Mở trang báo thử nghiệm</span>
        </a>
    </div>
</header>
"""

with gr.Blocks(title="VN Anti-Clickbait — Bàn kiểm chứng tin giật tít") as gradio_app:
    gr.HTML(MASTHEAD_HTML)

    with gr.Tabs():
        # ----------------------------------------------------------------------
        # TAB 1: PHÂN TÍCH & GIẢI THÍCH MÔ HÌNH
        # ----------------------------------------------------------------------
        with gr.TabItem("1. Phân tích bài báo & XAI"):
            with gr.Row():
                with gr.Column(scale=5):
                    gr.Markdown("## Đầu vào bài báo")
                    with gr.Row(elem_classes=["acb-url-row"]):
                        url_input = gr.Textbox(
                            label="URL bài báo điện tử",
                            placeholder="https://vnexpress.net/...",
                            scale=4,
                        )
                        fetch_btn = gr.Button("Trích xuất URL", variant="secondary", scale=1)

                    title_input = gr.Textbox(
                        label="Tiêu đề bài báo (Title)",
                        placeholder="Nhập tiêu đề bài báo tiếng Việt",
                        lines=2,
                        value=DEMO_EXAMPLES[0][0],
                    )
                    lead_input = gr.Textbox(
                        label="Đoạn mở đầu / Sapo (Lead Paragraph)",
                        placeholder="Nhập đoạn sapo tóm tắt ở đầu bài báo",
                        lines=3,
                        value=DEMO_EXAMPLES[0][1],
                    )

                    model_dropdown = gr.Dropdown(
                        label="Mô hình suy diễn",
                        choices=[
                            "TF-IDF + Logistic Regression",
                            "PhoBERT-base-v2 (Transformer)",
                            "TF-IDF + Linear SVM",
                            "Ensemble (Đa mô hình)",
                            "BiLSTM (Deep Learning)",
                            "TextCNN (Deep Learning)",
                        ],
                        value="TF-IDF + Logistic Regression",
                    )
                    sensitivity_slider = gr.Slider(
                        label="Ngưỡng nhạy bộ lọc",
                        minimum=0.35,
                        maximum=0.75,
                        step=0.05,
                        value=0.50,
                    )

                    analyze_btn = gr.Button("Phân tích bài báo", variant="primary", size="lg")

                    gr.Examples(
                        label="Mẫu bài báo thực tế (Giật tít, Chính thống, Lỗi dính chữ VnExpress và hậu tố Báo Mới)",
                        examples=DEMO_EXAMPLES,
                        inputs=[title_input, lead_input, model_dropdown, sensitivity_slider],
                    )

                with gr.Column(scale=6):
                    gr.Markdown("## Kết quả kiểm chứng và giải thích")
                    verdict_output = gr.HTML(label="Kết luận")

                    highlighted_output = gr.HighlightedText(
                        label="Đóng góp từ khóa theo token (XAI Attribution)",
                        combine_adjacent=False,
                        show_legend=True,
                        color_map={
                            "Giật tít mạnh": "#b83227",
                            "Gợi tò mò": "#9a6008",
                            "Không giật tít": "#1e7a46",
                        },
                    )

                    with gr.Accordion("Chi tiết kỹ thuật: Điểm số 6 mô hình, Tiền xử lý và 12 đặc trưng thủ công", open=False):
                        model_scores_output = gr.Label(
                            label="So sánh xác suất giật tít giữa các mô hình",
                            num_top_classes=6,
                        )
                        prep_output = gr.HTML(label="Chi tiết tiền xử lý")
                        hc_table_output = gr.Dataframe(
                            label="12 đặc trưng ngôn ngữ thủ công (Hand-crafted Features)",
                            interactive=False,
                        )

        # ----------------------------------------------------------------------
        # TAB 2: MÔ PHỎNG GIAO DIỆN EXTENSION 3 TẦNG
        # ----------------------------------------------------------------------
        with gr.TabItem("2. Mô phỏng Extension 3 tầng"):
            gr.Markdown(
                """
                ## Tương tác trực tiếp trên trang báo không cần sao chép thủ công
                Tiện ích tự động gắn nhãn **Trung lập**, **Chú ý** hoặc **Giật tít** cạnh tiêu đề, hiển thị tóm tắt Sapo khi rê chuột và hỗ trợ làm mờ tin câu view.
                """
            )
            with gr.Row():
                sim_blur_toggle = gr.Checkbox(
                    label="Làm mờ tiêu đề giật tít trên trang báo",
                    value=False,
                )
                sim_sens_slider = gr.Slider(
                    label="Độ nhạy bộ lọc Extension",
                    minimum=0.35,
                    maximum=0.75,
                    step=0.05,
                    value=0.50,
                )
            sim_html_output = gr.HTML(value=build_extension_simulator_html(False, 0.50))

            sim_blur_toggle.change(
                fn=build_extension_simulator_html,
                inputs=[sim_blur_toggle, sim_sens_slider],
                outputs=sim_html_output,
            )
            sim_sens_slider.change(
                fn=build_extension_simulator_html,
                inputs=[sim_blur_toggle, sim_sens_slider],
                outputs=sim_html_output,
            )

        # ----------------------------------------------------------------------
        # TAB 3: BẢNG ĐIỂM THỰC NGHIỆM & BIỂU ĐỒ EDA
        # ----------------------------------------------------------------------
        with gr.TabItem("3. Bảng điểm & Biểu đồ EDA"):
            gr.Markdown("## Bảng điểm thực nghiệm trên tập kiểm tra (N = 506)")
            gr.Dataframe(
                value=get_benchmark_dataframe(),
                interactive=False,
            )

            gr.Markdown("## Bộ biểu đồ khám phá dữ liệu và Feature Importance")
            figure_files = [
                ("outputs/figures/01_label_distribution.png", "1. Phân phối nhãn Clickbait vs Non-Clickbait"),
                ("outputs/figures/02_source_category_distribution.png", "2. Phân bố theo nguồn báo và chuyên mục"),
                ("outputs/figures/03_text_length_distribution.png", "3. Phân phối độ dài Tiêu đề và Đoạn mở đầu"),
                ("outputs/figures/04_punctuation_features.png", "4. Tỷ lệ dấu câu và chữ số"),
                ("outputs/figures/05_wordcloud_comparison.png", "5. WordCloud đối sánh từ vựng hai nhãn"),
                ("outputs/figures/09_feature_importance_top20.png", "6. Top 20 n-grams đặc trưng của Logistic Regression"),
            ]
            existing_figs = [(p, cap) for p, cap in figure_files if os.path.exists(p)]
            if existing_figs:
                gr.Gallery(
                    value=existing_figs,
                    label="Biểu đồ phân tích tập dữ liệu báo chí tiếng Việt",
                    columns=2,
                    height=520,
                )

    # Sự kiện tương tác Tab 1
    analyze_btn.click(
        fn=run_gradio_analysis,
        inputs=[title_input, lead_input, model_dropdown, sensitivity_slider],
        outputs=[verdict_output, highlighted_output, model_scores_output, hc_table_output, prep_output],
    )
    title_input.submit(
        fn=run_gradio_analysis,
        inputs=[title_input, lead_input, model_dropdown, sensitivity_slider],
        outputs=[verdict_output, highlighted_output, model_scores_output, hc_table_output, prep_output],
    )
    fetch_btn.click(
        fn=handle_url_fetch,
        inputs=[url_input, model_dropdown, sensitivity_slider],
        outputs=[title_input, lead_input, verdict_output, highlighted_output, model_scores_output, hc_table_output, prep_output],
    )

    gradio_app.load(
        fn=run_gradio_analysis,
        inputs=[title_input, lead_input, model_dropdown, sensitivity_slider],
        outputs=[verdict_output, highlighted_output, model_scores_output, hc_table_output, prep_output],
    )


# ==============================================================================
# 5. FASTAPI BACKEND SERVER PHỤC VỤ CHROME EXTENSION (MANIFEST V3)
# ==============================================================================
api_app = FastAPI(
    title="VN Anti-Clickbait API & Gradio Hub",
    description="REST API phục vụ Chrome Extension Phát hiện Clickbait Tiếng Việt",
    version="1.0.0",
)

api_app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:7860", "http://localhost:7860"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SinglePredictRequest(BaseModel):
    title: str = Field(..., max_length=500, description="Tiêu đề bài báo")
    lead_paragraph: str = Field("", max_length=2500, description="Đoạn mở đầu / sapo bài báo")
    model_choice: str = Field("TF-IDF + Logistic Regression", description="Mô hình lựa chọn")
    sensitivity: float = Field(0.50, ge=0.2, le=0.9)


class BatchArticleItem(BaseModel):
    id: str = Field(..., max_length=128)
    title: str = Field(..., max_length=500)
    lead_paragraph: str = Field("", max_length=2500)


class BatchPredictRequest(BaseModel):
    items: List[BatchArticleItem]
    sensitivity: float = Field(0.50, ge=0.2, le=0.9)


class UrlExtractRequest(BaseModel):
    url: str = Field(..., max_length=2048)
    sensitivity: float = Field(0.50, ge=0.2, le=0.9)


class FeedbackRequest(BaseModel):
    url: str = Field("", max_length=2048)
    title: str = Field(..., max_length=500)
    lead_paragraph: str = Field("", max_length=2000)
    predicted_label: str = Field(..., max_length=64)
    user_suggested_label: str = Field(..., max_length=64)
    comment: str = Field("", max_length=1000)


@api_app.get("/api/health")
def api_health():
    loaded = []
    if ENGINE.lr_model is not None:
        loaded.append("Logistic Regression")
    if ENGINE.svm_model is not None:
        loaded.append("Linear SVM")
    if ENGINE.bilstm_model is not None:
        loaded.append("BiLSTM")
    if ENGINE.textcnn_model is not None:
        loaded.append("TextCNN")
    if ENGINE.phobert_bundle is not None:
        loaded.append("PhoBERT-base-v2")
    return {
        "status": "ok",
        "default_model": "TF-IDF + Logistic Regression",
        "engine": "ClickbaitInferenceEngine (TF-IDF + Logistic Regression mặc định & đối sánh đa mô hình)",
        "models_loaded": loaded,
    }


@api_app.post("/api/predict")
def api_predict_single(req: SinglePredictRequest):
    return ENGINE.predict_single(
        title=req.title,
        lead_paragraph=req.lead_paragraph,
        model_choice=req.model_choice,
        sensitivity=req.sensitivity,
        include_phobert=("PhoBERT" in req.model_choice),
    )


@api_app.post("/api/predict_batch")
def api_predict_batch(req: BatchPredictRequest):
    raw_items = [item.model_dump() for item in req.items]
    results = ENGINE.predict_batch(raw_items, sensitivity=req.sensitivity)
    return {"count": len(results), "results": results}


@api_app.post("/api/analyze_url")
def api_analyze_url(req: UrlExtractRequest):
    try:
        scraped = extract_article_from_url(req.url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    pred = ENGINE.predict_single(
        title=scraped["title"],
        lead_paragraph=scraped["lead_paragraph"],
        model_choice="TF-IDF + Logistic Regression",
        sensitivity=req.sensitivity,
        include_phobert=False,
    )
    pred["scraped_source"] = scraped["source"]
    pred["scraped_url"] = scraped["url"]
    return pred


@api_app.post("/api/feedback")
def api_submit_feedback(req: FeedbackRequest):
    os.makedirs("outputs/results", exist_ok=True)
    feedback_file = "outputs/results/user_feedback.jsonl"
    record = req.model_dump()
    record["timestamp"] = datetime.now().isoformat()
    with open(feedback_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"status": "saved", "message": "Cảm ơn bạn đã đóng góp dữ liệu giúp cải thiện mô hình!"}


@api_app.get("/demo-news", response_class=HTMLResponse)
def serve_demo_news():
    demo_html_path = os.path.join("extension", "demo_news.html")
    if os.path.exists(demo_html_path):
        with open(demo_html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h3>Chưa tìm thấy file extension/demo_news.html</h3>")


@api_app.get("/content.css")
def serve_extension_css():
    css_path = os.path.join("extension", "content.css")
    if os.path.exists(css_path):
        return FileResponse(css_path, media_type="text/css")
    raise HTTPException(status_code=404, detail="Not found")


# Gắn Gradio vào gốc "/" của FastAPI
app = gr.mount_gradio_app(
    api_app,
    gradio_app,
    path="/",
    theme=EDITORIAL_THEME,
    css=CUSTOM_CSS,
    head=HEAD_HTML,
)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print("=" * 80)
    print(f"🚀 KHỞI ĐỘNG HỆ THỐNG DEMO GRADIO & EXTENSION API TẠI: http://127.0.0.1:{port}")
    print(f"📰 Trang Báo Điện Tử Giả Lập để test Extension:      http://127.0.0.1:{port}/demo-news")
    print(f"🔌 Endpoint API cho Chrome Extension:                http://127.0.0.1:{port}/api/predict_batch")
    print("=" * 80)
    uvicorn.run(app, host="127.0.0.1", port=port)
