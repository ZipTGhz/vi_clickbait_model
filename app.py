"""
Ứng dụng Web Demo Gradio & Backend API cho Hệ thống Phát hiện Clickbait Tiếng Việt.
Chạy đồng thời trên cùng một cổng (mặc định http://127.0.0.1:7860):
1. Giao diện Gradio (Phục vụ thuyết trình, kiểm thử đa mô hình, XAI Highlight, xem báo cáo EDA & Benchmark).
2. REST API (FastAPI + CORS) phục vụ trực tiếp cho Chrome Extension (Tầng 1 Quét trang báo, Tầng 2 Trợ lý đọc bài, Tầng 3 Popup).
3. Trang báo điện tử giả lập (/demo-news) để kiểm thử trực quan Chrome Extension ngay lập tức.
"""

import os
import sys
import json
from datetime import datetime
from uuid import uuid4
from zipfile import BadZipFile

import gradio as gr
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from pydantic import BaseModel, Field

sys.stdout.reconfigure(encoding="utf-8")

if __name__ == "__main__":
    from release.install import ensure_runtime
    from src.phobert_assets import ensure_available

    try:
        ensure_runtime()
        ensure_available()
    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
        sys.exit(f"[SERVER] Không thể chuẩn bị tài nguyên: {exc}")

from src.inference import ClickbaitInferenceEngine, extract_article_from_url
from src.api_inputs import SinglePredictRequest, BatchPredictRequest, UrlExtractRequest
from src.lr_bundle import LR_NAME, InvalidInput, ModelUnavailable
from src.web_ui import CSS, HEAD_HTML, THEME, build_web_ui


print("[SERVER] Đang khởi tạo ClickbaitInferenceEngine...")
ENGINE = ClickbaitInferenceEngine()
BACKEND_INSTANCE = uuid4().hex
print("[SERVER] Đã nạp LR local.")


DEMO_EXAMPLES = [
    [
        "Hé lộ danh tính người đàn ông bí ẩn xuất hiện cùng nữ diễn viên lúc nửa đêm khiến MXH xôn xao!",
        "Tối 25/10, đoàn làm phim xác nhận người đi cùng nữ diễn viên tại sân bay Tân Sơn Nhất là trợ lý sản xuất hỗ trợ lịch trình quay quảng cáo.",
        "Logistic Regression",
        None,
    ],
    [
        "Bất ngờ với thứ quả mọc dại đầy ở quê Việt Nam nhưng được bán giá tiền triệu tại nước ngoài, biết công dụng ai cũng ngỡ ngàng",
        "Quả tầm bóp (hay còn gọi là thù lù) từng mọc hoang ở nhiều vùng nông thôn Việt Nam hiện được xuất khẩu sang thị trường Nhật Bản và châu Âu nhờ giàu vitamin C.",
        "Logistic Regression",
        None,
    ],
    [
        "Cảng hàng không Vinh tạm dừng khai thác từ ngày 1/7 để nâng cấp đường băng",
        "Nghệ AnCảng hàng không quốc tế Vinh sẽ đóng cửa tạm thời trong 6 tháng nhằm sửa chữa đường cất hạ cánh và mở rộng sân đỗ tàu bay theo quy hoạch của Bộ Giao thông Vận tải.",
        "Logistic Regression",
        None,
    ],
    [
        "Ngân hàng Nhà nước giữ nguyên lãi suất điều hành nhằm ổn định thị trường tiền tệ quý IV - Báo Điện tử Chính phủ",
        "TTO - Ngày 26/10, Ngân hàng Nhà nước Việt Nam công bố báo cáo điều hành chính sách tiền tệ, tiếp tục duy trì mặt bằng lãi suất hỗ trợ doanh nghiệp phục hồi sản xuất.",
        "Logistic Regression",
        None,
    ],
    [
        "Chỉ vì một thói quen vào buổi sáng mà 90% người Việt mắc phải, người đàn ông 35 tuổi nhận cái kết đắng!",
        "Các bác sĩ Bệnh viện Bạch Mai vừa tiếp nhận một bệnh nhân nam 35 tuổi nhập viện do viêm loét dạ dày cấp tính vì thường xuyên bỏ bữa sáng và uống cà phê đặc khi bụng đói.",
        "Logistic Regression",
        None,
    ],
]


gradio_app = build_web_ui(ENGINE, lambda url: extract_article_from_url(url), DEMO_EXAMPLES)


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


@api_app.exception_handler(InvalidInput)
async def invalid_prediction_input(request, exc):
    return JSONResponse(status_code=422,content={"detail":str(exc)})


@api_app.exception_handler(ModelUnavailable)
async def unavailable_prediction_model(request, exc):
    return JSONResponse(status_code=503,content={
        "detail":str(exc),"requested_model":exc.requested_model,"effective_model":None,
        "model_version":None,"fallback_reason":None,"unavailable_reason":exc.reason,
    })


class FeedbackRequest(BaseModel):
    url: str = Field("", max_length=2048)
    title: str = Field(..., max_length=500)
    lead_paragraph: str = Field("", max_length=2000)
    predicted_label: str = Field(..., max_length=64)
    user_suggested_label: str = Field(..., max_length=64)
    comment: str = Field("", max_length=1000)


@api_app.get("/api/health")
def api_health():
    models = ENGINE.model_catalog()
    return {"status":"ok","default_model":LR_NAME,"model_version":ENGINE.metadata["model_version"],
            "default_model_id":models[0]["id"],"models":models,
            "preprocessing_version":ENGINE.metadata["preprocessing"],
            "models_loaded":[model["name"] for model in models if model["status"] == "loaded"],
            "threshold_policy":ENGINE.metadata["threshold_policy"],"model_load_ms":ENGINE.model_load_ms,
            "dual_custom_thresholds":True,
            "backend_instance":BACKEND_INSTANCE}


@api_app.post("/api/predict")
def api_predict_single(req: SinglePredictRequest):
    prediction = ENGINE.predict_single(
        title=req.title,
        lead_paragraph=req.lead_paragraph,
        model_choice=req.model_choice,
        sensitivity=req.sensitivity,
        thresholds=req.overrides(),
    )
    return {**prediction,"backend_instance":BACKEND_INSTANCE}


@api_app.post("/api/predict_batch")
def api_predict_batch(req: BatchPredictRequest):
    raw_items = [item.model_dump() for item in req.items]
    results = ENGINE.predict_batch(raw_items, sensitivity=req.sensitivity, model_choice=req.model_choice,
                                   thresholds=req.overrides())
    return {"count": len(results), "results": results, "backend_instance": BACKEND_INSTANCE}


@api_app.post("/api/analyze_url")
def api_analyze_url(req: UrlExtractRequest):
    try:
        scraped = extract_article_from_url(req.url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    pred = ENGINE.predict_single(
        title=scraped["title"],
        lead_paragraph=scraped["lead_paragraph"],
        model_choice=req.model_choice,
        sensitivity=req.sensitivity,
        thresholds=req.overrides(),
        include_phobert=False,
    )
    pred["scraped_source"] = scraped["source"]
    pred["scraped_url"] = scraped["url"]
    pred["backend_instance"] = BACKEND_INSTANCE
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

@api_app.get("/demo-assets/{asset}")
def serve_demo_asset(asset: str):
    media_types = {
        "contract.js": "text/javascript", "presentation.js": "text/javascript",
        "demo.js": "text/javascript", "presentation.css": "text/css",
    }
    if asset not in media_types:
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(os.path.join("extension", asset), media_type=media_types[asset])


app = gr.mount_gradio_app(
    api_app,
    gradio_app,
    path="/",
    theme=THEME,
    css=CSS,
    head=HEAD_HTML,
    footer_links=["api"],
    run_history=False,
)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print("=" * 80)
    print(f"🚀 KHỞI ĐỘNG HỆ THỐNG DEMO GRADIO & EXTENSION API TẠI: http://127.0.0.1:{port}")
    print(f"📰 Trang Báo Điện Tử Giả Lập để test Extension:      http://127.0.0.1:{port}/demo-news")
    print(f"🔌 Endpoint API cho Chrome Extension:                http://127.0.0.1:{port}/api/predict_batch")
    print("=" * 80)
    uvicorn.run(app, host="127.0.0.1", port=port)
