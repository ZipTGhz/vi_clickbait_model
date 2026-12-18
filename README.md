# Phát hiện tiêu đề giật tít tiếng Việt

Web App và tiện ích Chrome/Edge phân tích tiêu đề tiếng Việt cùng sapo nếu có. Ứng dụng đánh giá cách đặt tiêu đề, không xác minh nội dung bài báo.

## Năm mô hình

- Logistic Regression mặc định, có giải thích theo đặc trưng.
- Linear SVM với TF-IDF.
- BiLSTM.
- TextCNN.
- PhoBERT-base-v2 với đầu phân loại Logistic Regression.

## Cài đặt và chạy Web App

Dùng Python 3.12.10. Ví dụ trên Windows:

```powershell
git clone https://github.com/ZipTGhz/vi_clickbait_model.git
cd vi_clickbait_model
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Lần đầu dùng PhoBERT, chấp nhận điều kiện tại trang VinAI. Khi thiếu cache, ứng dụng tải backbone và yêu cầu xác thực Hugging Face nếu cần. [PhoBERT-base-v2](https://huggingface.co/vinai/phobert-base-v2)

Mở [Web App](http://127.0.0.1:7860/), chọn mô hình và nhập tiêu đề để phân tích.

## Extension

Giữ Web App đang chạy. Mở `chrome://extensions/` hoặc `edge://extensions/`, bật **Developer mode**, chọn **Load unpacked** và trỏ tới thư mục `extension/`. Thử trên [trang báo mẫu](http://127.0.0.1:7860/demo-news).

## Kết quả chính

Trên 506 bài kiểm thử đã khóa, Logistic Regression đạt Macro-F1 **0,7825** khi có sapo và **0,7653** khi che sapo trên cùng các bài. [Kết quả chi tiết](FINAL_TEST_METRICS.json)

## Ghi công

Dữ liệu ViClickbait-2025 của Dai Nguyen Phuoc, Y Nguyen Minh, Bay Vo và Thien Tran Khai theo CC BY 4.0. Backbone PhoBERT-base-v2 của VinAI Research theo AGPL-3.0. [Nguồn và quyền sử dụng](NOTICE.md)
