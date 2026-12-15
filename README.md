# Phát hiện tiêu đề giật tít tiếng Việt

Web App Gradio và tiện ích Chrome/Edge Manifest V3 dùng chung API FastAPI trên máy người dùng. Mô hình đánh giá **cách đặt tiêu đề** dựa trên tiêu đề và sapo nếu có. Điểm phân loại chưa hiệu chỉnh dùng để so với ngưỡng cảnh báo. Việc xác minh nội dung bài báo cần thực hiện riêng.

## Chuẩn bị bản chạy

Làm việc tại gốc dự án. [Danh sách tệp](release/files.csv) tách hai phạm vi. `runtime` phục vụ cả năm mô hình, Web, Extension và tab nghiên cứu. Thêm `research` để kiểm thử và đối chiếu dữ liệu đã khóa. Cột `distribution` quy định cách nhận tệp theo kế hoạch phát hành.

| Nhóm | Cách sử dụng |
|---|---|
| `git` | Mã, cấu hình và tài liệu dự kiến theo dõi sau khi chủ sở hữu cho phép công bố. |
| `review` | Manifest, bảng số liệu và hình cần duyệt quyền, nội dung và metadata trước khi đưa vào Git. Nếu chưa công bố, nhận riêng đúng đường dẫn. |
| `local` | Nhận từ chủ dự án qua kênh được phép, giữ ngoài bản Git công khai. |

**Chỉ có mã nguồn thì chưa chạy đủ sản phẩm.** Cần cả ba nhóm của phạm vi chọn. Giữ nguyên đường dẫn và byte của gói LR trong `artifacts/phase3b/`, các checkpoint dưới `outputs/results/`, icon trong `extension/icons/`, bảng và hình đã lưu. Nhận danh sách SHA-256 từ nguồn tin cậy độc lập trước khi nạp joblib hoặc PT. Backbone PhoBERT được chuẩn bị riêng ở bước tiếp theo. Xem [nguồn và quyền phân phối](NOTICE.md).

### Cài đặt

Môi trường tham chiếu là Windows x64, CPython **3.12.10**, pip 25.0.1. Tạo venv mới chỉ khi chưa có môi trường phù hợp. `requirements.txt` khóa phụ thuộc trực tiếp và áp dụng ràng buộc phiên bản từ `requirements-lock.txt`. Để lấy toàn bộ phiên bản đã kiểm kê, kể cả công cụ phụ trợ, dùng cả hai như bên dưới.

```powershell
py -3.12 -V
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-lock.txt
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -B release/verify.py
```

Trong các lệnh tiếp theo, `python` là trình thông dịch của venv. Có thể dùng trực tiếp `.\venv\Scripts\python.exe` hoặc kích hoạt bằng `.\venv\Scripts\Activate.ps1`. Nếu gặp `Unable to create process`, kiểm tra `venv/pyvenv.cfg`, quyền chạy Python gốc và `venv\Scripts\python.exe -V` trong terminal được cấp quyền. Không sao chép venv hoặc dùng Python khác ghép với site-packages cũ. Gói LR kiểm tra chính xác scikit-learn, NumPy, SciPy, pandas, PyVi và joblib.

Linux/macOS có thể thử `python3.12 -m venv venv`, `source venv/bin/activate`, `python -m pip install -r requirements.txt`, `python -m pip check` và `python -B release/verify.py`. Khả năng cài mới và các nền tảng này chưa được nghiệm thu. Notebook có dùng IPython ngoài môi trường đã khóa.

### Tải PhoBERT một lần

1. Đọc [điều kiện truy cập của VinAI](https://huggingface.co/vinai/phobert-base-v2), đăng nhập và hoàn tất thủ tục của nhà cung cấp. Nếu cần xác thực, dùng `hf auth login` trong venv và nhập token đọc tại lời nhắc riêng. Giữ cache Hugging Face ngoài repo. Nếu đặt `HF_HUB_CACHE`, dùng cùng giá trị khi tải, kiểm và chạy.
2. Khi có quyền và kết nối mạng, chạy `python -B -m src.phobert_assets --download`. Tắt chế độ offline của Hub trong phiên tải. Lệnh chỉ yêu cầu năm tệp của revision `86cd7fd4c148980922ac11a2cf5e257f2ba639e1` và kiểm kích thước, SHA-256.
3. Kiểm lại offline bằng `python -B -m src.phobert_assets`. Cần thấy `OK` cho cả năm tệp gồm `config.json`, `tokenizer.json`, `vocab.txt`, `bpe.codes` và `pytorch_model.bin` (540.322.347 byte). Nếu sai hash, dừng và lấy lại vào cache riêng mới từ nguồn đã duyệt. Không sửa hash để bỏ qua lỗi.

Suy diễn và trích xuất đặc trưng chỉ nạp revision cục bộ đã kiểm tra. Không cần chép cache từ máy phát triển. Đầu phân loại `outputs/results/phobert_best_checkpoint/phobert_head.joblib` cũng cần có. Tệp NPZ điểm nhúng cũ không thay thế backbone cho bài mới.

## Khởi động và dùng thử

Chạy `python app.py` hoặc `start_app.bat` trên Windows, `bash start_app.sh` trên hệ tương thích đã cài venv. Giữ địa chỉ mặc định [127.0.0.1:7860](http://127.0.0.1:7860/) để tiện ích kết nối. Dừng bằng Ctrl+C tại terminal chạy ứng dụng. Kiểm tra [health](http://127.0.0.1:7860/api/health) để xem `default_model_id`, `models`, phiên bản, ngưỡng và trạng thái. LR mặc định nạp lúc khởi động. Bốn mô hình còn lại nạp khi chọn lần đầu. `not_loaded` chưa đảm bảo checkpoint sẽ nạp thành công.

- **Phân tích bài báo & XAI** — Nhập tiêu đề và sapo tùy chọn hoặc chọn **Nạp bài mẫu**, chọn mô hình rồi nhấn **Phân tích bài báo**. **Trích xuất URL** cần mạng tới trang báo. Có thể bật **Tùy chỉnh hai ngưỡng** từ 20% đến 90% và khôi phục mặc định.
- **Kết quả nghiên cứu** — So sánh các mô hình trên cùng đầu vào. Xem riêng Test đã khóa, ngưỡng Validation, bảy ảnh EDA và nghiên cứu, ba bảng thực nghiệm chi tiết và 8 dòng kết quả lịch sử. Thiếu tệp có thể khiến hình hoặc bảng không xuất hiện dù health vẫn báo OK.
- **Extension** — Mở `chrome://extensions/` hoặc `edge://extensions/`, bật Developer mode, chọn Load unpacked rồi chọn thư mục `extension/`. Tải lại [báo mẫu](http://127.0.0.1:7860/demo-news) hoặc trang được khai báo trong `extension/manifest.json`. Trong **Tổng quan**, chọn mô hình, kiểm tra nhãn cạnh tiêu đề và mở phần giải thích. Ngưỡng tùy chỉnh được lưu riêng theo mô hình. Làm mờ tắt mặc định. Có thể tắt cảnh báo để phục hồi hiển thị.

Service worker `verified-worker.js` dùng backend cục bộ. Mất kết nối hoặc thiếu mô hình thì tiện ích báo chưa phân loại, không tự chuyển mô hình. `model_weights.json` là đối chứng JavaScript lịch sử. Trang demo có thể tải phông chữ ngoài. URL, nội dung bài và phản hồi có thể nhạy cảm. Không đưa `outputs/results/user_feedback.jsonl` lên Git.

## Năm cấu hình và ngưỡng Balanced

| ID | Cấu hình | Có sapo | Thiếu sapo |
|---|---|---:|---:|
| `logistic-regression` | Logistic Regression mặc định, có XAI | 0,40 | 0,53 |
| `linear-svm` | TF-IDF và Linear SVM | 0,29 | 0,39 |
| `bilstm` | BiLSTM | 0,47 | 0,73 |
| `textcnn` | TextCNN | 0,37 | 0,67 |
| `phobert-base-v2` | Trích xuất biểu diễn từ PhoBERT giữ nguyên tham số, phân loại bằng LR | 0,51 | 0,58 |

Khi nâng cấp, dùng đồng bộ metadata mới, production.joblib và dl_features.joblib. Gói dl_features chỉ chứa từ vựng và bộ chuẩn hóa dùng chung cho BiLSTM và TextCNN. Logistic Regression dùng phiên bản logistic-regression-v1, tiền xử lý vi-v2. Bốn mô hình còn lại giữ cách tiền xử lý vi-v1. Tiện ích chuyển cấu hình của Logistic Regression sang ID mới, giữ ngưỡng riêng và đặt lại lựa chọn đã ngừng hỗ trợ về mô hình mặc định. API chấp nhận tên và ID cũ của Logistic Regression. Yêu cầu chỉ định mô hình đã ngừng hỗ trợ trả HTTP 422 để người gọi lựa chọn lại.

Cảnh báo khi điểm chưa làm tròn ≥ ngưỡng của chế độ sau tiền xử lý. Balanced giới hạn 70 cảnh báo nhầm trên 348 bài non-clickbait của Validation. LR mặc định đọc metadata của gói LR, bốn cấu hình phụ đọc [registry](src/model_thresholds.json). Thay ngưỡng giữ nguyên điểm và đóng góp.

**XAI chỉ dành cho Logistic Regression.** Mô hình ghép TF-IDF tiêu đề kèm sapo, TF-IDF riêng cho tiêu đề và 12 đặc trưng thủ công, tổng cộng 15.242 chiều. Mỗi cột đóng góp giá trị đặc trưng nhân hệ số. Cộng tất cả đóng góp với hệ số chặn để tái dựng logit. Giao diện hiển thị các đóng góp nổi bật theo hai dấu. Đây là giải thích cục bộ, không suy ra quan hệ nhân quả.

### API cục bộ

Ví dụ PowerShell sau khi khởi động server

```powershell
$body = @{ title = "Cầu mới mở cửa ngày mai"; model_choice = "logistic-regression" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:7860/api/predict -ContentType 'application/json; charset=utf-8' -Body $body
```

Các POST `/api/predict`, `/api/predict_batch` (1–100 phần tử `items` có `id`) và `/api/analyze_url` nhận `model_choice`, có thể gửi `"thresholds":{"full":0.45,"masked":0.60}`. Bỏ trống hoặc dùng `null` cho từng chế độ để dùng mặc định. Client cũ có thể dùng riêng `sensitivity` cho cả hai. Không gửi đồng thời hai chính sách.

Đọc `model_id`, `effective_model`, `preprocessing_version`, `score`, `effective_threshold`, `threshold_source` và `is_clickbait`. Khi thiếu ngưỡng đã xác minh, ngưỡng, nhãn và quyết định là `null`. Các trường cũ `declickbait_title=""` và `rewrite_method="heuristic"` chỉ giữ để tương thích. Sản phẩm đã bỏ gợi ý viết lại. POST `/api/feedback` ghi phản hồi cục bộ.

## Đối chiếu và tái lập thực nghiệm

Dùng bộ `research` cùng `runtime`. Chạy từ gốc, với Node 26.13.0 cho kiểm thử JavaScript.

```text
python -B release/verify.py --research
python -B -m unittest discover -s tests -v
node --test tests/*.mjs
python -B run_pipeline.py --help
```

- Tách theo cụm tiêu đề trùng hoặc gần trùng. Train 2.364, Validation 505, Test 506. So `FINAL_MODEL_LOCK.json`, `FINAL_TEST_PREDICTIONS.csv` và `FINAL_TEST_METRICS.json`. Test từng được quan sát, dùng mô tả kết quả đã khóa. Macro-F1 của Logistic Regression là 0,7825 có sapo và 0,7653 khi che sapo trên cùng các ID.
- Đối chiếu 5.050 điểm và 10 ngưỡng Balanced trong `experiments/runs/multi-model-threshold-20261214/results/`. Trong kho lưu trữ riêng, dùng bộ hồ sơ nghiên cứu gốc cho CV, paired bootstrap và LOSO theo V7.1. Các bảng thống kê lịch sử có sai khác đã biết. Một số script lịch sử cần ref Git và bản lưu riêng.
- Khi được phép thực hiện **thí nghiệm mới** trên bản làm việc riêng, `python run_pipeline.py` huấn luyện trên split cố định, chọn bằng Validation và dừng sau khi khóa. `--final` thực hiện lượt mới gồm cả chấm Test, `--statistics` cần đi cùng `--final`. Mỗi lượt ghi dưới `experiments/runs/<id>/`. Pipeline này không tái tạo nguyên trạng mọi giai đoạn của báo cáo V7.1. Cài đặt và dùng ứng dụng không cần chạy huấn luyện.
- **Human Evaluation XAI** đã hoàn tất trên 50 bài với hai người chấm độc lập. Xem mục 4.7 của báo cáo V8. Panel, hai phiếu và script tổng hợp được lưu riêng ngoài repo. Khi đối chiếu, dùng `aggregate_xai.py` trong bộ hồ sơ đã nghiệm thu cho hai tiêu chí `xai_keyword_relevance` và `explanation_usefulness`. Giữ nguyên các phiếu và tập mẫu.

### Tra cứu mã kiểm thử và nghiên cứu

Trong `tests/`, các tệp bắt đầu bằng `test_` được đặt theo hành vi kiểm tra. Ví dụ, chạy riêng `python -B -m unittest tests.test_api_session` hoặc `node --test tests/test_extension_backend.mjs`. Trang tin mẫu cho kiểm thử trình duyệt nằm ở `tests/fixtures/news_articles.html`.

| Mục đích | Mô-đun trong `experiments/` |
|---|---|
| So sánh kích thước từ vựng TF-IDF | [`tfidf_vocab_sweep`](experiments/tfidf_vocab_sweep.py), [`tfidf_vocab_analysis`](experiments/tfidf_vocab_analysis.py), [`tfidf_vocab_charts`](experiments/tfidf_vocab_charts.py) |
| Đánh giá khi loại từng nhóm đặc trưng | [`feature_ablation`](experiments/feature_ablation.py), [`feature_ablation_analysis`](experiments/feature_ablation_analysis.py), [`feature_ablation_stability`](experiments/feature_ablation_stability.py), [`feature_ablation_charts`](experiments/feature_ablation_charts.py) |
| So sánh tiền xử lý và ngưỡng của LR | [`lr_preprocessing_comparison`](experiments/lr_preprocessing_comparison.py) |
| Đóng gói và kiểm tra LR | [`package_lr_bundle`](experiments/package_lr_bundle.py) |
| Đo thời gian chạy và đối chiếu dự đoán | [`lr_runtime_benchmark`](experiments/lr_runtime_benchmark.py) |
| Đối chiếu ngưỡng của năm mô hình | [`multi_model_threshold`](experiments/multi_model_threshold.py) |

Xem tham số bằng `python -B -m experiments.tfidf_vocab_sweep --help`. Các mô-đun tạo kết quả có thể huấn luyện hoặc ghi tệp và cần giao thức cùng dữ liệu riêng. Giữ nguyên ID lượt chạy trong `experiments/runs/` và tên thư mục artifact để đọc đúng bằng chứng đã khóa.
