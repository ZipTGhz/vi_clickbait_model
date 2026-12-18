# Nguồn và phạm vi phân phối

## Dữ liệu

Dai Nguyen Phuoc, Y Nguyen Minh, Bay Vo, Thien Tran Khai (2025). [ViClickbait-2025: A Comprehensive Dataset for Vietnamese Clickbait Detection, v1](https://data.mendeley.com/datasets/3wc46bfcjc/1). Mendeley Data. [DOI 10.17632/3wc46bfcjc.1](https://doi.org/10.17632/3wc46bfcjc.1). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Nguồn công bố 3.414 tiêu đề. Đồ án lọc, chuẩn hóa tiếng Việt, tách từ, tạo đặc trưng và chia 3.375 bài theo cụm tiêu đề trùng hoặc gần trùng. Khi chia sẻ dữ liệu theo giấy phép này, giữ ghi công, liên kết nguồn và giấy phép, nêu thay đổi và giữ các thông báo áp dụng của nguồn. Chưa đối chiếu trực tiếp byte tệp tải từ nhà cung cấp với bản cục bộ. Kiểm tra riêng quyền đối với trích đoạn, ảnh, bản sao trang báo và dữ liệu cá nhân.

Gói runtime công bố các mô hình đã huấn luyện và kết quả phân tích do nhóm tạo từ quá trình xử lý trên. Người cần bộ dữ liệu gốc có thể lấy từ Mendeley Data theo giấy phép CC BY 4.0. Bộ dữ liệu, bản chia thử nghiệm và văn bản bài báo nằm ngoài gói runtime.

## PhoBERT

[VinAI Research, PhoBERT-base-v2](https://huggingface.co/vinai/phobert-base-v2) ghi AGPL-3.0 và yêu cầu chấp nhận điều kiện truy cập. Người dùng tải snapshot nguyên bản trực tiếp từ VinAI bằng quyền của mình. Gói của dự án đi kèm đầu phân loại Logistic Regression do nhóm huấn luyện trên đặc trưng do backbone cố định sinh ra, cùng bộ chuẩn hóa và điểm dự đoán. Backbone, mã của VinAI, embedding và thông tin xác thực nằm ngoài gói. [Mã nguồn VinAI](https://github.com/VinAIResearch/PhoBERT) · [Văn bản AGPLv3](https://www.gnu.org/licenses/agpl-3.0.html)

## Tài sản của dự án

Chủ dự án cho phép tải, cài đặt và chạy bản phát hành công khai với mã nguồn và các tài sản do nhóm tạo thuộc quyền phân phối của nhóm. Phạm vi gồm checkpoint, icon Extension, bảng, hình và manifest runtime. Các quyền sử dụng khác tuân theo giấy phép tương ứng hoặc thỏa thuận với chủ sở hữu. Phản hồi, panel và phiếu XAI, hồ sơ có thông tin cá nhân và các gói review nằm ngoài bản phát hành. [Danh sách tệp](release/files.csv)

Ứng dụng liên kết tới Be Vietnam Pro, JetBrains Mono và Newsreader qua Google Fonts. Các phông chữ này giữ giấy phép SIL Open Font License 1.1. Biểu đồ đám mây từ là ảnh raster. Các tệp phông chữ, gồm Arial dùng khi dựng hình trên Windows, nằm ngoài gói runtime. Phụ thuộc được cài từ PyPI theo giấy phép của từng thư viện. [Be Vietnam Pro](https://github.com/google/fonts/blob/main/ofl/bevietnampro/OFL.txt) · [JetBrains Mono](https://github.com/google/fonts/blob/main/ofl/jetbrainsmono/OFL.txt) · [Newsreader](https://github.com/google/fonts/blob/main/ofl/newsreader/OFL.txt) · [Điều khoản phông Windows](https://learn.microsoft.com/en-us/typography/fonts/font-faq)
