# Nguồn và phạm vi phân phối

## Dữ liệu

Dai Nguyen Phuoc, Y Nguyen Minh, Bay Vo, Thien Tran Khai (2025). [ViClickbait-2025: A Comprehensive Dataset for Vietnamese Clickbait Detection, v1](https://data.mendeley.com/datasets/3wc46bfcjc/1). Mendeley Data. [DOI 10.17632/3wc46bfcjc.1](https://doi.org/10.17632/3wc46bfcjc.1). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

CSV gốc gồm 3.414 bản ghi và khớp SHA-256 với [bản do tác giả công khai](https://github.com/blanatole/ViClickbait-2025/blob/main/clickbait_dataset_vietnamese.csv). Các CSV trong `data/processed/` là bản phái sinh theo CC BY 4.0. Nhóm đã lọc còn 3.375 bản ghi, chuẩn hóa và tách từ, thêm đặc trưng rồi chia theo cụm tiêu đề trùng hoặc gần trùng. Giữ ghi công, liên kết nguồn và giấy phép, đồng thời nêu thay đổi khi phân phối lại. Kho này chỉ lưu CSV của bộ dữ liệu, gồm tiêu đề, sapo và metadata. Ảnh thu nhỏ và bản sao toàn văn bài báo nằm ngoài phạm vi phân phối.

## PhoBERT

[VinAI Research, PhoBERT-base-v2](https://huggingface.co/vinai/phobert-base-v2) ghi AGPL-3.0 và yêu cầu chấp nhận điều kiện truy cập. Người dùng tải snapshot nguyên bản trực tiếp từ VinAI bằng quyền của mình. Gói của dự án đi kèm đầu phân loại Logistic Regression do nhóm huấn luyện trên đặc trưng do backbone cố định sinh ra, cùng bộ chuẩn hóa và điểm dự đoán. Backbone, mã của VinAI, embedding và thông tin xác thực nằm ngoài gói. [Mã nguồn VinAI](https://github.com/VinAIResearch/PhoBERT) · [Văn bản AGPLv3](https://www.gnu.org/licenses/agpl-3.0.html)

## Tài sản của dự án

Chủ dự án cho phép tải, cài đặt và chạy bản phát hành công khai với mã nguồn và các tài sản do nhóm tạo thuộc quyền phân phối của nhóm. Phạm vi gồm checkpoint, icon Extension, bảng, hình và manifest runtime. Các quyền sử dụng khác tuân theo giấy phép tương ứng hoặc thỏa thuận với chủ sở hữu. Phản hồi, panel và phiếu XAI, hồ sơ có thông tin cá nhân và các gói review nằm ngoài bản phát hành. [Danh sách tệp](release/files.csv)

Ứng dụng liên kết tới Be Vietnam Pro, JetBrains Mono và Newsreader qua Google Fonts. Các phông chữ này giữ giấy phép SIL Open Font License 1.1. Biểu đồ đám mây từ là ảnh raster. Các tệp phông chữ, gồm Arial dùng khi dựng hình trên Windows, nằm ngoài gói runtime. Phụ thuộc được cài từ PyPI theo giấy phép của từng thư viện. [Be Vietnam Pro](https://github.com/google/fonts/blob/main/ofl/bevietnampro/OFL.txt) · [JetBrains Mono](https://github.com/google/fonts/blob/main/ofl/jetbrainsmono/OFL.txt) · [Newsreader](https://github.com/google/fonts/blob/main/ofl/newsreader/OFL.txt) · [Điều khoản phông Windows](https://learn.microsoft.com/en-us/typography/fonts/font-faq)
