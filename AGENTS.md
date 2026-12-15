# Quy tắc làm việc trong vi_clickbait_model

- Trước và sau mỗi nhiệm vụ, chạy `git status --short --branch --untracked-files=all`. Phân biệt thay đổi đã stage, chưa stage và tệp chưa theo dõi. Kiểm tra thêm tệp bị bỏ qua khi xử lý dữ liệu hoặc chuẩn bị phát hành.
- Chỉ tạo trong dự án mã nguồn, tài nguyên, cấu hình và tài liệu thực sự thuộc dự án. Giữ nguyên đường dẫn các đầu vào runtime và nghiên cứu, kể cả khi Git bỏ qua chúng.
- Lưu báo cáo audit, hồ sơ nghiệm thu, ZIP review, ảnh render, log và thư mục làm việc tạm ở `../vi_clickbait_archive/`, ưu tiên thư mục riêng cho từng nhiệm vụ. Không tạo các tệp này tùy tiện trong cây dự án.
- Nếu một công cụ bắt buộc phải tạo tệp trung gian trong dự án, chỉ dùng `_workspace/` ở gốc và kiểm tra thư mục này đã được Git bỏ qua. Không chuyển dữ liệu riêng hoặc bí mật vào phạm vi phát hành.
- Bảo toàn thay đổi của người dùng và index hiện tại. Không tự động chạy `git add .`, `git add -A` hoặc stage toàn dự án. Khi được yêu cầu stage, chỉ chọn đường dẫn đã duyệt và kiểm tra `git diff --cached`.
