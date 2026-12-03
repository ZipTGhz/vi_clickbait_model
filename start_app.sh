#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

echo "====================================================================="
echo " ĐANG KHỞI ĐỘNG VN ANTI-CLICKBAIT AI SERVER (LINUX / MACOS)..."
echo "====================================================================="

PORT="${PORT:-7860}"

if [ ! -f "venv/bin/activate" ]; then
    echo "[THÔNG BÁO] Chưa tìm thấy môi trường ảo venv hợp lệ (venv/bin/activate), đang khởi tạo..."
    python3 -m venv venv
    source venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

echo "Đang khởi chạy app.py tại http://127.0.0.1:${PORT} ..."
python3 app.py
