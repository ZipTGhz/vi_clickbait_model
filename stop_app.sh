#!/usr/bin/env bash

PORT="${PORT:-7860}"

echo "====================================================================="
echo " ĐANG DỪNG TIẾN TRÌNH SERVER TRÊN CỔNG ${PORT} (LINUX / MACOS)..."
echo "====================================================================="

PIDS=""
if command -v lsof >/dev/null 2>&1; then
    PIDS=$(lsof -tiTCP:"${PORT}" -sTCP:LISTEN 2>/dev/null || true)
elif command -v ss >/dev/null 2>&1; then
    PIDS=$(ss -lptn "sport = :${PORT}" 2>/dev/null | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | sort -u)
elif command -v fuser >/dev/null 2>&1; then
    PIDS=$(fuser "${PORT}/tcp" 2>/dev/null || true)
fi

if [ -n "$PIDS" ]; then
    echo "Đang gửi tín hiệu dừng tới PID: $PIDS ..."
    kill -TERM $PIDS >/dev/null 2>&1 || true
    sleep 1
    for pid in $PIDS; do
        if kill -0 "$pid" >/dev/null 2>&1; then
            kill -KILL "$pid" >/dev/null 2>&1 || true
        fi
    done
    echo "[XONG] Đã dừng tiến trình server trên cổng ${PORT}."
else
    echo "[THÔNG BÁO] Không tìm thấy tiến trình server đang lắng nghe trên cổng ${PORT}."
fi
