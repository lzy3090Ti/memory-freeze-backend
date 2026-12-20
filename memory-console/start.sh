#!/usr/bin/env bash
# 启动「回忆定格 · 渲染控制台」
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
HOST="${CONSOLE_HOST:-127.0.0.1}"
PORT="${CONSOLE_PORT:-8001}"

# 首次运行自动创建虚拟环境并安装依赖
if [ ! -d ".venv" ]; then
  echo ">> 首次运行，创建虚拟环境并安装依赖…"
  "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if ! python -c "import fastapi, uvicorn, httpx" 2>/dev/null; then
  echo ">> 安装依赖…"
  pip install -q -r requirements.txt
fi

echo ">> 渲染控制台启动： http://${HOST}:${PORT}"
echo ">> 渲染服务地址： ${RENDER_BASE:-http://127.0.0.1:8000}"
exec python console.py
