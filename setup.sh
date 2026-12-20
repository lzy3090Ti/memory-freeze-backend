#!/usr/bin/env bash
# 回忆定格 · Memory Freeze Backend 一键部署脚本
# 自动：创建虚拟环境 → 安装依赖 → 拉取 SHARP 模型 → 启动渲染服务 + 控制台
set -euo pipefail

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info(){ echo -e "${GREEN}[回忆定格]${NC} $*"; }
warn(){ echo -e "${YELLOW}[提示]${NC} $*"; }
err(){ echo -e "${RED}[错误]${NC} $*"; exit 1; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_URL="https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"

# 1. 检查 Python
command -v python3 >/dev/null 2>&1 || err "未检测到 python3，请先安装 Python 3.9+"
info "Python: $(python3 -c 'import sys;print(sys.version.split()[0])')"

# 2. 渲染服务环境
info "==> 配置渲染服务环境 (pipeline)…"
cd "$ROOT/pipeline"
if [ ! -d ".venv" ]; then python3 -m venv .venv; fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
info "  依赖安装完成"

# 3. SHARP 推理库
if ! python -c "import sharp" 2>/dev/null; then
  info "==> 拉取 SHARP 推理库 (ml-sharp)…"
  mkdir -p "$ROOT/vendor"
  if [ ! -d "$ROOT/vendor/ml-sharp" ]; then
    git clone --depth 1 https://github.com/apple/ml-sharp.git "$ROOT/vendor/ml-sharp"
  fi
  pip install -q "$ROOT/vendor/ml-sharp"
fi
info "  SHARP 推理库就绪"

# 4. 模型权重
MODEL_PATH="$ROOT/pipeline/models/sharp_2572gikvuh.pt"
if [ ! -f "$MODEL_PATH" ] || [ "$(stat -f%z "$MODEL_PATH" 2>/dev/null || stat -c%s "$MODEL_PATH" 2>/dev/null)" -lt 2000000000 ]; then
  info "==> 下载 SHARP 模型权重（约 2.81 GB，请耐心等待）…"
  mkdir -p "$ROOT/pipeline/models"
  curl -L --fail "$MODEL_URL" -o "$MODEL_PATH"
fi
info "  模型权重就绪"

# 5. 控制台环境
info "==> 配置控制台环境 (memory-console)…"
cd "$ROOT/memory-console"
if [ ! -d ".venv" ]; then python3 -m venv .venv; fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
info "  控制台依赖安装完成"

# 6. 启动提示
warn ""
warn "安装完成！请分别启动两个服务："
warn "  渲染服务：  cd pipeline && ./start.sh        # http://<局域网IP>:8000"
warn "  控制台：    cd memory-console && ./start.sh  # http://127.0.0.1:8001"
warn ""
info "完成。浏览器打开 http://127.0.0.1:8001 开始生成 3D 场景。"
