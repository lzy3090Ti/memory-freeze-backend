#!/usr/bin/env bash
# 「回忆定格 · 渲染控制台」一键安装脚本
# 用法：curl -fsSL <raw-url>/install.sh | bash
set -euo pipefail

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info(){ echo -e "${GREEN}[回忆定格]${NC} $*"; }
warn(){ echo -e "${YELLOW}[提示]${NC} $*"; }
err(){ echo -e "${RED}[错误]${NC} $*"; exit 1; }

# 1. 定位仓库根目录（install.sh 位于 memory-console/ 下）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
CONSOLE_DIR="$SCRIPT_DIR"

info "仓库根目录：$REPO_ROOT"
info "控制台目录：$CONSOLE_DIR"

# 2. 检查 Python
command -v python3 >/dev/null 2>&1 || err "未检测到 python3，请先安装 Python 3.9+"
PY_VER="$(python3 -c 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
info "Python 版本：$PY_VER"

# 3. 创建虚拟环境并安装依赖
cd "$CONSOLE_DIR"
if [ ! -d ".venv" ]; then
  info "创建虚拟环境…"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
info "安装控制台依赖…"
pip install -q --upgrade pip
pip install -q -r requirements.txt

# 4. 提示渲染服务
warn "渲染控制台默认连接 http://127.0.0.1:8000"
warn "请确保「回忆定格」渲染服务（pipeline/server.py）已在该地址运行"
warn "如需连接其他地址：export RENDER_BASE=http://<ip>:<port> 后重启"

# 5. 启动
info "安装完成！启动渲染控制台： http://127.0.0.1:8001"
exec python console.py
