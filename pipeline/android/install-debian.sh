#!/bin/bash
set -euo pipefail
cd /opt/spatial
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends python3-venv python3-torch python3-torchvision python3-numpy python3-scipy python3-opencv python3-pil python3-yaml ca-certificates curl
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --disable-pip-version-check --prefer-binary fastapi uvicorn python-multipart plyfile 'timm==1.0.31'
PYTHONPATH="$PWD/apple" .venv/bin/python - <<'PY'
import torch, cv2, scipy, timm, fastapi, uvicorn, multipart, plyfile
from sharp.models import PredictorParams, create_predictor
from sharp.utils.gaussians import save_ply
with torch.device("meta"):
    create_predictor(PredictorParams())
print("ARM 推理依赖可用", torch.__version__, timm.__version__)
PY
mkdir -p models
target=models/sharp_2572gikvuh.pt
sha=94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d
if ! printf '%s  %s\n' "$sha" "$target" | sha256sum --check --status; then
    echo "下载 Apple SHARP 权重（2.81 GB，可续传）"
    curl -fL --retry 4 -C - https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt -o "$target.part"
    if ! printf '%s  %s\n' "$sha" "$target.part" | sha256sum --check --status; then
        mv "$target.part" "$target.invalid"
        echo "模型校验失败，请重新运行安装脚本。" >&2
        exit 1
    fi
    mv "$target.part" "$target"
fi
