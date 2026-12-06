#!/usr/bin/env bash
# 一键启动剪纸工坊：首次运行会自动创建虚拟环境并安装依赖。
# 用法：./run.sh [--port 8000]
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "首次运行：创建虚拟环境并安装依赖（需要几分钟）…"
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi

if [ ! -f papercut/models/weights/saliency_resunet.pt ]; then
  echo "提示：分割网络权重未下载，照片抠图不可用。运行 .venv/bin/python scripts/download_weights.py 获取（58 MB）。"
fi

echo "剪纸工坊： http://127.0.0.1:${PORT:-8000}"
exec .venv/bin/python app.py "$@"
