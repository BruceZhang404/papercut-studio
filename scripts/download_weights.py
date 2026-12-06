"""下载显著性分割网络权重到 papercut/models/weights/saliency_resunet.pt。

权重约 58 MB，不放进 Git 仓库，而是作为本项目 GitHub Release 的附件发布。
用法：.venv/bin/python scripts/download_weights.py [--url URL] [--out 路径]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "papercut" / "models" / "weights" / "saliency_resunet.pt"
DEFAULT_URL = "https://github.com/BruceZhang404/papercut-studio/releases/download/v1.0.0/saliency_resunet.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="下载显著性分割网络权重")
    parser.add_argument("--url", default=DEFAULT_URL, help="权重下载地址（默认是本项目 GitHub Release 附件）")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="保存路径")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    print(f"下载 {args.url} …")
    try:
        with urllib.request.urlopen(args.url) as resp, open(part, "wb") as f:
            expected = int(resp.headers.get("Content-Length") or 0)
            shutil.copyfileobj(resp, f)
    except Exception as exc:
        part.unlink(missing_ok=True)
        sys.exit(f"下载失败：{exc}")
    size = part.stat().st_size
    if size == 0 or (expected and size != expected):
        part.unlink(missing_ok=True)
        sys.exit(f"下载不完整：得到 {size} 字节，预期 {expected} 字节")
    part.replace(out)
    print(f"已保存到 {out}（{size / 1048576:.1f} MB）")


if __name__ == "__main__":
    main()
