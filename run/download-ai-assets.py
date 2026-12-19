#!/usr/bin/env python3
"""Download the optional deep-learning subject-segmentation weights (~42 MB).

    python3 download-ai-assets.py            # download to run/models/torch_cache/
    python3 download-ai-assets.py --check    # only verify what is already cached

The main generation weights (Z-Image-Turbo Q4_0, Qwen3-4B, ae.safetensors) are
part of the existing JianChun runtime and are NOT downloaded here.  Only the
segmentation checkpoint for the optional "去除背景" feature is fetched:
torchvision DeepLabV3-MobileNetV3-Large trained on COCO/VOC (official URL).
The pipeline degrades gracefully (keeps the original photo, adds a warning)
when this file is missing.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE / "models" / "torch_cache"
URL = "https://download.pytorch.org/models/deeplabv3_mobilenet_v3_large-fc3c493d.pth"
FILENAME = "deeplabv3_mobilenet_v3_large-fc3c493d.pth"
SIZE = 44356159
SHA256 = "fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="下载可选的深度主体分割模型（约 42 MB）")
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="缓存目录（默认 run/models/torch_cache）")
    ap.add_argument("--url", default=os.environ.get("PAPERCUT_SEG_URL", URL))
    ap.add_argument("--check", action="store_true", help="只检查文件是否已存在且完整")
    args = ap.parse_args()
    dest_dir = Path(args.dir)
    dest = dest_dir / FILENAME
    if dest.is_file() and dest.stat().st_size == SIZE and sha256_of(dest) == SHA256:
        print("✓ 分割模型已就绪：%s (%d bytes)" % (dest, SIZE))
        return 0
    if args.check:
        print("✗ 未找到完整的分割模型：%s（运行 python3 download-ai-assets.py 下载）" % dest)
        return 1
    dest_dir.mkdir(parents=True, exist_ok=True)
    part = dest_dir / (FILENAME + ".part")
    # resume a previous interrupted download when possible
    have = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "JianChun-papercut-downloader/1.0"}
    if have:
        headers["Range"] = "bytes=%d-" % have
    req = urllib.request.Request(args.url, headers=headers)
    print("下载 %s\n  -> %s" % (args.url, dest))
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            if status == 200 and have:
                have = 0  # server ignored Range; restart
            mode = "ab" if have else "wb"
            total = int(resp.headers.get("Content-Length") or 0) + have
            t0, last = time.time(), 0.0
            with open(part, mode) as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    have += len(chunk)
                    now = time.time()
                    if now - last > 1.0:
                        last = now
                        speed = have / 1048576.0 / max(0.01, now - t0)
                        print("\r  %.1f / %.1f MB  (%.1f MB/s)" % (have / 1048576.0, (total or SIZE) / 1048576.0, speed), end="", flush=True)
            print()
    except Exception as exc:
        print("\n下载失败：%s" % exc, file=sys.stderr)
        print("  可手动下载 %s\n  并保存为 %s" % (args.url, dest), file=sys.stderr)
        return 1
    if part.stat().st_size != SIZE:
        print("文件大小不符：得到 %d 字节，期望 %d。请重试。" % (part.stat().st_size, SIZE), file=sys.stderr)
        return 1
    digest = sha256_of(part)
    if digest != SHA256:
        print("SHA-256 校验失败：%s" % digest, file=sys.stderr)
        return 1
    part.replace(dest)
    print("✓ 下载完成并通过 SHA-256 校验：%s" % dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
