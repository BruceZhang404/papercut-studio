#!/usr/bin/env python3
"""检查 / 下载写实图生剪纸（FLUX.2 klein 4B）的三个模型文件。

    python3 download-klein-assets.py --check      # 只检查 run/models 是否已完整就位
    python3 download-klein-assets.py              # 从 klein-models.json 的官方 URL 下载缺失文件

模型不随仓库分发（合计约 5.29 GB）。也可以从同事提供的北大网盘文件夹
"klein" 手动下载同名文件（或从其它可达镜像获取），放入 run/models/ 即可；
下载完成后本脚本会用 SHA-256 校验完整性。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "klein-models.json"
DEFAULT_DIR = HERE / "models"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(spec: dict, dest: Path, verify_hash: bool = True) -> bool:
    if not dest.is_file():
        return False
    if dest.stat().st_size != spec["size"]:
        return False
    if verify_hash:
        return sha256_of(dest) == spec["sha"]
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="检查 / 下载 FLUX.2 klein 4B 写实图生剪纸模型（约 5.29 GB）")
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="模型目录（默认 run/models）")
    ap.add_argument("--check", action="store_true", help="只检查文件是否完整")
    args = ap.parse_args()
    models = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dest_dir = Path(args.dir)
    missing = []
    ok = True
    for m in models:
        dest = dest_dir / m["name"]
        good = check(m, dest, verify_hash=True)
        mark = "✓" if good else "✗"
        print(f"{mark} {m['name']}  {m['size'] / 1e9:.2f} GB  {dest}")
        if not good:
            missing.append((m, dest))
            ok = False
    if args.check:
        if ok:
            print("✓ FLUX.2 klein 4B 写实图生剪纸模型已完整就位（SHA-256 全部通过）")
            return 0
        print("✗ 缺少或损坏：" + "、".join(m["name"] for m, _ in missing))
        print("  运行 python3 download-klein-assets.py 下载，或把网盘 klein 文件夹的三个同名文件放入 run/models/")
        return 1

    dest_dir.mkdir(parents=True, exist_ok=True)
    for m, dest in missing:
        part = dest_dir / (m["name"] + ".part")
        url = os.environ.get("KLEIN_MODEL_URL_" + m["name"].split(".")[0].upper().replace("-", "_"), m["url"])
        have = part.stat().st_size if part.is_file() else 0
        if have > m["size"]:
            part.unlink(); have = 0
        headers = {"User-Agent": "PaperCutStudio-klein-downloader/1.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        print(f"下载 {m['name']}（{m['size'] / 1e9:.2f} GB）\n  {url}\n  -> {dest}")
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                status = getattr(resp, "status", 200)
                if status == 200 and have:
                    have = 0
                mode = "ab" if have else "wb"
                total = int(resp.headers.get("Content-Length") or 0) + have
                t0, last = time.time(), 0.0
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk); have += len(chunk)
                        now = time.time()
                        if now - last > 1.0:
                            last = now
                            speed = have / 1048576.0 / max(0.01, now - t0)
                            print("\r  %.1f / %.1f MB  (%.1f MB/s)" % (have / 1048576.0, (total or m["size"]) / 1048576.0, speed), end="", flush=True)
                print()
        except Exception as exc:
            print(f"\n下载失败：{exc}\n  可手动从其它可达镜像下载 {m['url']}\n  并保存为 {dest}（支持断点续传的 .part 文件保留）", file=sys.stderr)
            return 1
        if part.stat().st_size != m["size"]:
            print("文件大小不符：得到 %d，期望 %d" % (part.stat().st_size, m["size"]), file=sys.stderr)
            return 1
        digest = sha256_of(part)
        if digest != m["sha"]:
            print("SHA-256 校验失败：%s" % digest, file=sys.stderr)
            return 1
        part.replace(dest)
        print("✓ 下载并校验完成：%s" % dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
