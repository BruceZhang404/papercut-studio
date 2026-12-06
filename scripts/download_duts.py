"""下载 DUTS 显著性数据集（训练用 DUTS-TR，评测用 DUTS-TE）。

用法：.venv/bin/python scripts/download_duts.py [--skip-test]
数据来源：http://saliencydetection.net/duts/  （DUTS-TR 约 270 MB，DUTS-TE 约 140 MB）
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DUTS = ROOT / "data" / "DUTS"
BASE = "http://saliencydetection.net/duts/download"


def fetch(name: str) -> None:
    target = DUTS / name
    if (target / "Image").is_dir() and any((target / "Image").iterdir()):
        print(f"{name} 已存在，跳过")
        return
    zip_path = DUTS / f"{name}.zip"
    if not zip_path.exists():
        url = f"{BASE}/{name}.zip"
        print(f"下载 {url} …")
        with urllib.request.urlopen(url) as resp, open(zip_path, "wb") as f:
            shutil.copyfileobj(resp, f)
    print(f"解压 {zip_path.name} …")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DUTS)
    zip_path.unlink()
    # 压缩包里可能多一层同名目录
    nested = DUTS / name / name
    if nested.is_dir():
        for item in nested.iterdir():
            shutil.move(str(item), str(target / item.name))
        nested.rmdir()
    print(f"{name}: {len(list((target / 'Image').glob('*')))} 张图")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-test", action="store_true", help="只下载训练集")
    args = parser.parse_args()
    DUTS.mkdir(parents=True, exist_ok=True)
    fetch("DUTS-TR")
    if not args.skip_test:
        fetch("DUTS-TE")


if __name__ == "__main__":
    main()
