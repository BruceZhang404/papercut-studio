"""下载文生图所需的第三方模型（SD-Turbo 与中译英小模型）。

用法：.venv/bin/python scripts/download_models.py
国内网络如果访问 huggingface.co 很慢，可以先设置 HF_ENDPOINT=https://hf-mirror.com
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papercut import text2img  # noqa: E402


def main() -> None:
    print("下载 SD-Turbo（约 2.6 GB）…")
    print(text2img.download_model())
    print("下载 Qwen2.5-0.5B-Instruct 中译英模型（约 1 GB）…")
    print(text2img.download_translator())
    print("完成。")


if __name__ == "__main__":
    main()
