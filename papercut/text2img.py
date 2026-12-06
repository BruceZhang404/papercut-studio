"""文字描述 → 图像：基于 SD-Turbo 的本地一键式文生图（剪纸工具的上游前端）。

权重放在 ``data/models/sd-turbo``（:func:`download_model` 拉取，只保留 fp16
safetensors，约 2.5 GB）。SD-Turbo 的文本编码器是英文 OpenCLIP，中文提示词会被
当成噪声，因此内置一个可选的 中文→英文 翻译器（Qwen2.5-0.5B-Instruct，约 1 GB），
仅在提示词含中文时懒加载；模型缺失时自动退回原始提示词。

第三方模型与许可：
- stabilityai/sd-turbo —— Stability AI Community License Agreement
  https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md
- Qwen/Qwen2.5-0.5B-Instruct —— Apache-2.0
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from papercut.config import SD_TURBO_DIR

__all__ = ["Text2Image", "download_model", "main"]

logger = logging.getLogger(__name__)

REPO_ID = "stabilityai/sd-turbo"
TRANSLATOR_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
TRANSLATOR_DIR = SD_TURBO_DIR.parent / "qwen2.5-0.5b-instruct"
MIRROR_ENDPOINT = "https://hf-mirror.com"

MIN_STEPS, MAX_STEPS = 1, 4
MIN_SIZE, MAX_SIZE = 256, 768

# 只下载 fp16 变体，避免把 fp32 权重（多占 5 GB）一起拉到磁盘上。
ALLOW_PATTERNS = [
    "model_index.json",
    "LICENSE.md",
    "README.md",
    "scheduler/*",
    "tokenizer/*",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]
TRANSLATOR_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
    "LICENSE",
]

_FP16_FILES = (
    "text_encoder/model.fp16.safetensors",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
)

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

_TRANSLATE_SYS = (
    "You are a precise Chinese-to-English translator for object names. Translate literally and keep "
    "the exact species or object word; never replace it with a general word. Output only the English "
    "noun phrase, at most 12 words."
)
_TRANSLATE_SHOTS = [
    ("一只公鸡", "a rooster"),
    ("一条锦鲤", "a koi fish"),
    ("两条在水里游的锦鲤", "two koi fish swimming in water"),
]


def _repo_dir_name(repo_id: str) -> str:
    return "models--" + repo_id.replace("/", "--")


def _has_weights(path: Path) -> bool:
    """判断目录里是否已有完整的 SD-Turbo fp16 权重。"""
    if not (path / "model_index.json").is_file():
        return False
    return all((path / rel).is_file() for rel in _FP16_FILES)


def _snapshot_dir(model_dir: Path, repo_id: str = REPO_ID) -> Path | None:
    """在 model_dir 里定位权重目录（兼容 HF 缓存布局与扁平布局）。"""
    root = Path(model_dir)
    if repo_id == REPO_ID and _has_weights(root):
        return root
    for cand in sorted(root.glob(f"{_repo_dir_name(repo_id)}/snapshots/*")):
        if repo_id != REPO_ID or _has_weights(cand):
            return cand
    return None


def _download(repo_id: str, model_dir: Path, patterns: list[str]) -> Path:
    """下载指定仓库的若干文件到 model_dir，huggingface.co 失败时自动切镜像。"""
    import huggingface_hub

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for endpoint in (None, MIRROR_ENDPOINT):
        try:
            if endpoint is not None:  # 环境变量与常量都要改（常量在 import 时求值）
                os.environ["HF_ENDPOINT"] = endpoint
                if hasattr(huggingface_hub.constants, "ENDPOINT"):
                    huggingface_hub.constants.ENDPOINT = endpoint
            return Path(
                huggingface_hub.snapshot_download(
                    repo_id,
                    cache_dir=str(model_dir),
                    allow_patterns=patterns,
                    max_workers=4,
                )
            )
        except Exception as err:  # noqa: BLE001 - 网络问题一律降级到镜像重试
            last_err = err
    raise RuntimeError(f"下载 {repo_id} 失败：{last_err}")


def download_model(model_dir: Path = SD_TURBO_DIR, force: bool = False) -> Path:
    """下载 SD-Turbo 的 fp16 safetensors 权重到 model_dir（失败时自动切 hf-mirror）。"""
    if not force:
        found = _snapshot_dir(model_dir)
        if found is not None:
            return found
    return _download(REPO_ID, model_dir, ALLOW_PATTERNS)


def download_translator(model_dir: Path = TRANSLATOR_DIR, force: bool = False) -> Path:
    """下载中文→英文翻译模型（Qwen2.5-0.5B-Instruct）到 model_dir。"""
    if not force:
        found = _snapshot_dir(model_dir, TRANSLATOR_REPO)
        if found is not None:
            return found
    return _download(TRANSLATOR_REPO, model_dir, TRANSLATOR_PATTERNS)


def _is_valid_image(img: Image.Image) -> bool:
    """检查图像不是 NaN / 全黑 / 纯色帧。"""
    arr = np.asarray(img, dtype=np.float32)
    if not np.isfinite(arr).all():
        return False
    return float(arr.std()) > 2.0 and float(arr.mean()) > 2.0


class Text2Image:
    """SD-Turbo 文生图封装：懒加载、线程安全、可随时卸载释放内存。"""

    def __init__(
        self,
        model_dir: Path = SD_TURBO_DIR,
        device: str = "auto",
        dtype: str = "auto",
        translate: bool = True,
        translator_dir: Path = TRANSLATOR_DIR,
    ):
        self.model_dir = Path(model_dir)
        self.translator_dir = Path(translator_dir)
        self._want_device = device
        self._want_dtype = dtype
        self._translate = bool(translate)
        self._pipe: Any = None
        self._tok: Any = None
        self._trans: Any = None
        self._lock = threading.RLock()
        self._device = "cpu"
        self._dtype_name = "float32"

    # ------------------------------------------------------------------ 状态

    @property
    def available(self) -> bool:
        """权重是否已在本地磁盘上（不做联网检查）。"""
        return _snapshot_dir(self.model_dir) is not None

    @property
    def translator_available(self) -> bool:
        """中文翻译模型是否已在本地磁盘上。"""
        return _snapshot_dir(self.translator_dir, TRANSLATOR_REPO) is not None

    @property
    def loaded(self) -> bool:
        """管线是否已加载进内存。"""
        return self._pipe is not None

    @property
    def device(self) -> str:
        """当前推理设备名（'mps' 或 'cpu'）。"""
        return self._device

    @property
    def dtype(self) -> str:
        """当前权重精度名（'float16' 或 'float32'）。"""
        return self._dtype_name

    # ------------------------------------------------------------ 加载/卸载

    def _resolve_device(self) -> str:
        import torch

        if self._want_device == "auto":
            return "mps" if torch.backends.mps.is_available() else "cpu"
        return self._want_device

    def _resolve_dtype(self, device: str):
        import torch

        if self._want_dtype == "auto":
            # MPS 上 fp16 比 fp32 快约 10 倍且实测输出有效；加载后再用探针确认。
            return torch.float16 if device == "mps" else torch.float32
        return getattr(torch, self._want_dtype)

    def load(self) -> None:
        """懒加载管线（幂等），并用一次小图探针确认精度可用。"""
        with self._lock:
            if self._pipe is not None:
                return
            snap = _snapshot_dir(self.model_dir)
            if snap is None:
                raise FileNotFoundError(
                    f"未找到 SD-Turbo 权重：{self.model_dir}\n"
                    f"请先运行：.venv/bin/python -m papercut.text2img --download"
                )

            import torch
            from diffusers import AutoPipelineForText2Image

            device = self._resolve_device()
            dtype = self._resolve_dtype(device)
            pipe = AutoPipelineForText2Image.from_pretrained(
                str(snap),
                dtype=dtype,  # diffusers 0.43+ 用 dtype（torch_dtype 已废弃）
                variant="fp16",
                use_safetensors=True,
                local_files_only=True,
            )
            pipe.set_progress_bar_config(disable=True)
            pipe = pipe.to(device)

            self._pipe = pipe
            self._device = device
            self._dtype_name = str(dtype).replace("torch.", "")

            # 探针：MPS + fp16 偶发 NaN / 全黑，确认后再决定是否退回 float32。
            if not self._probe_ok():
                if dtype is torch.float32:
                    raise RuntimeError("SD-Turbo 在该设备上无法生成有效图像")
                logger.warning("fp16 探针失败，退回 float32（速度会明显变慢）")
                self._pipe.to(torch.float32)
                self._dtype_name = "float32"
                if not self._probe_ok():
                    raise RuntimeError("SD-Turbo 在该设备上无法生成有效图像")

    def _probe_ok(self) -> bool:
        """用 64x64 单步生成验证当前精度能否出正常图像。"""
        try:
            import torch

            gen = torch.Generator(device="cpu").manual_seed(0)
            out = self._pipe(
                prompt="a red apple",
                num_inference_steps=1,
                guidance_scale=0.0,
                width=64,
                height=64,
                generator=gen,
            )
            return _is_valid_image(out.images[0])
        except Exception:  # noqa: BLE001 - 探针失败即视为该精度不可用
            return False

    def _load_translator(self) -> bool:
        """懒加载中英翻译模型；权重缺失时返回 False（调用方退回原始提示词）。"""
        if self._trans is not None:
            return True
        snap = _snapshot_dir(self.translator_dir, TRANSLATOR_REPO)
        if snap is None:
            logger.warning("未找到翻译模型 %s，中文提示词将原样送入 SD-Turbo（结果不可控）", self.translator_dir)
            return False

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if self._device == "mps" else torch.float32
        tok = AutoTokenizer.from_pretrained(str(snap))
        model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=dtype)
        model = model.to(self._device).eval()
        self._tok, self._trans = tok, model
        return True

    @staticmethod
    def _split_tail(text: str) -> tuple[str, str]:
        """把提示词拆成 (中文部分, 结尾的英文风格后缀)，后缀原样保留不翻译。"""
        matches = list(_CJK_RE.finditer(text))
        if not matches:
            return text, ""
        tail = text[matches[-1].end() :]
        if tail and tail.isascii():
            return text[: matches[-1].end()], tail
        return text, ""

    def _to_english(self, text: str) -> str:
        """把含中文的提示词翻译成英文短语（失败时原样返回）。"""
        try:
            import torch

            src, tail = self._split_tail(text)
            msgs: list[dict[str, str]] = [{"role": "system", "content": _TRANSLATE_SYS}]
            for shot_zh, shot_en in _TRANSLATE_SHOTS:
                msgs.append({"role": "user", "content": shot_zh})
                msgs.append({"role": "assistant", "content": shot_en})
            msgs.append({"role": "user", "content": src})

            chat = self._tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            enc = self._tok(chat, return_tensors="pt").to(self._device)
            with torch.no_grad():
                out = self._trans.generate(**enc, max_new_tokens=32, do_sample=False)
            en = self._tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            return (en + tail) if en else text
        except Exception as err:  # noqa: BLE001 - 翻译失败不应中断出图
            logger.warning("翻译失败，使用原始提示词：%s", err)
            return text

    def unload(self) -> None:
        """释放管线与翻译模型并归还显存（Web 服务空闲时调用）。"""
        with self._lock:
            if self._pipe is None and self._trans is None:
                return
            self._pipe = None
            self._trans = None
            self._tok = None
        gc.collect()
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:  # noqa: BLE001 - 清理缓存失败不影响功能
            pass

    # ------------------------------------------------------------------ 生成

    @staticmethod
    def _clamp_steps(steps: int) -> int:
        return max(MIN_STEPS, min(MAX_STEPS, int(steps)))

    @staticmethod
    def _clamp_size(size: int) -> int:
        size = max(MIN_SIZE, min(MAX_SIZE, int(size)))
        return size - size % 8

    def generate(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        seed: int | None = None,
        steps: int = 1,
        size: int = 512,
    ) -> tuple[Image.Image, dict]:
        """按提示词生成一张 RGB 图像，返回 (图像, 信息字典)；线程安全。"""
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt 不能为空")

        steps = self._clamp_steps(steps)
        size = self._clamp_size(size)
        if seed is None:
            seed = random.randrange(0, 2**31 - 1)
        seed = int(seed)

        self.load()

        import torch

        with self._lock:
            t0 = time.perf_counter()
            text = prompt
            if self._translate and _CJK_RE.search(prompt):
                if self._load_translator():
                    text = self._to_english(prompt)
                    logger.info("zh→en: %s -> %s", prompt, text)
            t_tr = time.perf_counter()

            generator = torch.Generator(device="cpu").manual_seed(seed)
            out = self._pipe(
                prompt=text,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                guidance_scale=0.0,  # SD-Turbo 是无引导蒸馏模型，必须为 0
                width=size,
                height=size,
                generator=generator,
            )
            time_ms = (time.perf_counter() - t0) * 1000.0
            image = out.images[0].convert("RGB")
            device, dtype_name = self._device, self._dtype_name
            logger.debug("translate %.0fms, diffusion %.0fms", (t_tr - t0) * 1e3, (time.perf_counter() - t_tr) * 1e3)

        if not _is_valid_image(image):
            raise RuntimeError("生成结果无效（NaN 或全黑），请尝试 dtype='float32'")

        info = {
            "seed": seed,
            "steps": steps,
            "time_ms": round(time_ms, 2),
            "device": device,
            "dtype": dtype_name,
            "prompt": prompt,
        }
        return image, info


def main(argv: list[str] | None = None) -> int:
    """命令行入口：python -m papercut.text2img "提示词" --out x.png。"""
    parser = argparse.ArgumentParser(description="SD-Turbo 本地文生图")
    parser.add_argument("prompt", nargs="?", help="中文或英文提示词")
    parser.add_argument("--out", default="text2img.png", help="输出 PNG 路径")
    parser.add_argument("--negative", default=None, help="负向提示词（SD-Turbo 实际不生效）")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"])
    parser.add_argument("--no-translate", action="store_true", help="关闭中文→英文翻译")
    parser.add_argument("--download", action="store_true", help="只下载权重后退出")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印翻译与耗时日志")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")

    if args.download:
        print(download_model())
        print(download_translator())
        return 0
    if not args.prompt:
        parser.error("需要提供 prompt，或使用 --download")

    t2i = Text2Image(device=args.device, dtype=args.dtype, translate=not args.no_translate)
    image, info = t2i.generate(
        args.prompt,
        negative_prompt=args.negative,
        seed=args.seed,
        steps=args.steps,
        size=args.size,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(json.dumps(info, ensure_ascii=False))
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
