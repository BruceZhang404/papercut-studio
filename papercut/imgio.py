"""图像 / 蒙版与 data URL、numpy 之间的转换。"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def to_mask(arr: np.ndarray) -> np.ndarray:
    """把任意 HxW（或 HxWxC）数组统一成 float32 [0,1] 蒙版。"""
    a = np.asarray(arr)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[2] <= 4 else a[..., :3].mean(axis=2)
    a = a.astype(np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def to_rgb(arr: np.ndarray) -> np.ndarray:
    """把任意图像数组统一成 uint8 HxWx3。"""
    a = np.asarray(arr)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    if a.shape[2] == 4:
        a = a[..., :3]
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 1) * 255.0 if a.max() <= 1.5 else np.clip(a, 0, 255)
        a = a.astype(np.uint8)
    return a


def pil_to_dataurl(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    mime = "image/png" if fmt.upper() == "PNG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def dataurl_to_pil(data_url: str) -> Image.Image:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    return Image.open(io.BytesIO(raw))


def image_to_dataurl(arr: np.ndarray, fmt: str = "PNG") -> str:
    return pil_to_dataurl(Image.fromarray(to_rgb(arr)), fmt)


def mask_to_dataurl(mask: np.ndarray) -> str:
    """蒙版 → 8 位灰度 PNG 的 data URL。"""
    m = (np.clip(to_mask(mask), 0, 1) * 255.0 + 0.5).astype(np.uint8)
    return pil_to_dataurl(Image.fromarray(m, mode="L"), "PNG")


def dataurl_to_mask(data_url: str) -> np.ndarray:
    img = dataurl_to_pil(data_url).convert("L")
    return np.asarray(img, dtype=np.float32) / 255.0


def dataurl_to_rgb(data_url: str) -> np.ndarray:
    return np.asarray(dataurl_to_pil(data_url).convert("RGB"), dtype=np.uint8)
