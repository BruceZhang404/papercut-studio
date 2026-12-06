"""显著性推理封装：SaliencyModel —— 照片 → 主体蒙版（HxW float32, [0,1]）。

输入是 RGB 图像（uint8 HxWx3，也接受 float32 [0,1]），输出与输入同尺寸的蒙版。
内部流程：等比缩放到长边 320 并补零到 32 的倍数 → 网络前向 → 还原到原始尺寸
→ 用 RGB 图像做引导滤波（He et al.）把边缘对齐到原图。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from papercut.config import SALIENCY_WEIGHTS
from papercut.models.unet import SaliencyResUNet


def _box_mean(x: np.ndarray, radius: int) -> np.ndarray:
    """(2r+1)² 窗口均值滤波；只是引导滤波用到的基础算子，用 OpenCV 的 boxFilter 实现。"""
    size = 2 * radius + 1
    return cv2.boxFilter(x, ddepth=-1, ksize=(size, size), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_filter(
    guide_rgb: np.ndarray, src: np.ndarray, radius: int = 4, eps: float = 1e-4, max_side: int = 512
) -> np.ndarray:
    """快速引导滤波（He et al.）：以 RGB 图像为引导，把粗糙的显著性图贴合到图像边缘。

    彩色引导需要在每个像素上解 3x3 线性方程组 a = (Σ + εI)^-1 cov(I, p)，
    b = mean(p) - a·mean(I)，输出 q = mean(a)·I + mean(b)。
    为了速度，系数 a、b 在长边不超过 max_side 的缩小图上求解，再插值回原分辨率
    （对应论文的 "fast guided filter"），最后用原分辨率的引导图重建。
    半径默认取 4：窗口太大会把背景纹理带进蒙版，实测 MAE 也会变差。
    """
    h, w = src.shape[:2]
    guide = guide_rgb.astype(np.float32) / 255.0
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        small_guide = cv2.resize(guide, (sw, sh), interpolation=cv2.INTER_AREA)
        small_src = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small_guide, small_src = guide, src.astype(np.float32)
    r = max(1, int(round(radius * scale)))

    mean_i = _box_mean(small_guide, r)                                  # (h,w,3)
    mean_p = _box_mean(small_src, r)                                    # (h,w)
    cov_ip = _box_mean(small_guide * small_src[..., None], r) - mean_i * mean_p[..., None]

    # 逐像素的 3x3 协方差矩阵 Σ，加 εI 保证可逆
    sigma = np.empty(small_guide.shape[:2] + (3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(i, 3):
            value = _box_mean(small_guide[..., i] * small_guide[..., j], r) - mean_i[..., i] * mean_i[..., j]
            sigma[..., i, j] = value
            sigma[..., j, i] = value
    sigma += eps * np.eye(3, dtype=np.float32)

    a = np.linalg.solve(sigma, cov_ip[..., None])[..., 0]               # (h,w,3)
    b = mean_p - (a * mean_i).sum(axis=-1)                              # (h,w)

    if scale < 1.0:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return (a * guide).sum(axis=-1) + b


def _to_uint8_rgb(image_rgb: np.ndarray) -> np.ndarray:
    """把输入统一成 uint8 的 HxWx3 RGB 数组。"""
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"需要 HxWx3 的 RGB 图像，实际形状 {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0
    return arr.astype(np.uint8)


class SaliencyModel:
    """显著性模型推理封装；权重缺失时 available=False，且不会抛异常。"""

    def __init__(self, weights_path: str | Path = SALIENCY_WEIGHTS, device: str = "auto") -> None:
        self.weights_path = Path(weights_path)
        self.device = self._pick_device(device)
        self._model: SaliencyResUNet | None = None
        self._config: dict = {}
        self._load()

    @staticmethod
    def _pick_device(device: str) -> str:
        """device="auto" 时优先 MPS，其次 CPU。"""
        if device != "auto":
            return device
        return "mps" if torch.backends.mps.is_available() else "cpu"

    def _load(self) -> None:
        """尝试加载权重；任何失败都只记录状态，不抛异常。"""
        if not self.weights_path.exists():
            return
        try:
            ckpt = torch.load(self.weights_path, map_location="cpu")
            model = SaliencyResUNet(deep_supervision=bool(ckpt.get("config", {}).get("deep_supervision", True)))
            model.load_state_dict(ckpt["state_dict"])
            model.eval().to(self.device)
            self._model = model
            self._config = ckpt.get("config", {})
        except Exception as exc:  # 权重损坏或结构不匹配时保持 available=False
            print(f"[saliency] 权重加载失败：{exc}")
            self._model = None

    @property
    def available(self) -> bool:
        """权重是否已成功加载（未加载时为 False，不抛异常）。"""
        return self._model is not None

    def _preprocess(self, image_rgb: np.ndarray, long_side: int | None = None):
        """等比缩放到长边 long_side，再在右/下侧补零到 32 的倍数，返回 (张量, 有效尺寸)。"""
        long_side = long_side or int(self._config.get("input_long_side", 320))
        h, w = image_rgb.shape[:2]
        scale = long_side / max(h, w)
        new_h, new_w = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        small = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        pad_h = (32 - new_h % 32) % 32
        pad_w = (32 - new_w % 32) % 32
        if pad_h or pad_w:
            small = cv2.copyMakeBorder(small, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        mean = np.array(self._config.get("imagenet_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        std = np.array(self._config.get("imagenet_std", [0.229, 0.224, 0.225]), dtype=np.float32)
        x = (small.astype(np.float32) / 255.0 - mean) / std
        tensor = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        return tensor.to(self.device), (new_h, new_w)

    @torch.no_grad()
    def predict(self, image_rgb: np.ndarray, refine: bool = True) -> np.ndarray:
        """预测主体蒙版，返回与输入同分辨率的 float32 HxW 数组，取值 [0,1]。"""
        if not self.available:
            raise RuntimeError(f"显著性权重不可用：{self.weights_path}")
        image = _to_uint8_rgb(image_rgb)
        tensor, (valid_h, valid_w) = self._preprocess(image)
        prob = torch.sigmoid(self._model(tensor).float())[0, 0].cpu().numpy()
        prob = prob[:valid_h, :valid_w]                                   # 去掉补零区域
        mask = cv2.resize(prob, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        if refine:
            mask = guided_filter(image, mask.astype(np.float32))
        return np.clip(mask, 0.0, 1.0).astype(np.float32)
