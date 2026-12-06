"""半调镂空：把灰度图变成大小不一的孔洞。

在旋转的规则网格上取样图像暗度，暗处孔大、亮处孔小；
孔与孔之间始终留有纸，因此天然满足"整张纸连成一体"的约束。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

SHAPES = ("circle", "diamond", "square", "flower", "heart", "star")


def _inside(shape: str, du: np.ndarray, dv: np.ndarray, r: np.ndarray) -> np.ndarray:
    """以 r 为特征半径的形状是否覆盖 (du, dv)。"""
    if shape == "diamond":
        q = (np.abs(du) + np.abs(dv)) / 1.25
    elif shape == "square":
        q = np.maximum(np.abs(du), np.abs(dv))
    elif shape == "flower":
        th = np.arctan2(dv, du)
        q = np.hypot(du, dv) / (0.78 + 0.22 * np.cos(6.0 * th))
    elif shape == "heart":
        x = du / (r + 1e-6) * 1.15
        y = -dv / (r + 1e-6) * 1.15 + 0.25
        return ((x * x + y * y - 1.0) ** 3 - x * x * y ** 3 < 0) & (r > 0)
    elif shape == "star":
        k, rho = 5.0, 0.42
        phi = np.pi / k
        a = np.abs(np.mod(np.arctan2(dv, du) + phi, 2.0 * phi) - phi)
        n_norm = np.sqrt(rho * rho + 1.0 - 2.0 * rho * np.cos(phi))
        a_n = np.arctan2(1.0 - rho * np.cos(phi), rho * np.sin(phi))
        q = np.hypot(du, dv) * n_norm * np.cos(a - a_n) / (rho * np.sin(phi))
    else:
        q = np.hypot(du, dv)
    return q < r


def _luminance(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)


def halftone_holes(
    rgb: np.ndarray,
    cell: float = 14.0,
    angle: float = 45.0,
    shape: str = "circle",
    contrast: float = 1.0,
    gamma: float = 1.0,
    max_ratio: float = 0.84,
    invert: bool = False,
    blur: float = 1.0,
) -> np.ndarray:
    """返回孔洞蒙版（1 = 孔）。max_ratio 控制最大孔径占格子半宽的比例（<1 保证孔不相连）。"""
    h, w = rgb.shape[:2]
    gray = _luminance(rgb) / 255.0
    if blur > 0:
        gray = ndi.gaussian_filter(gray, blur * cell / 14.0)
    dark = 1.0 - gray
    if invert:
        dark = 1.0 - dark
    dark = np.clip((dark - 0.5) * contrast + 0.5, 0.0, 1.0) ** gamma

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ca, sa = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    u = ((xx - cx) * ca + (yy - cy) * sa) / cell
    v = (-(xx - cx) * sa + (yy - cy) * ca) / cell
    iu, iv = np.round(u), np.round(v)
    du, dv = (u - iu) * cell, (v - iv) * cell
    px = cx + (iu * ca - iv * sa) * cell
    py = cy + (iu * sa + iv * ca) * cell
    d = dark[np.clip(np.round(py).astype(int), 0, h - 1), np.clip(np.round(px).astype(int), 0, w - 1)]
    r = cell * 0.5 * max_ratio * np.sqrt(d)
    r = np.where(d < 0.04, 0.0, r)
    return _inside(shape, du, dv, r).astype(np.float32)


def halftone_papercut(
    rgb: np.ndarray,
    sheet: np.ndarray,
    region: np.ndarray | None = None,
    **kwargs,
) -> np.ndarray:
    """整张纸（sheet）减去半调孔洞；region 限定打孔范围。

    孔径上限从 max_ratio 开始，如果纸被孔切断就逐次缩小，保证整张纸连成一体。
    """
    from . import connectivity

    kwargs = dict(kwargs)
    ratio = float(kwargs.pop("max_ratio", 0.84))
    for _ in range(5):
        holes = halftone_holes(rgb, max_ratio=ratio, **kwargs)
        if region is not None:
            inner = ndi.binary_erosion(region > 0.5, iterations=max(1, int(kwargs.get("cell", 14.0) * 0.6)))
            holes = holes * inner
        m = ((sheet > 0.5) & ~(holes > 0.5)).astype(np.float32)
        if connectivity.count_pieces(m) <= 1:
            break
        ratio *= 0.9
    return m


def line_halftone(rgb: np.ndarray, cell: float = 12.0, angle: float = 30.0, width: float = 0.5,
                  contrast: float = 1.0, invert: bool = False) -> np.ndarray:
    """线条半调：用不同粗细的平行线条表现明暗（返回线条蒙版，1 = 纸）。"""
    h, w = rgb.shape[:2]
    gray = _luminance(rgb) / 255.0
    dark = gray if invert else 1.0 - gray
    dark = np.clip((dark - 0.5) * contrast + 0.5, 0.0, 1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ca, sa = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    v = (-(xx - w / 2.0) * sa + (yy - h / 2.0) * ca) / cell
    t = np.abs(v - np.round(v)) * 2.0
    return (t < np.clip(dark * width * 2.0, 0.0, 0.96)).astype(np.float32)
