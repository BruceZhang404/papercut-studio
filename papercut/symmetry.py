"""折叠对称：把一块"折起来的样子"展开成对称图案。

剪纸通常是先把纸对折再剪，展开后自然带有镜像或旋转对称。
这里把画布按对称群展开：
  mirror_x / mirror_y / quad   对折、四折
  radial                       旋转 n 折
  dihedral                     旋转 n 折 + 镜像（团花、窗花）
"""
from __future__ import annotations

import cv2
import numpy as np

KINDS = ("none", "mirror_x", "mirror_y", "quad", "radial", "dihedral")


def rotate(mask: np.ndarray, deg: float) -> np.ndarray:
    """绕画布中心旋转 mask（度，顺时针为正），尺寸不变。"""
    h, w = mask.shape
    m = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), -deg, 1.0)
    return cv2.warpAffine(mask.astype(np.float32), m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


def _angles(shape: tuple[int, int]) -> np.ndarray:
    """每个像素相对中心的方位角：正上方为 0，顺时针为正。"""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.arctan2(xx - (w - 1) / 2.0, -((yy - (h - 1) / 2.0)))


def wedge_mask(shape: tuple[int, int], kind: str, folds: int = 8) -> np.ndarray:
    """基本域（折叠后的那一小块）在画布上的位置。"""
    h, w = shape
    if kind == "mirror_x":
        return np.arange(w)[None, :] < (w - 1) / 2.0
    if kind == "mirror_y":
        return np.arange(h)[:, None] < (h - 1) / 2.0
    if kind == "quad":
        return (np.arange(w)[None, :] < (w - 1) / 2.0) & (np.arange(h)[:, None] < (h - 1) / 2.0)
    if kind in ("radial", "dihedral"):
        th = _angles(shape)
        if kind == "radial":
            span = 2.0 * np.pi / max(folds, 1)
            return (th >= 0) & (th < span)
        half = np.pi / (2.0 * max(folds, 1))
        return np.abs(th) <= half
    raise ValueError(f"unknown symmetry kind: {kind}")


def _expand(m: np.ndarray, kind: str, folds: int, mode: str) -> np.ndarray:
    wedge = wedge_mask(m.shape, kind, folds).astype(np.float32)
    base = m * wedge
    if kind == "mirror_x":
        variants = [base, base[:, ::-1]]
    elif kind == "mirror_y":
        variants = [base, base[::-1, :]]
    elif kind == "quad":
        variants = [base, base[:, ::-1], base[::-1, :], base[::-1, ::-1]]
    else:
        variants = []
        step = 360.0 / max(folds, 1)
        for k in range(max(folds, 1)):
            variants.append(rotate(base, k * step))
        if kind == "dihedral":
            flipped = base[:, ::-1]
            for k in range(max(folds, 1)):
                variants.append(rotate(flipped, k * step))
    stack = np.stack(variants, axis=0)
    return (stack.max(axis=0) if mode == "union" else stack.min(axis=0)).astype(np.float32)


def apply(mask: np.ndarray, kind: str = "none", folds: int = 8, mode: str = "union") -> np.ndarray:
    """把基本域内的图案按对称群展开。

    mode='union'     取并集：基本域里画了什么，就对称地出现在所有位置（默认）
    mode='intersect' 取交集：只保留各对称位置都有的部分（得到对称的"核"）
    """
    m = (mask > 0.5).astype(np.float32)
    if kind in ("none", "", None):
        return m
    if kind not in KINDS:
        raise ValueError(f"unknown symmetry kind: {kind}")
    if kind in ("radial", "dihedral"):
        h, w = m.shape
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        out = m.copy()
        out[y0 : y0 + s, x0 : x0 + s] = _expand(m[y0 : y0 + s, x0 : x0 + s], kind, folds, mode)
        return out
    return _expand(m, kind, folds, mode)


def replicate(mask: np.ndarray, folds: int = 6, mirror: bool = False) -> np.ndarray:
    """不裁基本域，直接把整幅图按 n 次旋转（可选再加镜像）取并集。"""
    m = (mask > 0.5).astype(np.float32)
    step = 360.0 / max(folds, 1)
    variants = [rotate(m, k * step) for k in range(max(folds, 1))]
    if mirror:
        flipped = m[:, ::-1]
        variants += [rotate(flipped, k * step) for k in range(max(folds, 1))]
    return np.stack(variants, axis=0).max(axis=0).astype(np.float32)


def fold_lines(shape: tuple[int, int], kind: str, folds: int = 8) -> list[dict]:
    """对称图案对应的折痕线段，用于导出与预览。"""
    h, w = shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    r = min(h, w) / 2.0
    lines: list[dict] = []
    if kind in ("mirror_x", "quad"):
        lines.append({"a": [cx, 0], "b": [cx, h - 1], "type": "valley"})
    if kind in ("mirror_y", "quad"):
        lines.append({"a": [0, cy], "b": [w - 1, cy], "type": "valley"})
    if kind in ("radial", "dihedral"):
        count = folds if kind == "radial" else folds * 2
        for k in range(count):
            ang = 2.0 * np.pi * k / count
            dx, dy = np.sin(ang), -np.cos(ang)
            lines.append({"a": [cx - dx * r, cy - dy * r], "b": [cx + dx * r, cy + dy * r],
                          "type": "valley" if k % 2 == 0 else "mountain"})
    return lines
