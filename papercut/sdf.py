"""距离场、形态学与骨架工具。

剪纸图案的"圆润感"来自对有符号距离场做平滑后再取阈值：
轮廓上的尖角会被磨圆，细节被 sigma 控制。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

MAX_SIGMA = 12.0


def signed_distance(mask: np.ndarray) -> np.ndarray:
    """有符号距离场：纸内为正，镂空处为负，单位像素。"""
    m = mask > 0.5
    inside = ndi.distance_transform_edt(m).astype(np.float32)
    outside = ndi.distance_transform_edt(~m).astype(np.float32)
    return inside - outside


def smooth_shape(mask: np.ndarray, sigma: float = 2.0, keep_thin: float = 0.0) -> np.ndarray:
    """距离场平滑：sigma 越大轮廓越圆润简单。

    keep_thin > 0 时，在平滑结果上叠加"细化骨架膨胀"，保住会被磨掉的细长结构
    （触角、腿、笔画），细结构半宽按 keep_thin 像素保留。
    """
    m = (mask > 0.5).astype(np.float32)
    if sigma <= 0.05:
        return m
    sd = signed_distance(m)
    out = (ndi.gaussian_filter(sd, sigma) > 0).astype(np.float32)
    if keep_thin > 0:
        sk = skeleton(m)
        if sk.any():
            thin = ndi.distance_transform_edt(~sk) <= keep_thin
            out = np.maximum(out, thin.astype(np.float32))
    return out


def _disk(radius: float) -> np.ndarray:
    r = max(1, int(round(radius)))
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y) <= radius * radius + 0.5


def morph(mask: np.ndarray, op: str, radius: float) -> np.ndarray:
    """圆形结构元的形态学操作：dilate / erode / open / close。"""
    m = (mask > 0.5).astype(np.uint8)
    if radius <= 0:
        return m.astype(np.float32)
    k = _disk(radius).astype(np.uint8)
    if op == "dilate":
        r = cv2.dilate(m, k)
    elif op == "erode":
        r = cv2.erode(m, k)
    elif op == "open":
        r = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    elif op == "close":
        r = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    else:
        raise ValueError(f"unknown morph op: {op}")
    return r.astype(np.float32)


def clean(mask: np.ndarray, min_paper: int = 0, min_hole: int = 0) -> np.ndarray:
    """去掉面积过小的纸屑与碎孔。"""
    m = mask > 0.5
    out = m.copy()
    if min_paper > 0:
        lab, n = ndi.label(m, structure=np.ones((3, 3), int))
        if n:
            areas = ndi.sum(m, lab, index=np.arange(1, n + 1))
            keep = np.zeros(n + 1, bool)
            keep[1:] = areas >= min_paper
            out &= keep[lab]
    if min_hole > 0:
        holes = ~out
        lab, n = ndi.label(holes)
        if n:
            areas = ndi.sum(holes, lab, index=np.arange(1, n + 1))
            border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            small = areas < min_hole
            small[border - 1] = False
            fill = np.zeros(n + 1, bool)
            fill[1:] = small
            out |= fill[lab]
    return out.astype(np.float32)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """填掉所有不接触边界的孔。"""
    m = mask > 0.5
    holes = ~m
    lab, _ = ndi.label(holes)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    fill = np.ones(lab.max() + 1, bool)
    fill[border] = False
    fill[0] = False
    return (m | fill[lab]).astype(np.float32)


def thickness(mask: np.ndarray) -> np.ndarray:
    """纸的局部厚度（像素）：内部距离的两倍。"""
    return (2.0 * ndi.distance_transform_edt(mask > 0.5)).astype(np.float32)


def _thin(cur: np.ndarray, max_iter: int) -> np.ndarray:
    """Zhang–Suen 细化的核心循环：两遍条件交替删除，直到不再变化。"""
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = np.pad(cur, 1)
            p2, p3, p4, p5, p6, p7, p8, p9 = (
                p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:],
                p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2],
            )
            n = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            trans = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            rm = (cur == 1) & (n >= 2) & (n <= 6) & (trans == 1) & cond
            if rm.any():
                cur[rm] = 0
                changed = True
        if not changed:
            break
    return cur


def skeleton(mask: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """Zhang–Suen 细化（手写、向量化的两遍迭代），返回 1 像素宽骨架的布尔图。

    每个子迭代都从当前图像重新取 8 邻域，同一子迭代内的删除互不影响；
    两遍的条件不同（第一遍删右下边界，第二遍删左上边界），交替进行直到不再变化。
    粗形状（最粗处超过 40 像素）先在缩小后的图上细化再放大回来，
    否则迭代次数会随厚度线性增长。
    """
    img = (mask > 0.5).astype(np.uint8)
    if not img.any():
        return img.astype(bool)
    ys, xs = np.nonzero(img)
    y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, img.shape[0])
    x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, img.shape[1])
    cur = img[y0:y1, x0:x1].copy()
    h, w = cur.shape
    scale = int(min(6, max(1, np.ceil(min(h, w) / 2.0 / 40.0))))
    if scale > 1:
        ph, pw = (-h) % scale, (-w) % scale
        pooled = np.pad(cur, ((0, ph), (0, pw))).reshape((h + ph) // scale, scale, (w + pw) // scale, scale).max(axis=(1, 3))
        thin = _thin(pooled, max_iter)
        up = np.repeat(np.repeat(thin, scale, axis=0), scale, axis=1)[:h, :w]
        cur = _thin((up & cur).astype(np.uint8), scale * 2 + 2)
    else:
        cur = _thin(cur, max_iter)
    out = np.zeros(img.shape, bool)
    out[y0:y1, x0:x1] = cur.astype(bool)
    return out


def frame_mask(size: tuple[int, int], shape: str = "circle", margin: float = 0.04) -> np.ndarray:
    """生成整张纸的外形：circle / square / diamond / rounded / full。"""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    r = min(w, h) * (0.5 - margin)
    dx, dy = xx - cx, yy - cy
    if shape == "circle":
        d = np.sqrt(dx * dx + dy * dy) - r
    elif shape == "diamond":
        d = (np.abs(dx) + np.abs(dy)) / np.sqrt(2.0) - r * 0.98
    elif shape == "full":
        d = np.full((h, w), -1.0, np.float32)
    else:
        inset = min(w, h) * margin
        d = np.maximum(np.abs(dx) - (w / 2.0 - inset), np.abs(dy) - (h / 2.0 - inset))
        if shape == "rounded":
            rad = r * 0.18
            qx = np.abs(dx) - (w / 2.0 - inset - rad)
            qy = np.abs(dy) - (h / 2.0 - inset - rad)
            d = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - rad
    return (d <= 0).astype(np.float32)
