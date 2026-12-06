"""程序化团花 / 窗花 / 雪花。

团花是"折 n 折再剪"的产物，天然具有 n 次旋转 + 镜像对称。这里直接在极坐标里
用周期函数描述每一圈纹样（锯齿、花瓣、圆点、弧形缝、水波、菱格），
因为它们都是 θ 的周期偶函数，所以画出来天然满足对称性，不需要再做旋转拼接。
"""
from __future__ import annotations

import math

import numpy as np

from . import connectivity, sdf, symmetry

RING_TYPES = ("sawtooth", "petal", "dot", "arc", "wave", "diamond", "triangle")
SHEET_RATIO = {"circle": 0.92, "diamond": 0.90, "square": 0.92, "rounded": 0.92, "full": 1.0, "none": 1.0}


def polar(shape: tuple[int, int], frame: str = "circle") -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """返回 (等效半径 rho, 真实半径 r, 方位角 th, 画布半边长 R, 纸张半径 Rs)。

    rho 在不同外形下代表"到中心的形状距离"（圆是欧氏距离，方形是切比雪夫距离，
    菱形是曼哈顿距离），这样纹样圈可以沿着任意外形成同心环；th 以正上方为 0、顺时针为正。
    """
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - (w - 1) / 2.0, yy - (h - 1) / 2.0
    r = np.hypot(dx, dy)
    if frame == "diamond":
        rho = (np.abs(dx) + np.abs(dy)) / math.sqrt(2.0)
    elif frame in ("square", "rounded", "full", "none"):
        rho = np.maximum(np.abs(dx), np.abs(dy))
    else:
        rho = r
    R = min(h, w) / 2.0
    return rho, r, np.arctan2(dx, -dy), R, R * SHEET_RATIO.get(frame, 0.92)


def _fold(th: np.ndarray, dth: float) -> np.ndarray:
    """把角度折叠到以 0 为中心、宽度 dth 的一个周期内。"""
    return (th + dth / 2.0) % dth - dth / 2.0


def ring_cut(rho: np.ndarray, r: np.ndarray, th: np.ndarray, Rs: float, spec: dict, folds: int) -> np.ndarray:
    """按 spec 生成一圈镂空（布尔图）。半径与尺寸均为纸张半径 Rs 的比例。"""
    kind = spec.get("type", "dot")
    count = int(spec.get("count", 0)) or max(1, int(folds)) * int(spec.get("per", 2))
    dth = 2.0 * math.pi / count
    a = _fold(th - float(spec.get("phase", 0.0)) * dth, dth)
    arc = np.abs(a) * r
    if kind == "sawtooth":
        r0, r1 = spec["r0"] * Rs, spec["r1"] * Rs
        t = (rho - r0) / max(r1 - r0, 1e-6)
        half = math.pi * r1 / count * float(spec.get("fill", 0.9))
        return (t > 0) & (t < 1) & (arc < half * t)
    if kind == "triangle":
        r0, r1 = spec["r0"] * Rs, spec["r1"] * Rs
        t = (r1 - rho) / max(r1 - r0, 1e-6)
        half = math.pi * r1 / count * float(spec.get("fill", 0.8))
        return (t > 0) & (t < 1) & (arc < half * t)
    if kind == "petal":
        r0, r1 = spec["r0"] * Rs, spec["r1"] * Rs
        t = (rho - r0) / max(r1 - r0, 1e-6)
        half = math.pi * (r0 + r1) / count * float(spec.get("fill", 0.8)) / 2.0
        s = np.maximum(np.sin(np.pi * np.clip(t, 0.0, 1.0)), 0.0) ** float(spec.get("sharp", 0.7))
        return (t > 0) & (t < 1) & (arc < half * s)
    if kind == "diamond":
        r0, r1 = spec["r0"] * Rs, spec["r1"] * Rs
        t = np.abs((rho - r0) / max(r1 - r0, 1e-6) - 0.5) * 2.0
        half = math.pi * (r0 + r1) / count * float(spec.get("fill", 0.8)) / 2.0
        return (t < 1) & (arc / half + t < 1.0)
    if kind == "dot":
        rc, rad = spec["r"] * Rs, spec["rad"] * Rs
        d2 = r * r + rc * rc - 2.0 * r * rc * np.cos(a)
        return (np.abs(rho - rc) < rad * 2.0) & (d2 < rad * rad)
    if kind == "arc":
        rc, width = spec["r"] * Rs, spec["width"] * Rs
        half = math.pi * rc / count * float(spec.get("span", 0.8))
        t = arc / max(half, 1e-6)
        return (t < 1) & (np.abs(rho - rc) < width / 2.0 * (1.0 - t * t))
    if kind == "wave":
        rc, amp, width = spec["r"] * Rs, spec.get("amp", 0.02) * Rs, spec["width"] * Rs
        waves = int(spec.get("waves", 0)) or folds * 2
        center = rc + amp * np.cos(waves * th)  # cos 是偶函数，波浪关于中线对称
        gaps = float(spec.get("gaps", 0.18))
        keep = np.abs(_fold(th, 2.0 * math.pi / max(folds, 1))) < math.pi / max(folds, 1) * (1.0 - gaps)
        return keep & (np.abs(rho - center) < width / 2.0)
    raise ValueError(f"unknown ring type: {kind}")


PRESETS: dict[str, dict] = {
    "classic": {
        "label": "经典团花",
        "folds": 8,
        "rings": [
            {"type": "sawtooth", "r0": 0.80, "r1": 0.96, "per": 3},
            {"type": "petal", "r0": 0.46, "r1": 0.74, "per": 2, "fill": 0.8, "sharp": 0.7},
            {"type": "dot", "r": 0.40, "rad": 0.028, "per": 2},
            {"type": "sawtooth", "r0": 0.20, "r1": 0.33, "per": 2},
            {"type": "arc", "r": 0.12, "width": 0.03, "per": 1, "span": 0.75},
        ],
        "center": {"type": "flower", "radius": 0.07, "petals": 8},
    },
    "lotus": {
        "label": "莲花",
        "folds": 6,
        "rings": [
            {"type": "petal", "r0": 0.58, "r1": 0.96, "per": 2, "fill": 0.82, "sharp": 0.55},
            {"type": "petal", "r0": 0.36, "r1": 0.55, "per": 2, "fill": 0.8, "sharp": 0.6, "phase": 0.5},
            {"type": "arc", "r": 0.31, "width": 0.03, "per": 1, "span": 0.8},
            {"type": "dot", "r": 0.22, "rad": 0.04, "per": 1},
            {"type": "sawtooth", "r0": 0.07, "r1": 0.16, "per": 3},
        ],
        "center": {"type": "hole", "radius": 0.045},
    },
    "sun": {
        "label": "太阳纹",
        "folds": 12,
        "rings": [
            {"type": "triangle", "r0": 0.66, "r1": 0.96, "per": 1, "fill": 0.75},
            {"type": "triangle", "r0": 0.52, "r1": 0.70, "per": 1, "fill": 0.6, "phase": 0.5},
            {"type": "arc", "r": 0.46, "width": 0.03, "per": 1, "span": 0.85},
            {"type": "diamond", "r0": 0.24, "r1": 0.42, "per": 2, "fill": 0.8},
            {"type": "dot", "r": 0.15, "rad": 0.035, "per": 1},
        ],
        "center": {"type": "hole", "radius": 0.06},
    },
    "coin": {
        "label": "古钱纹",
        "folds": 4,
        "rings": [
            {"type": "wave", "r": 0.92, "amp": 0.02, "width": 0.022, "waves": 32, "gaps": 0.12},
            {"type": "diamond", "r0": 0.52, "r1": 0.80, "per": 4, "fill": 0.82},
            {"type": "dot", "r": 0.66, "rad": 0.045, "per": 2, "phase": 0.5},
            {"type": "arc", "r": 0.44, "width": 0.035, "per": 2, "span": 0.8},
            {"type": "petal", "r0": 0.16, "r1": 0.38, "per": 2, "fill": 0.8},
        ],
        "center": {"type": "text", "text": "福", "radius": 0.13, "style": "negative"},
    },
}


def random_rings(rng: np.random.Generator, folds: int, n: int = 4) -> tuple[list[dict], dict]:
    """随机生成一组比例协调的纹样圈。"""
    kinds = ["sawtooth", "petal", "dot", "arc", "diamond", "triangle", "wave"]
    weights = np.array([3.0, 3.0, 2.0, 2.0, 1.5, 1.5, 1.0])
    edges = np.sort(rng.uniform(0.14, 0.96, size=n + 1))
    edges[0], edges[-1] = 0.14, 0.96
    for i in range(1, len(edges)):
        edges[i] = max(edges[i], edges[i - 1] + 0.1)
    edges = 0.14 + (edges - edges[0]) / max(edges[-1] - edges[0], 1e-6) * 0.82
    rings: list[dict] = []
    for i in range(n):
        r0, r1 = float(edges[i]), float(edges[i + 1])
        kind = str(rng.choice(kinds, p=weights / weights.sum()))
        gap = 0.014
        if kind in ("sawtooth", "triangle", "petal", "diamond"):
            rings.append({"type": kind, "r0": r0 + gap, "r1": r1 - gap, "per": int(rng.integers(1, 4)),
                          "fill": float(rng.uniform(0.62, 0.88)), "sharp": float(rng.uniform(0.5, 0.9))})
        elif kind == "dot":
            rad = (r1 - r0) * float(rng.uniform(0.28, 0.4))
            rings.append({"type": "dot", "r": (r0 + r1) / 2.0, "rad": rad, "per": int(rng.integers(1, 4))})
        elif kind == "arc":
            rings.append({"type": "arc", "r": (r0 + r1) / 2.0, "width": (r1 - r0) * float(rng.uniform(0.3, 0.5)),
                          "per": int(rng.integers(1, 3)), "span": float(rng.uniform(0.6, 0.88))})
        else:
            rings.append({"type": "wave", "r": (r0 + r1) / 2.0, "amp": (r1 - r0) * 0.25,
                          "width": (r1 - r0) * 0.22, "waves": folds * int(rng.integers(1, 4)), "gaps": 0.2})
    center = {"type": str(rng.choice(["flower", "hole", "dot"])), "radius": 0.06, "petals": folds}
    return rings, center


def make_rosette(
    size: int = 1024,
    folds: int = 8,
    rings: list[dict] | None = None,
    center: dict | None = None,
    preset: str | None = None,
    seed: int = 0,
    text_mask_fn=None,
) -> dict:
    """生成团花。

    rings / center 为 None 时使用 preset（见 PRESETS）；preset 为 'random' 时按 seed 随机。
    text_mask_fn(text, diameter) -> 布尔蒙版 用于在中心放文字。
    """
    rng = np.random.default_rng(seed)
    folds = int(max(2, min(24, folds)))
    if preset and preset in PRESETS:
        cfg = PRESETS[preset]
        folds = int(cfg["folds"])
        rings = cfg["rings"] if rings is None else rings
        center = cfg["center"] if center is None else center
    elif preset == "random" or rings is None:
        rings, center = random_rings(rng, folds)
    center = center or {"type": "hole", "radius": 0.06}
    shape = (int(size), int(size))
    rho, r, th, _, Rs = polar(shape)
    sheet = (rho <= Rs).astype(np.float32)
    cuts = np.zeros(shape, bool)
    for spec in rings or []:
        cuts |= ring_cut(rho, r, th, Rs, spec, folds)
    paper = (sheet > 0.5) & ~cuts

    ctype = center.get("type", "hole")
    rc = float(center.get("radius", 0.06)) * Rs
    if ctype == "hole":
        paper &= ~(r < rc)
    elif ctype == "dot":
        paper &= ~(r < rc)
        paper |= r < rc * 0.55
    elif ctype == "flower":
        petals = int(center.get("petals", folds))
        dth = 2.0 * math.pi / max(petals, 3)
        a = np.abs(_fold(th, dth)) * r
        t = (r - rc * 0.45) / max(rc * 1.6, 1e-6)
        petal = (t > 0) & (t < 1) & (a < rc * 0.5 * np.maximum(np.sin(np.pi * np.clip(t, 0.0, 1.0)), 0.0) ** 0.7)
        paper &= ~(r < rc * 1.25)
        paper |= petal
        paper &= ~((r < rc * 0.5) & (np.abs(_fold(th + dth / 2.0, dth)) * r < rc * 0.14))
    elif ctype == "text" and text_mask_fn is not None:
        text = str(center.get("text", "福"))
        if center.get("style", "negative") == "negative":
            paper &= ~_paste_center(text_mask_fn(text, int(rc * 2.0 * 0.9)), shape)
        else:
            paper &= ~(r < rc * 1.15)
            paper |= _paste_center(text_mask_fn(text, int(rc * 2.0 * 0.82)), shape)
    m = sdf.smooth_shape(paper.astype(np.float32), 0.8)
    m, rep = connectivity.repair(
        m, width=max(4.0, size / 170.0), max_len=size * 0.25, min_island_area=16, strengthen=max(3.0, size / 150.0)
    )
    # 骨架细化、加固、搭桥都做不到严格对称，最后按旋转对称再并一次
    m = symmetry.replicate(m, folds)
    return {"mask": m, "folds": folds, "rings": rings, "center": center, "info": rep}


def _paste_center(small: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """把小图贴到画布正中，返回画布大小的布尔图。"""
    out = np.zeros(shape, bool)
    h, w = small.shape
    y0, x0 = (shape[0] - h) // 2, (shape[1] - w) // 2
    ya, xa = max(y0, 0), max(x0, 0)
    yb, xb = min(y0 + h, shape[0]), min(x0 + w, shape[1])
    if yb > ya and xb > xa:
        out[ya:yb, xa:xb] = small[ya - y0 : yb - y0, xa - x0 : xb - x0]
    return out


def snowflake(size: int = 1024, seed: int = 0, arms: int = 6, levels: int = 2, width: float = 0.0,
              density: float = 1.0) -> dict:
    """雪花：先在一条臂上画主脉和 60° 侧枝（递归分叉），再按 n 次旋转复制成整朵。"""
    rng = np.random.default_rng(seed)
    s = int(size)
    shape = (s, s)
    r, th, R = polar(shape)[1:4]
    m = np.zeros(shape, np.float32)
    w = width or s / 85.0
    cx = cy = (s - 1) / 2.0

    def grow(p0, ang, length, level, wd):
        p1 = (p0[0] + math.sin(ang) * length, p0[1] - math.cos(ang) * length)
        m[:] = connectivity.draw_strip(m, p0, p1, wd)
        if level <= 0:
            return
        n = max(2, int(round(length / (s * 0.085) * density)))
        for i in range(1, n + 1):
            t = i / (n + 0.4)
            base = (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)
            for sign in (-1, 1):
                sub = length * (1.0 - t) * float(rng.uniform(0.62, 0.8))
                grow(base, ang + sign * math.pi / 3.0, sub, level - 1, wd * 0.75)

    grow((cx, cy - R * 0.05), 0.0, R * 0.88, int(levels), w)
    m = symmetry.replicate(m, int(arms))
    m = np.maximum(m, (r < R * 0.075).astype(np.float32))
    m = sdf.smooth_shape(m, 0.9)
    m = symmetry.replicate(m, int(arms))
    return {"mask": m, "folds": int(arms), "info": connectivity.analyze(m)}
