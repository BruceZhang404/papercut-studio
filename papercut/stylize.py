"""照片 → 剪纸图案。

输入一张照片和主体蒙版（由显著性分割网络得到），输出可以直接剪的图案：
  positive  阳刻：主体本身是纸
  negative  阴刻：整张纸把主体镂空
  carve     阳刻 + 内部线刻：沿主体内部的主要边缘刻出细线
  halftone  半调镂空：用大小不一的孔表现明暗
  lineart   线描：保留主体轮廓线，外加一圈边框把线条连起来
  layers    套色分层：按颜色聚类拆成多层，叠起来有立体感
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import connectivity, halftone, sdf

MODES = ("positive", "negative", "carve", "halftone", "lineart", "layers")

TRADITIONAL_PALETTE = ["#8E0E1A", "#C8102E", "#E8B04A", "#2B2B2B", "#F2C6C0", "#2E6E6E", "#F6E7C1"]


def edge_lines(rgb: np.ndarray, detail: float = 0.7, blur: float = 2.5, width: float = 2.0,
               min_len: int = 12) -> np.ndarray:
    """线描：模糊后做 Canny 边缘检测（带滞回阈值，线条连续），细化到 1 像素后再加粗到 width。

    detail 越大线条越密（阈值越低）。
    """
    import cv2

    gray = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), blur)
    high = 90.0 - 70.0 * float(np.clip(detail, 0, 1))
    edges = cv2.Canny(gray, high * 0.4, high) > 0
    if min_len > 0:
        lab, n = ndi.label(edges, structure=np.ones((3, 3), int))
        if n:
            sizes = ndi.sum(edges, lab, index=np.arange(1, n + 1))
            keep = np.zeros(n + 1, bool)
            keep[1:] = sizes >= min_len
            edges = keep[lab]
    thin = sdf.skeleton(edges)
    if width <= 1.0:
        return thin.astype(np.float32)
    return (ndi.distance_transform_edt(~thin) <= width / 2.0).astype(np.float32)


def kmeans(x: np.ndarray, k: int, iters: int = 30, seed: int = 0) -> np.ndarray:
    """手写 k-means（k-means++ 初始化 + Lloyd 迭代），返回 k 个中心。"""
    rng = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))]]
    for _ in range(k - 1):
        d2 = np.min(((x[:, None, :] - np.stack(centers)[None]) ** 2).sum(-1), axis=1)
        total = d2.sum()
        if total <= 0:
            centers.append(x[rng.integers(len(x))])
            continue
        centers.append(x[rng.choice(len(x), p=d2 / total)])
    c = np.stack(centers).astype(np.float32)
    for _ in range(iters):
        dist = ((x[:, None, :] - c[None]) ** 2).sum(-1)
        lab = dist.argmin(1)
        new = c.copy()
        for i in range(k):
            sel = lab == i
            if sel.any():
                new[i] = x[sel].mean(0)
        if np.allclose(new, c, atol=1e-3):
            break
        c = new
    return c


def _assign(x: np.ndarray, centers: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    out = np.empty(len(x), np.int32)
    for i in range(0, len(x), chunk):
        blk = x[i : i + chunk]
        out[i : i + chunk] = ((blk[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
    return out


def color_layers(
    rgb: np.ndarray,
    subject: np.ndarray,
    n_layers: int = 4,
    smooth: float = 2.0,
    overlap: int = 2,
    palette: str = "photo",
    seed: int = 0,
) -> list[dict]:
    """套色分层：返回自下而上的图层列表 [{mask, color, name}]，最底层是完整剪影。"""
    sub = subject > 0.5
    # 先模糊再聚类：颜色区域更干净，不会碎成满屏小点
    lab_img = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), max(1.0, rgb.shape[0] / 170.0))
    pts = lab_img[sub]
    if len(pts) < n_layers * 20:
        return [{"mask": sub.astype(np.float32), "color": TRADITIONAL_PALETTE[1], "name": "底层"}]
    rng = np.random.default_rng(seed)
    sample = pts[rng.choice(len(pts), size=min(len(pts), 30_000), replace=False)]
    k = max(1, int(n_layers) - 1)
    centers = kmeans(sample, k, seed=seed)
    labels = _assign(lab_img.reshape(-1, 3), centers).reshape(rgb.shape[:2])
    mean_rgb = [rgb[sub & (labels == i)].mean(0) if (sub & (labels == i)).any() else np.array([200, 16, 46]) for i in range(k)]
    order = np.argsort([-int((sub & (labels == i)).sum()) for i in range(k)])
    layers = [{"mask": sdf.smooth_shape(sub, max(smooth, 1.0)), "color": TRADITIONAL_PALETTE[1], "name": "底层剪影"}]
    for rank, i in enumerate(order):
        region = sdf.smooth_shape(sub & (labels == i), max(smooth, 1.5))
        region = sdf.clean(region, min_paper=120, min_hole=80)
        if overlap > 0:
            region = sdf.morph(region, "dilate", overlap)
        # 每一层都要能单独剪下来，所以把层内的碎片也连起来
        region, _ = connectivity.repair(region, width=max(3.0, region.shape[0] / 300.0), max_len=160, min_island_area=30)
        if palette == "traditional":
            color = TRADITIONAL_PALETTE[(rank + 1) % len(TRADITIONAL_PALETTE)]
        else:
            color = "#%02X%02X%02X" % tuple(int(v) for v in mean_rgb[i])
        layers.append({"mask": region, "color": color, "name": f"色层 {rank + 1}"})
    return layers


def stylize(rgb: np.ndarray, subject: np.ndarray, params: dict | None = None) -> dict:
    """按 params['mode'] 把照片 + 主体蒙版变成剪纸图案。"""
    p = {
        "mode": "positive", "frame": "circle", "smooth": 3.0, "keep_thin": 1.5, "detail": 0.6,
        "threshold": 0.5, "line_width": 2.5, "line_detail": 0.7, "margin": 6.0,
        "cell": 14.0, "angle": 45.0, "hole_shape": "circle", "contrast": 1.2, "gamma": 1.0,
        "invert": False, "region": "subject", "n_layers": 4, "palette": "photo", "seed": 0,
        "auto_connect": True, "bridge_width": 6.0, "border": 14.0,
    }
    p.update(params or {})
    mode = p["mode"]
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    rgb = np.ascontiguousarray(rgb[..., :3])
    sub = subject > p["threshold"]
    min_area = int((1.0 - float(p["detail"])) * 260)
    sub = sdf.clean(sub.astype(np.float32), min_paper=min_area, min_hole=min_area) > 0.5
    sheet = sdf.frame_mask(sub.shape, p["frame"])
    out: dict = {"mode": mode, "layers": None, "info": {}}

    if mode == "positive":
        m = sdf.smooth_shape(sub, p["smooth"], p["keep_thin"])
    elif mode == "carve":
        m = sdf.smooth_shape(sub, p["smooth"], p["keep_thin"])
        inner = sdf.morph(m, "erode", p["margin"])
        lines = edge_lines(rgb, p["line_detail"], width=p["line_width"]) * inner
        m = np.clip(m - lines, 0, 1)
    elif mode == "negative":
        m = sheet * (1.0 - sdf.smooth_shape(sub, p["smooth"], p["keep_thin"]))
    elif mode == "halftone":
        region = sub if p["region"] == "subject" else sheet
        m = halftone.halftone_papercut(
            rgb, sheet, region,
            cell=p["cell"], angle=p["angle"], shape=p["hole_shape"],
            contrast=p["contrast"], gamma=p["gamma"], invert=p["invert"],
        )
    elif mode == "lineart":
        # 主体轮廓线 + 主体内部的线条；线条靠连接桥接到轮廓上
        base = sdf.smooth_shape(sub, p["smooth"], p["keep_thin"])
        lw = max(p["line_width"], 2.5)
        outline = base * (1.0 - sdf.morph(base, "erode", lw))
        lines = edge_lines(rgb, max(p["line_detail"], 0.75), width=lw) * base
        m = np.maximum(outline, lines)
        if p["frame"] not in ("none", "full"):
            m = np.maximum(m, sheet * (1.0 - sdf.morph(sheet, "erode", p["border"]))) * sheet
    else:
        layers = color_layers(rgb, sub, p["n_layers"], p["smooth"], palette=p["palette"], seed=p["seed"])
        out["layers"] = layers
        out["mask"] = layers[0]["mask"]
        out["info"] = {"layers": len(layers), "pieces": connectivity.count_pieces(layers[0]["mask"])}
        return out

    m = sdf.clean(m, min_paper=max(min_area // 2, 4))
    if mode == "lineart":
        # 线条太细一拿就断，统一加粗到能剪的宽度
        m, _ = connectivity.reinforce(m, max(4.0, p["line_width"] + 1.5))
    if p["auto_connect"] and mode in ("carve", "lineart", "positive"):
        pieces = connectivity.count_pieces(m)
        if pieces > 1:
            m, rep = connectivity.repair(
                m, width=p["bridge_width"], max_len=400 if mode == "lineart" else 160, min_island_area=min_area
            )
            out["info"]["bridges"] = len(rep["bridges"])
    out["mask"] = m
    out["info"].update(connectivity.analyze(m))
    return out
