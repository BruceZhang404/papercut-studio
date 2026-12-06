"""连接部分：连通性分析、最短桥接修复、薄弱处加固。

剪纸必须是一整张连在一起的纸（否则一拿就散），所以"连接"是剪纸独有的约束。
这里的做法：
1. 用距离变换求出每个像素最近的纸片及其编号，得到纸片间的 Voronoi 划分；
2. Voronoi 边界上的像素对给出候选桥（两端点 + 间距），按间距排序后用 Kruskal
   算法取最小生成树，保证用最短的总桥长把所有纸片连成一体；
3. 把桥画成等宽纸条，并在接头处做局部圆角；
4. 另外可以沿骨架找出"太细的脖子"并加粗。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage as ndi

from . import sdf

_EIGHT = np.ones((3, 3), int)
_SHIFTS = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass
class Bridge:
    """一条连接桥：a、b 为两端点 (x, y)，length 为间距（像素）。"""

    a: tuple[float, float]
    b: tuple[float, float]
    length: float
    comp_a: int
    comp_b: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["a"] = [round(float(v), 2) for v in self.a]
        d["b"] = [round(float(v), 2) for v in self.b]
        d["length"] = round(float(self.length), 2)
        return d


def label_paper(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8 连通标记纸片，返回 (标签图, 纸片数)。"""
    lab, n = ndi.label(mask > 0.5, structure=_EIGHT)
    return lab, int(n)


def count_pieces(mask: np.ndarray) -> int:
    return label_paper(mask)[1]


def count_holes(mask: np.ndarray) -> int:
    """不接触画布边界的镂空个数（4 连通）。"""
    holes = ~(mask > 0.5)
    lab, n = ndi.label(holes)
    if n == 0:
        return 0
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return int(n - len(set(border.tolist()) - {0}))


def _candidate_edges(mask: np.ndarray, lab: np.ndarray, n: int) -> list[tuple]:
    """Voronoi 边界上的候选桥：[(weight, label_a, label_b, (xa, ya), (xb, yb)), ...]。"""
    hole = ~(mask > 0.5)
    dist, idx = ndi.distance_transform_edt(hole, return_indices=True)
    vor = lab[idx[0], idx[1]].astype(np.int64)
    h, w = lab.shape
    keys, weights, pa, pb = [], [], [], []
    for dy, dx in _SHIFTS:
        sl_a = (slice(0, h - dy), slice(max(dx, 0), w + min(dx, 0)))
        sl_b = (slice(dy, h), slice(max(-dx, 0), w - max(dx, 0)))
        va, vb = vor[sl_a], vor[sl_b]
        m = (va != vb) & (va > 0) & (vb > 0)
        if not m.any():
            continue
        lo = np.minimum(va[m], vb[m])
        hi = np.maximum(va[m], vb[m])
        keys.append(lo * (n + 1) + hi)
        weights.append(dist[sl_a][m] + dist[sl_b][m])
        ia = np.stack([idx[0][sl_a][m], idx[1][sl_a][m]], axis=1)
        ib = np.stack([idx[0][sl_b][m], idx[1][sl_b][m]], axis=1)
        flip = va[m] > vb[m]
        pa.append(np.where(flip[:, None], ib, ia))
        pb.append(np.where(flip[:, None], ia, ib))
    if not keys:
        return []
    key = np.concatenate(keys)
    wt = np.concatenate(weights)
    pa = np.concatenate(pa)
    pb = np.concatenate(pb)
    order = np.lexsort((wt, key))
    key, wt, pa, pb = key[order], wt[order], pa[order], pb[order]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    out = []
    for i in np.nonzero(first)[0]:
        lo, hi = divmod(int(key[i]), n + 1)
        out.append((float(wt[i]), lo, hi, (int(pa[i][1]), int(pa[i][0])), (int(pb[i][1]), int(pb[i][0]))))
    return out


def plan_bridges(mask: np.ndarray, max_len: float = 200.0) -> list[Bridge]:
    """用 Voronoi 邻接 + Kruskal 最小生成树规划连接桥（不修改蒙版）。"""
    lab, n = label_paper(mask)
    if n <= 1:
        return []
    edges = [e for e in _candidate_edges(mask, lab, n) if e[0] <= max_len]
    edges.sort(key=lambda e: e[0])
    parent = list(range(n + 1))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    bridges: list[Bridge] = []
    for weight, a, b, pa, pb in edges:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[ra] = rb
        bridges.append(Bridge(a=pa, b=pb, length=weight, comp_a=a, comp_b=b))
    return bridges


def draw_strip(mask: np.ndarray, p0, p1, width: float) -> np.ndarray:
    """在蒙版上画一条圆头等宽纸条（p0、p1 为 (x, y)），返回新蒙版。"""
    h, w = mask.shape
    r = width / 2.0
    pad = int(np.ceil(r + 2))
    x0 = int(max(np.floor(min(p0[0], p1[0])) - pad, 0))
    x1 = int(min(np.ceil(max(p0[0], p1[0])) + pad + 1, w))
    y0 = int(max(np.floor(min(p0[1], p1[1])) - pad, 0))
    y1 = int(min(np.ceil(max(p0[1], p1[1])) + pad + 1, h))
    if x1 <= x0 or y1 <= y0:
        return mask
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ax, ay, bx, by = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
    vx, vy = bx - ax, by - ay
    seg2 = vx * vx + vy * vy
    if seg2 < 1e-6:
        d = np.sqrt((xx - ax) ** 2 + (yy - ay) ** 2)
    else:
        t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / seg2, 0.0, 1.0)
        d = np.sqrt((xx - (ax + t * vx)) ** 2 + (yy - (ay + t * vy)) ** 2)
    strip = np.clip(r + 0.5 - d, 0.0, 1.0)
    out = mask.copy()
    out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], strip)
    return out


def _fillet(mask: np.ndarray, bridges: list[Bridge], width: float) -> np.ndarray:
    """在每条桥附近做局部距离场平滑，让桥与纸片的接头变圆润。"""
    out = mask
    pad = int(width * 3 + 4)
    sigma = max(0.6, width * 0.28)
    for b in bridges:
        h, w = out.shape
        x0 = int(max(min(b.a[0], b.b[0]) - pad, 0))
        x1 = int(min(max(b.a[0], b.b[0]) + pad + 1, w))
        y0 = int(max(min(b.a[1], b.b[1]) - pad, 0))
        y1 = int(min(max(b.a[1], b.b[1]) + pad + 1, h))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        sub = out[y0:y1, x0:x1] > 0.5
        sd = ndi.distance_transform_edt(sub) - ndi.distance_transform_edt(~sub)
        sm = (ndi.gaussian_filter(sd.astype(np.float32), sigma) > 0).astype(np.float32)
        # 只补纸、不削纸：圆角会把细线抹掉，而细线恰恰是桥要保护的东西
        out = out.copy()
        out[y0:y1, x0:x1] = np.maximum(sub.astype(np.float32), sm)
    return out


def _geometry(mask: np.ndarray, min_width: float) -> tuple[np.ndarray, np.ndarray, float]:
    """一次算好骨架、厚度、细颈与最细处，避免重复细化。

    返回 (细颈像素布尔图, 骨架, 最细处厚度)。形状尖端处的骨架本来就细，但那是尖角而不是
    会被撕断的细颈，所以要把骨架端点周围排除掉。
    """
    m = mask > 0.5
    sk = sdf.skeleton(m)
    th = sdf.thickness(m)
    if not sk.any():
        return sk, sk, 0.0
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    tips = sk & (nb <= 1)
    if tips.any():
        near_tip = ndi.distance_transform_edt(~tips) <= max(min_width * 1.5, 4.0)
    else:
        near_tip = np.zeros_like(sk)
    body = sk & ~near_tip
    necks = body & (th < min_width)
    return necks, sk, float(th[body].min()) if body.any() else 0.0


def weak_points(mask: np.ndarray, min_width: float = 3.0) -> np.ndarray:
    """骨架上厚度小于 min_width 的细颈像素（布尔图）。"""
    return _geometry(mask, min_width)[0]


def reinforce(mask: np.ndarray, min_width: float = 3.0) -> tuple[np.ndarray, int]:
    """把太细的"脖子"加粗到 min_width，返回 (新蒙版, 被加粗的骨架像素数)。"""
    weak = weak_points(mask, min_width)
    if not weak.any():
        return mask, 0
    m = mask > 0.5
    # 骨架到纸边的距离就是厚度的一半：以细颈上的点为圆心、半宽为半径补纸，厚度即达到 min_width
    dist, idx = ndi.distance_transform_edt(~weak, return_indices=True)
    add = (~m) & (dist < min_width / 2.0)
    return np.maximum(mask, add.astype(np.float32)), int(weak.sum())


def repair(
    mask: np.ndarray,
    width: float = 6.0,
    max_len: float = 200.0,
    min_island_area: int = 40,
    strengthen: float = 0.0,
    fillet: bool = True,
) -> tuple[np.ndarray, dict]:
    """自动连接修复。

    width            桥的宽度（像素）
    max_len          允许的最长桥；超过这个距离的孤立纸片会被保留为"未连接"
    min_island_area  小于该面积的纸屑直接丢弃（它们不是有意义的纸片）
    strengthen       >0 时把细于该宽度的部位加粗
    """
    m = (mask > 0.5).astype(np.float32)
    report: dict = {"pieces_before": count_pieces(m)}
    if min_island_area > 0:
        lab, n = label_paper(m)
        if n:
            areas = ndi.sum(m > 0.5, lab, index=np.arange(1, n + 1))
            keep = np.zeros(n + 1, bool)
            keep[1:] = areas >= min_island_area
            dust = int((~keep[1:]).sum())
            if dust:
                m = (m > 0.5) & keep[lab]
                m = m.astype(np.float32)
            report["removed_dust"] = dust
    report["pieces_after_dust"] = count_pieces(m)
    if strengthen > 0:
        m, k = reinforce(m, strengthen)
        report["reinforced"] = k
    bridges = plan_bridges(m, max_len)
    for b in bridges:
        m = draw_strip(m, b.a, b.b, width)
    if fillet and bridges:
        m = _fillet(m, bridges, width)
    report["bridges"] = [b.to_dict() for b in bridges]
    report["total_bridge_length"] = round(float(sum(b.length for b in bridges)), 2)
    report["pieces_after"] = count_pieces(m)
    report["holes"] = count_holes(m)
    return m, report


def analyze(mask: np.ndarray, weak_width: float = 3.0, weak: np.ndarray | None = None,
            min_th: float | None = None) -> dict:
    """连通性与强度体检。weak / min_th 可传入已算好的几何结果，避免重复细化。"""
    m = mask > 0.5
    lab, n = label_paper(m)
    areas = ndi.sum(m, lab, index=np.arange(1, n + 1)) if n else np.array([0.0])
    if weak is None or min_th is None:
        weak, _, min_th = _geometry(m, weak_width)
    return {
        "pieces": int(n),
        "holes": count_holes(m),
        "largest_ratio": round(float(areas.max() / max(m.sum(), 1)), 4),
        "area_ratio": round(float(m.mean()), 4),
        "weak_points": int(weak.sum()),
        "min_thickness": round(min_th, 2),
        "weak_width": weak_width,
    }


_PALETTE = np.array(
    [
        [66, 133, 244], [52, 168, 83], [251, 188, 5], [171, 71, 188],
        [0, 172, 193], [255, 112, 67], [158, 157, 36], [92, 107, 192],
    ],
    np.uint8,
)


def overlay(mask: np.ndarray, weak_width: float = 3.0, weak: np.ndarray | None = None) -> np.ndarray:
    """体检叠加图（RGBA）：非最大纸片按不同颜色标出，薄弱处标红。"""
    m = mask > 0.5
    lab, n = label_paper(m)
    out = np.zeros(mask.shape + (4,), np.uint8)
    if n > 1:
        areas = ndi.sum(m, lab, index=np.arange(1, n + 1))
        order = np.argsort(-areas)
        rank = np.zeros(n + 1, int)
        rank[order + 1] = np.arange(n)
        small = m & (rank[lab] > 0)
        out[small, :3] = _PALETTE[(rank[lab][small] - 1) % len(_PALETTE)]
        out[small, 3] = 215
    if weak is None:
        weak = _geometry(m, weak_width)[0]
    if weak.any():
        wd = ndi.binary_dilation(weak, iterations=3)
        out[wd, :3] = (255, 0, 60)
        out[wd, 3] = 255
    return out
