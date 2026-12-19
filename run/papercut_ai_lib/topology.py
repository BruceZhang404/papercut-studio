"""Topology optimisation, natural bridging and physical cuttability repair.

All masks are boolean numpy arrays of shape (N, N), True = paper.
Coordinates are pixel centres (x = column, y = row).

Pipeline stages implemented here
--------------------------------
1. `components`            : 8-connected paper pieces (a diagonal contact counts
                             as connected in the raster; the thin-line repair
                             later guarantees such contacts are physically thick).
2. `holes_info`            : enclosed background regions (4-connected), each with
                             its maximum inscribed-circle diameter = the widest
                             circular punch that fits the hole.
3. `plan_and_bridge`       : noise/far-island removal + Prim MST over Voronoi
                             gap candidates + thickness-aware endpoint selection
                             + organic cubic Bézier ribbons (super-sampled).
4. `repair_thin`           : local, distance-driven thickening of paper regions
                             thinner than the requested minimum line width.
5. `fill_small_holes`      : fill holes whose inscribed diameter is below the
                             minimum cuttable hole size.
6. `mask_metrics`          : before/after measurements used by API and docs.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi

N6_8 = np.ones((3, 3), dtype=np.uint8)
N6_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


# ----------------------------------------------------------------------------- helpers
def disk(radius: int) -> np.ndarray:
    r = max(0, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool).copy()
    return cv2.dilate(mask.astype(np.uint8), disk(radius), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool).copy()
    return cv2.erode(mask.astype(np.uint8), disk(radius), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def morph_open(mask: np.ndarray, radius: int) -> np.ndarray:
    r = max(1, int(radius))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(r)).astype(bool)


def morph_close(mask: np.ndarray, radius: int) -> np.ndarray:
    r = max(1, int(radius))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, disk(r)).astype(bool)


def components(mask: np.ndarray, connectivity: int = 8):
    """Return (labels int32, areas int64[n+1]); label 0 is background."""
    labels, n = ndi.label(mask, structure=N6_8 if connectivity == 8 else N6_4)
    areas = np.bincount(labels.ravel(), minlength=n + 1).astype(np.int64)
    areas[0] = 0
    return labels.astype(np.int32), areas


def _width_radius(min_width_px: float) -> int:
    """Smallest integer r such that a fully surviving stroke is >= 2r+1 px wide."""
    return max(1, int(math.ceil((float(min_width_px) - 1.0) / 2.0)))


# ----------------------------------------------------------------------------- holes
def holes_info(mask: np.ndarray) -> list[dict[str, Any]]:
    """Enclosed background components with their inscribed-circle diameter."""
    h, w = mask.shape
    bg = (~mask).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4, ltype=cv2.CV_32S)
    out = []
    if n <= 1:
        return out
    border_ids = set(np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])).tolist())
    for i in range(1, n):
        if i in border_ids:
            continue
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        crop = (labels[y:y + bh, x:x + bw] == i).astype(np.uint8)
        dt = cv2.distanceTransform(np.pad(crop, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)
        diameter = float(dt.max()) * 2.0
        out.append({"label": i, "area": area, "bbox": (x, y, bw, bh), "diameter": diameter})
    return out


def fill_small_holes(mask: np.ndarray, min_hole_px: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Fill enclosed holes narrower than the minimum cuttable hole (inscribed diameter)."""
    out = mask.copy()
    holes = holes_info(out)
    if min_hole_px <= 1.0 or not holes:
        return out, {"holes": len(holes), "filled": 0, "filled_area": 0, "small_holes": 0}
    bg = (~out).astype(np.uint8)
    n, labels = cv2.connectedComponents(bg, connectivity=4, ltype=cv2.CV_32S)
    filled, filled_area = 0, 0
    for hole in holes:
        if hole["diameter"] < float(min_hole_px) - 1e-6:
            sel = labels == hole["label"]
            out[sel] = True
            filled += 1
            filled_area += hole["area"]
    return out, {"holes": len(holes), "filled": filled, "filled_area": int(filled_area)}


# ----------------------------------------------------------------------------- thinning repair
def thin_mask(mask: np.ndarray, min_width_px: float) -> tuple[np.ndarray, int]:
    """Pixels removed by an opening with radius r (paper thinner than ~2r+1 px)."""
    r = _width_radius(min_width_px)
    opened = morph_open(mask, r)
    return mask & ~opened, r


def repair_thin(mask: np.ndarray, min_width_px: float, max_iter: int = 10) -> tuple[np.ndarray, dict[str, Any]]:
    """Locally thicken only regions that are too thin.

    `thin = mask & ~opening(mask, disk(r))`.  Only thin pixels are dilated by r
    and unioned back into the paper.  Thick areas are never touched, so the
    artwork is not globally bloated.  Repeats until the opening is stable.
    """
    cur = mask.copy()
    before_thin, r = thin_mask(cur, min_width_px)
    before_count = int(before_thin.sum())
    added = np.zeros_like(cur)
    iterations = 0
    if float(min_width_px) > 1.05:
        for iterations in range(1, max_iter + 1):
            thin, _ = thin_mask(cur, min_width_px)
            if not thin.any():
                break
            grow = dilate(thin, r) & ~cur
            if not grow.any():
                # Residual isolated thin pixel: grow with one extra pixel ring.
                grow = dilate(thin, r + 1) & ~cur
                if not grow.any():
                    break
            cur |= grow
            added |= grow
        else:
            iterations = max_iter
    after_thin, _ = thin_mask(cur, min_width_px)
    info = {
        "radius_px": r,
        "iterations": iterations,
        "thin_px_before": before_count,
        "thin_px_after": int(after_thin.sum()),
        "thin_ratio_before": float(before_count) / max(1, int(mask.sum())),
        "thin_ratio_after": float(after_thin.sum()) / max(1, int(cur.sum())),
        "thickened_px": int(added.sum()),
    }
    return cur, info


# ----------------------------------------------------------------------------- organic bridging
def _hash01(x: int, y: int, s: int) -> float:
    h = ((x + 1) * 374761393 + (y + 1) * 668265263 + (s + 1) * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h ^= h >> 16
    return float(h & 0xFFFFFFFF) / 4294967296.0


def _outward_normal(mask: np.ndarray, x: int, y: int, fx: float, fy: float) -> tuple[float, float]:
    """Outward unit normal at boundary pixel (x,y): away from local paper centroid."""
    h, w = mask.shape
    sx = sy = sw = 0.0
    x0, x1 = max(0, x - 5), min(w - 1, x + 5)
    y0, y1 = max(0, y - 5), min(h - 1, y + 5)
    patch = mask[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    dx, dy = xx - x, yy - y
    r2 = dx * dx + dy * dy
    weight = np.where((r2 > 0) & (r2 <= 25) & (patch > 0), 1.0 / np.maximum(r2, 1), 0.0)
    sx = float((dx * weight).sum())
    sy = float((dy * weight).sum())
    nx, ny = -sx, -sy
    nl = math.hypot(nx, ny)
    if nl < 1e-5:
        return fx, fy
    return nx / nl, ny / nl


def _sample_even(list_x: np.ndarray, list_y: np.ndarray, cap: int):
    n = len(list_x)
    if n <= cap:
        return list_x, list_y
    idx = np.linspace(0, n - 1, cap).astype(np.int64)
    return list_x[idx], list_y[idx]


@dataclass
class Bridge:
    ax: int
    ay: int
    bx: int
    by: int
    gap: float
    length: float
    r_mid: float
    r_root_a: float
    r_root_b: float
    bow: float
    ctrl: tuple[float, ...]
    samples: list[tuple[float, float, float]] = field(default_factory=list)

    def meta(self) -> dict[str, Any]:
        return {
            "from": [self.ax, self.ay], "to": [self.bx, self.by],
            "gap_px": round(self.gap, 2), "length_px": round(self.length, 2),
            "width_px": round(2 * self.r_mid, 2),
            "width_min_px": round(2 * min(self.r_root_a, self.r_root_b, self.r_mid), 2),
            "width_max_px": round(2 * max(self.r_root_a, self.r_root_b, self.r_mid), 2),
            "bow_px": round(self.bow, 2),
            "ctrl": [round(float(v), 2) for v in self.ctrl],
        }


class _GuideRouter:
    """Optional grey-weighted route between bridge endpoints.

    When the AI artwork / photo has dark strokes in the gap (stems, branches,
    contours), a bridge that follows them looks like an intentional extension of
    the drawing instead of a straight repair patch.  A local Dijkstra minimizes
    length + guide misalignment.  It is only used for longer gaps and falls back
    to the cubic Bézier when the guide gives no useful signal.
    """

    def __init__(self, guide: np.ndarray | None, strength: float = 0.0):
        self.guide = guide
        self.strength = float(strength)

    def route(self, a: tuple[int, int], b: tuple[int, int], margin: int = 28):
        if self.guide is None or self.strength <= 0:
            return None
        H, W = self.guide.shape
        ax, ay = a
        bx, by = b
        x0, x1 = max(0, min(ax, bx) - margin), min(W - 1, max(ax, bx) + margin)
        y0, y1 = max(0, min(ay, by) - margin), min(H - 1, max(ay, by) + margin)
        crop = self.guide[y0:y1 + 1, x0:x1 + 1]
        ch, cw = crop.shape
        if ch < 3 or cw < 3:
            return None
        # cost per pixel: 1 for open background, down to 1-strength along guide strokes
        cost = 1.0 - 0.55 * self.strength * np.clip(crop, 0.0, 1.0)
        sy, sx = ay - y0, ax - x0
        ty, tx = by - y0, bx - x0
        if not (0 <= sy < ch and 0 <= sx < cw and 0 <= ty < ch and 0 <= tx < cw):
            return None
        INF = 1e18
        dist = np.full((ch, cw), INF, dtype=np.float64)
        prev = np.full((ch, cw, 2), -1, dtype=np.int16)
        dist[sy, sx] = 0.0
        pq = [(0.0, sy, sx)]
        nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356)]
        while pq:
            d, y, x = heapq.heappop(pq)
            if d > dist[y, x] + 1e-9:
                continue
            if y == ty and x == tx:
                break
            for dy, dx, step in nbrs:
                ny, nx = y + dy, x + dx
                if 0 <= ny < ch and 0 <= nx < cw:
                    nd = d + step * float(cost[ny, nx])
                    if nd < dist[ny, nx] - 1e-9:
                        dist[ny, nx] = nd
                        prev[ny, nx, 0] = y
                        prev[ny, nx, 1] = x
                        heapq.heappush(pq, (nd, ny, nx))
        if dist[ty, tx] >= INF / 2:
            return None
        # Backtrack
        path = []
        y, x = ty, tx
        while not (y == sy and x == sx):
            path.append((x + x0, y + y0))
            py, px = int(prev[y, x, 0]), int(prev[y, x, 1])
            if py < 0:
                return None
            y, x = py, px
        path.append((sx + x0, sy + y0))
        path.reverse()
        straight = math.hypot(bx - ax, by - ay)
        path_len = sum(math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]) for i in range(1, len(path)))
        # Reject noisy detours: guides may only add a bounded amount of extra length.
        if path_len > max(straight * 1.55 + 6.0, straight + 8.0):
            return None
        return path


def _smooth_polyline(path: list[tuple[int, int]], passes: int = 4) -> np.ndarray:
    """Chaikin corner cutting to turn a grid path into a smooth curve."""
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) < 3:
        return pts
    # Shortcut heavy staircase: keep every k-th point before smoothing.
    if len(pts) > 40:
        idx = np.linspace(0, len(pts) - 1, 40).astype(int)
        pts = pts[np.unique(idx)]
    for _ in range(passes):
        out = [pts[0]]
        for i in range(len(pts) - 1):
            p, q = pts[i], pts[i + 1]
            out.append(0.75 * p + 0.25 * q)
            out.append(0.25 * p + 0.75 * q)
        out.append(pts[-1])
        pts = np.asarray(out)
    return pts


def _embed_inside(mask: np.ndarray, x: float, y: float, nx: float, ny: float, depth: float) -> tuple[float, float, float]:
    """Walk from boundary point (x,y) along inward normal (-nx,-ny) while on paper."""
    H, W = mask.shape
    e = float(depth)
    for _ in range(8):
        px, py = x - nx * e, y - ny * e
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < W and 0 <= iy < H and mask[iy, ix]:
            return px, py, e
        e *= 0.6
        if e < 0.25:
            break
    return float(x), float(y), 0.0


def _cubic_point(p0, p1, p2, p3, t):
    mt = 1.0 - t
    b0, b1, b2, b3 = mt * mt * mt, 3 * mt * mt * t, 3 * mt * t * t, t * t * t
    return (b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
            b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1])


def plan_bridges(mask: np.ndarray, labels: np.ndarray, areas: np.ndarray, label_list: list[int],
                 px_per_mm: float, min_width_px: float, bridge_strength: float = 1.0,
                 guide: np.ndarray | None = None) -> tuple[list[Bridge], list[dict[str, Any]]]:
    """Build organic bridges connecting `label_list` components of `mask`.

    Prim's MST is grown from the largest component over Voronoi-adjacency gap
    candidates.  For each selected edge the endpoint pair maximizes
    `0.82*(thickA+thickB) - 0.85*(extra length)` (organicBridge heuristic),
    then a variable-radius cubic Bézier ribbon with roots embedded in both
    pieces is rasterised at 3x super-sampling.
    """
    H, W = mask.shape
    N = H
    # --- distance transform to paper (half local paper thickness) ---
    dt_paper = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    thick = cv2.dilate(dt_paper, disk(6))
    # --- Voronoi nearest-paper labels for background pixels ---
    dist, (iy, ix) = ndi.distance_transform_edt(~mask, return_distances=True, return_indices=True)
    dist = dist.astype(np.float32)
    near = labels[iy, ix].astype(np.int32)
    near[~mask] = near[~mask]
    pairs: dict[tuple[int, int], dict[str, Any]] = {}

    def add_pair(u: int, v: int, gap: float, ax: int, ay: int, bx: int, by: int):
        if u == v or u <= 0 or v <= 0:
            return
        if u > v:
            u, v = v, u
            ax, ay, bx, by = bx, by, ax, ay
        key = (u, v)
        old = pairs.get(key)
        if old is None or gap < old["gap"]:
            pairs[key] = {"u": u, "v": v, "gap": float(gap), "ax": int(ax), "ay": int(ay), "bx": int(bx), "by": int(by)}

    # Scan the 4 forward neighbour directions of every pixel where nearest labels differ.
    for dy, dx, step in ((0, 1, 1.0), (1, 0, 1.0), (1, -1, 1.41421356), (1, 1, 1.41421356)):
        ys0, ys1 = (0, H - dy)
        xs0, xs1 = (max(0, -dx), min(W, W - dx))
        a = near[ys0:ys1, xs0:xs1]
        b = near[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
        valid = (a > 0) & (b > 0) & (a != b)
        if not valid.any():
            continue
        yy, xx = np.nonzero(valid)
        da = dist[ys0:ys1, xs0:xs1][yy, xx]
        db = dist[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx][yy, xx]
        la = a[yy, xx]
        lb = b[yy, xx]
        # coordinates of nearest paper pixels
        nay = iy[ys0:ys1, xs0:xs1][yy, xx]
        nax = ix[ys0:ys1, xs0:xs1][yy, xx]
        nby = iy[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx][yy, xx]
        nbx = ix[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx][yy, xx]
        gaps = da + db + step
        for j in range(len(yy)):
            add_pair(int(la[j]), int(lb[j]), float(gaps[j]), int(nax[j]), int(nay[j]), int(nbx[j]), int(nby[j]))

    # --- Prim MST from largest piece ---
    start = max(label_list, key=lambda l: int(areas[l]))
    adj: dict[int, list[dict[str, Any]]] = {l: [] for l in label_list}
    for e in pairs.values():
        if e["u"] in adj and e["v"] in adj:
            adj[e["u"]].append(e)
            adj[e["v"]].append(e)
    used = {start}
    heap: list[tuple[float, int, dict[str, Any]]] = []
    counter = 0
    for e in adj[start]:
        heapq.heappush(heap, (e["gap"], counter, e)); counter += 1
    chosen: list[dict[str, Any]] = []
    while heap and len(used) < len(label_list):
        gap, _, e = heapq.heappop(heap)
        ua, va = e["u"] in used, e["v"] in used
        if ua and va:
            continue
        other = e["v"] if ua else e["u"]
        used.add(other)
        chosen.append(e)
        for f in adj[other]:
            if not (f["u"] in used and f["v"] in used):
                heapq.heappush(heap, (f["gap"], counter, f)); counter += 1
    # Fallback for components absent from the Voronoi adjacency graph (rare).
    if len(used) < len(label_list):
        remaining = [l for l in label_list if l not in used]
        boundary = _boundary(mask)
        for l in remaining:
            pts = np.argwhere(boundary & (labels == l))
            if not len(pts):
                continue
            best = None
            for m in list(used):
                up = np.argwhere(boundary & (labels == m))
                if not len(up):
                    continue
                sub = _sample_even(up[:, 1].astype(np.float64), up[:, 0].astype(np.float64), 180)
                qsub = _sample_even(pts[:, 1].astype(np.float64), pts[:, 0].astype(np.float64), 180)
                D = np.hypot(sub[0][:, None] - qsub[0][None, :], sub[1][:, None] - qsub[1][None, :])
                k = np.unravel_index(int(np.argmin(D)), D.shape)
                d = float(D[k])
                if best is None or d < best[0]:
                    best = (d, m, int(sub[0][k[0]]), int(sub[1][k[0]]), int(qsub[0][k[1]]), int(qsub[1][k[1]]))
            if best is not None:
                d, m, ax, ay, bx, by = best
                chosen.append({"u": min(l, m), "v": max(l, m), "gap": d, "ax": ax, "ay": ay, "bx": bx, "by": by})
                used.add(l)

    # --- per-edge geometry ---
    boundary = _boundary(mask)
    # boundary coordinates per selected label only
    boundary_xy: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for e in chosen:
        for l in (e["u"], e["v"]):
            if l not in boundary_xy:
                pts = np.argwhere(boundary & (labels == l))
                boundary_xy[l] = (pts[:, 1].astype(np.float64), pts[:, 0].astype(np.float64))
    width_scale = float(np.clip(0.55 + 0.45 * bridge_strength, 0.5, 1.75))
    min_half = float(min_width_px) / 2.0
    router = _GuideRouter(guide, np.clip((bridge_strength - 0.9) * 0.8, 0.0, 0.75))
    bridges: list[Bridge] = []
    used_guide = 0
    for e in chosen:
        ux, uy = boundary_xy[e["u"]]
        vx, vy = boundary_xy[e["v"]]
        # local windows around the Voronoi collision
        cx, cy = (e["ax"] + e["bx"]) // 2, (e["ay"] + e["by"]) // 2
        R = int(min(400, math.ceil(e["gap"] * 0.9 + 28)))
        lu_x = lu_y = lv_x = lv_y = None
        for _ in range(4):
            m_u = (np.abs(ux - cx) <= R) & (np.abs(uy - cy) <= R)
            m_v = (np.abs(vx - cx) <= R) & (np.abs(vy - cy) <= R)
            if m_u.any() and m_v.any():
                lu_x, lu_y = ux[m_u], uy[m_u]
                lv_x, lv_y = vx[m_v], vy[m_v]
                break
            R = min(512, R * 2)
        if lu_x is None:
            # extremely large gap: use all boundary points (sampled)
            lu_x, lu_y = ux, uy
            lv_x, lv_y = vx, vy
        sux, suy = _sample_even(lu_x, lu_y, 160)
        svx, svy = _sample_even(lv_x, lv_y, 160)
        D = np.hypot(sux[:, None] - svx[None, :], suy[:, None] - svy[None, :])
        dmin = float(D.min())
        slack = min(20.0, max(3.5, dmin * 0.38))
        thick_u = thick[suy.astype(np.int32), sux.astype(np.int32)]
        thick_v = thick[svy.astype(np.int32), svx.astype(np.int32)]
        # comprehensive endpoint score: thickness bonus (attach to strong paper)
        # minus extra bridge length beyond the closest pair.
        val = 0.82 * (np.minimum(thick_u, 9)[:, None] + np.minimum(thick_v, 9)[None, :]) - 0.85 * (D - dmin)
        val = np.where(D <= dmin + slack, val, -1e9)
        ai, bi = np.unravel_index(int(np.argmax(val)), D.shape)
        Ax, Ay = int(round(sux[ai])), int(round(suy[ai]))
        Bx, By = int(round(svx[bi])), int(round(svy[bi]))
        ddx, ddy = Bx - Ax, By - Ay
        dl = math.hypot(ddx, ddy) or 1.0
        Dx, Dy = ddx / dl, ddy / dl
        nAx, nAy = _outward_normal(mask, Ax, Ay, Dx, Dy)
        nBx, nBy = _outward_normal(mask, Bx, By, -Dx, -Dy)
        sA = max(0.0, nAx * Dx + nAy * Dy)
        sB = max(0.0, nBx * -Dx + nBy * -Dy)
        uAx, uAy = Dx + nAx * sA * 0.9, Dy + nAy * sA * 0.9
        ul = math.hypot(uAx, uAy) or 1.0
        uAx, uAy = uAx / ul, uAy / ul
        uBx, uBy = -Dx + nBx * sB * 0.9, -Dy + nBy * sB * 0.9
        ul = math.hypot(uBx, uBy) or 1.0
        uBx, uBy = uBx / ul, uBy / ul
        tA = float(thick[Ay, Ax])
        tB = float(thick[By, Bx])
        # Natural radii (px at 1024): roots slightly thicker where attached.
        rRootA = float(np.clip(0.72 * tA, 2.2, 5.8)) * width_scale
        rRootB = float(np.clip(0.72 * tB, 2.2, 5.8)) * width_scale
        rMid = float(np.clip(1.85 + 0.013 * min(e["gap"], 130.0), 1.9, 3.45)) * width_scale
        rMid = max(rMid, min_half + 0.35)
        rRootA = max(rRootA, rMid)
        rRootB = max(rRootB, rMid)
        rRootA = min(rRootA, max(rMid + 3.2, 6.8 * width_scale))
        rRootB = min(rRootB, max(rMid + 3.2, 6.8 * width_scale))
        # embed roots inside paper along inward normal
        eA = float(np.clip(0.72 * tA, 1.2, 5.5))
        eB = float(np.clip(0.72 * tB, 1.2, 5.5))
        P0x, P0y, eA = _embed_inside(mask, Ax, Ay, nAx, nAy, eA)
        P3x, P3y, eB = _embed_inside(mask, Bx, By, nBx, nBy, eB)
        span = math.hypot(P3x - P0x, P3y - P0y) or 1.0
        r1 = _hash01(Ax, Ay, 7)
        r2 = _hash01(Bx, By, 13)
        r3 = _hash01(Ax + Bx, Ay + By, 29)
        rb = _hash01(Ax * 3 + Bx, Ay * 3 + By, 41)
        c1 = (0.33 + 0.09 * r1)
        c2 = (0.33 + 0.09 * r2)
        bow_gain = float(np.clip(0.65 + 0.35 * bridge_strength, 0.55, 1.45))
        if span > 10 and e["gap"] > 8:
            bow = (1 if r3 < 0.5 else -1) * (0.16 + 0.16 * rb) * min(span, 55.0) * bow_gain
        else:
            bow = (1 if r3 < 0.5 else -1) * (0.055 + 0.085 * rb) * min(span, 190.0) * bow_gain
        px, py = -Dy, Dx
        P1x = P0x + uAx * span * c1 + px * bow
        P1y = P0y + uAy * span * c1 + py * bow
        P2x = P3x + uBx * span * c2 + px * bow * 0.9
        P2y = P3y + uBy * span * c2 + py * bow * 0.9
        r_root_a, r_root_b, r_mid = rRootA, rRootB, rMid

        # --- optional guide-following route for longer gaps ---
        guide_pts = None
        if e["gap"] > 16 and router.strength > 0:
            guide_pts = router.route((Ax, Ay), (Bx, By))
        if guide_pts is not None and len(guide_pts) >= 3:
            pts = _smooth_polyline(guide_pts, passes=4)
            # print path as polyline; radius profile: roots thick, mid thinner
            n = len(pts)
            samples = []
            arc = 0.0
            prev = pts[0]
            for i in range(n):
                t = i / max(1, n - 1)
                w = (1 - t) ** 2.8
                w2 = t ** 2.8
                r = r_mid + (r_root_a - r_mid) * w + (r_root_b - r_mid) * w2
                p = pts[i]
                if i:
                    arc += float(np.hypot(p[0] - prev[0], p[1] - prev[1]))
                samples.append((float(p[0]), float(p[1]), float(r)))
                prev = p
            # mark roots safely inside paper
            for idx in (0, 1):
                samples[idx] = (float(samples[idx][0]), float(samples[idx][1]), r_root_a)
                samples[-1 - idx] = (float(samples[-1 - idx][0]), float(samples[-1 - idx][1]), r_root_b)
            ctrl = (float(pts[0][0]), float(pts[0][1]), float(pts[n // 3][0]), float(pts[n // 3][1]),
                    float(pts[2 * n // 3][0]), float(pts[2 * n // 3][1]), float(pts[-1][0]), float(pts[-1][1]))
            used_guide += 1
            bridges.append(Bridge(Ax, Ay, Bx, By, float(e["gap"]), arc, r_mid, r_root_a, r_root_b, 0.0, ctrl, samples))
            continue

        # --- organic cubic Bézier ribbon ---
        ns = max(10, int(math.ceil((span + abs(bow) * 1.5) / 0.6)))
        samples = []
        arc = 0.0
        prevx, prevy = P0x, P0y
        for j in range(ns + 1):
            t = j / ns
            x, y = _cubic_point((P0x, P0y), (P1x, P1y), (P2x, P2y), (P3x, P3y), t)
            if j:
                arc += math.hypot(x - prevx, y - prevy)
            prevx, prevy = x, y
            w = (1 - t) ** 2.8
            w2 = t ** 2.8
            r = r_mid + (r_root_a - r_mid) * w + (r_root_b - r_mid) * w2
            samples.append((x, y, r))
        bridges.append(Bridge(Ax, Ay, Bx, By, float(e["gap"]), arc, r_mid, r_root_a, r_root_b, bow,
                              (P0x, P0y, P1x, P1y, P2x, P2y, P3x, P3y), samples))
    return bridges, [e for e in chosen]


def _rasterize_bridges(samples: list[tuple[float, float, float]], shape: tuple[int, int], ss: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise variable-radius ribbon(s) with 3x supersampling.

    Returns (ribbon_mask_bool, supersampled_alpha_float at original resolution).
    """
    H, W = shape
    canvas = np.zeros((H * ss, W * ss), dtype=np.uint8)
    for x, y, r in samples:
        cv2.circle(canvas, (int(round(x * ss)), int(round(y * ss))), max(1, int(round(r * ss))), 255, -1, lineType=cv2.LINE_AA)
    small = cv2.resize(canvas.astype(np.float32) / 255.0, (W, H), interpolation=cv2.INTER_AREA)
    return small >= 0.40, small


def plan_and_bridge(mask: np.ndarray, force_connected: bool, px_per_mm: float,
                    min_width_px: float, bridge_strength: float = 1.0,
                    guide: np.ndarray | None = None, max_rounds: int = 3
                    ) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove noise specks, bridge islands (if forced) and return stats/layer."""
    H, W = mask.shape
    t0 = time.time()
    cur = mask.copy()
    removed: list[dict[str, Any]] = []
    bridges: list[Bridge] = []
    layer_total = np.zeros_like(cur)
    rounds = 0
    info: dict[str, Any] = {}
    for rnd in range(max_rounds):
        labels, areas = components(cur, 8)
        ids = [int(i) for i in np.nonzero(areas > 0)[0]]
        if not ids:
            break
        n0 = len(ids)
        main_id = max(ids, key=lambda l: int(areas[l]))
        main = labels == main_id
        dist_main = cv2.distanceTransform((~main).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        gap_to_main = np.full(int(areas.shape[0]), np.inf, dtype=np.float32)
        bg_idx = labels > 0
        np.minimum.at(gap_to_main, labels[bg_idx], dist_main[bg_idx])
        tiny_area = max(18.0, 0.00028 * H * W)       # ~293 px at 1024 => ~19 px diameter
        keep_ids = [main_id]
        for l in ids:
            if l == main_id:
                continue
            area = int(areas[l])
            gap = float(gap_to_main[l]) if np.isfinite(gap_to_main[l]) else 9999.0
            is_speck = area < 12
            is_small = area < tiny_area
            if is_speck or (is_small and gap > 10.0):
                removed.append({"area_px": area, "gap_px": round(gap, 1), "reason": "tiny_noise" if is_speck else "small_far_island"})
                cur[labels == l] = False
            else:
                keep_ids.append(l)
            if not force_connected and is_small and gap > 24.0:
                # without forced connectivity, distant small specks are still noise
                pass
        if not force_connected:
            info = {"before": n0, "after": len(keep_ids), "bridges": 0, "removed": removed, "rounds": rnd}
            break
        if len(keep_ids) <= 1:
            info = {"before": n0, "after": len(keep_ids), "bridges": 0, "removed": removed, "rounds": rnd}
            break
        # rebuild labels compactly (labels unchanged by deletions)
        planned, edges = plan_bridges(cur, labels, areas, keep_ids, px_per_mm, min_width_px, bridge_strength, guide)
        if not planned:
            info = {"before": n0, "after": len(keep_ids), "bridges": 0, "removed": removed, "rounds": rnd}
            break
        round_mask = np.zeros((H, W), dtype=bool)
        for b in planned:
            m, alpha = _rasterize_bridges(b.samples, (H, W), ss=3)
            round_mask |= m
            bridges.append(b)
        added = round_mask & ~cur
        if not added.any():
            info = {"before": n0, "after": len(keep_ids), "bridges": len(bridges), "removed": removed, "rounds": rnd}
            break
        cur |= round_mask
        layer_total |= added
        rounds = rnd + 1
        labels2, areas2 = components(cur, 8)
        n_after = int((areas2 > 0).sum())
        info = {"before": n0, "after": n_after, "bridges": len(bridges), "removed": removed, "rounds": rounds}
        if n_after <= 1:
            break
    labels, areas = components(cur, 8)
    comps_after = int((areas > 0).sum())
    info.update({
        "components_after": comps_after,
        "bridges": len(bridges),
        "bridge_list": [b.meta() for b in bridges],
        "bridge_count_rounds": rounds,
        "bridge_length_px": round(float(sum(b.length for b in bridges)), 2),
        "bridge_width_min_px": round(float(min([2 * min(b.r_root_a, b.r_root_b, b.r_mid) for b in bridges])), 2) if bridges else 0,
        "bridge_width_max_px": round(float(max([2 * max(b.r_root_a, b.r_root_b, b.r_mid) for b in bridges])), 2) if bridges else 0,
        "removed_count": len(removed),
        "removed_area_px": int(sum(r["area_px"] for r in removed)),
        "removed": removed[:30],
        "layer_px": int(layer_total.sum()),
        "ms": round((time.time() - t0) * 1000.0, 1),
    })
    return cur, info


def _boundary(mask: np.ndarray) -> np.ndarray:
    er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask & ~er.astype(bool)


# ----------------------------------------------------------------------------- metrics
def mask_metrics(mask: np.ndarray, px_per_mm: float, min_width_px: float, min_hole_px: float) -> dict[str, Any]:
    labels, areas = components(mask, 8)
    ids = [int(i) for i in np.nonzero(areas > 0)[0]]
    paper_px = int(mask.sum())
    holes = holes_info(mask)
    small = [h for h in holes if h["diameter"] < min_hole_px - 1e-6]
    thin, r = thin_mask(mask, min_width_px)
    thin_px = int(thin.sum())
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    # ridge-based local width sample: distance-transform local maxima inside paper
    dil = cv2.dilate(dt, np.ones((3, 3), dtype=np.uint8))
    ridge = mask & (dt >= dil - 1e-6) & (dt > 0.5)
    ridge_widths = (2.0 * dt[ridge]) / max(px_per_mm, 1e-6)
    width_stats = {}
    if ridge_widths.size:
        width_stats = {
            "sample_count": int(ridge_widths.size),
            "p5_mm": round(float(np.percentile(ridge_widths, 5)), 2),
            "median_mm": round(float(np.median(ridge_widths)), 2),
            "p95_mm": round(float(np.percentile(ridge_widths, 95)), 2),
        }
    hole_diams_mm = [h["diameter"] / max(px_per_mm, 1e-6) for h in holes]
    return {
        "components": len(ids),
        "largest_component_px": int(max(ids, key=lambda l: int(areas[l])) and areas[max(ids, key=lambda l: int(areas[l]))]) if ids else 0,
        "component_areas_px": sorted([int(areas[l]) for l in ids], reverse=True)[:20],
        "paper_px": paper_px,
        "paper_ratio": round(paper_px / float(mask.size), 5),
        "holes": len(holes),
        "small_holes": len(small),
        "min_hole_diameter_mm": round(min(hole_diams_mm), 2) if hole_diams_mm else None,
        "median_hole_diameter_mm": round(float(np.median(hole_diams_mm)), 2) if hole_diams_mm else None,
        "thin_radius_px": r,
        "thin_px": thin_px,
        "thin_ratio": round(thin_px / max(1, paper_px), 5),
        "ridge_width": width_stats,
    }
