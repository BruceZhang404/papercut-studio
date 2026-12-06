"""手写矢量化：二值蒙版 → 亚像素轮廓(marching squares) → Douglas–Peucker → Schneider 三次贝塞尔 → SVG path。"""
from __future__ import annotations

import itertools
import json

import numpy as np
from scipy import ndimage as _ndi

__all__ = ["trace_contours", "simplify_dp", "fit_bezier", "mask_to_path", "vectorize", "mask_to_svg"]

_DEFAULT_SMOOTH = 0.8  # 二值蒙版先做的高斯模糊 sigma（像素），用来抹掉像素台阶
_CORNER_POS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))  # 左上 右上 右下 左下
_EDGE_MID = ((0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5))  # 上 右 下 左
_EDGE_CORNERS = ((0, 1), (1, 2), (3, 2), (0, 3))


def _build_case_table():
    """推导 marching squares 每个 case 的有向线段，方向约定为「纸在行进方向左侧」。"""

    def left_of(a, b):
        ax, ay = _EDGE_MID[a]
        bx, by = _EDGE_MID[b]
        dx, dy = bx - ax, by - ay
        return [k for k in range(4)
                if dx * (_CORNER_POS[k][1] - ay) - dy * (_CORNER_POS[k][0] - ax) > 0]

    def orient(a, b, val, iso):
        left = left_of(a, b)
        nl = sum(val[k] for k in left)
        nr = sum(val) - nl
        if nl > nr:
            return (a, b)
        if nr > nl:
            return (b, a)
        # 平局只出现在鞍点的「中心为镂空」解，此时被隔离的角是纸，应放左边
        return (a, b) if (iso in left) == (val[iso] > 0.5) else (b, a)

    table = {}
    for case in range(1, 15):
        val = [float((case >> k) & 1) for k in range(4)]
        crossed = [e for e in range(4) if val[_EDGE_CORNERS[e][0]] != val[_EDGE_CORNERS[e][1]]]
        if len(crossed) == 2:
            table[case] = ([orient(crossed[0], crossed[1], val, None)], None)
        else:  # 鞍点：中心为纸时左右角连通，否则四角各自独立
            hi = [orient(0, 1, val, 1), orient(2, 3, val, 3)]
            lo = [orient(0, 3, val, 0), orient(1, 2, val, 2)]
            table[case] = (hi, lo)
    return table


_CASE_TABLE = _build_case_table()
_SADDLE = [c for c, (hi, lo) in _CASE_TABLE.items() if lo is not None]


def _as_field(mask):
    """把蒙版统一成 float32 的 [0,1] 场。"""
    a = np.asarray(mask)
    if a.ndim != 2:
        raise ValueError("mask 必须是 HxW 的二维数组")
    if a.dtype == np.uint8:
        a = a.astype(np.float32)
        if a.size and a.max() > 1:
            a /= 255.0
        return a
    return a.astype(np.float32, copy=False)


def _is_soft(a):
    """场里是否存在介于 0 和 1 之间的值（说明已经是模糊场）。"""
    return bool(a.size and ((a > 1e-4) & (a < 1 - 1e-4)).any())


def _upsample(a, s):
    """整数倍放大：可分离 Catmull-Rom 三次插值，保持像素中心对齐。"""
    if s <= 1:
        return a

    def along(x, axis):
        n = x.shape[axis]
        coord = (np.arange(n * s, dtype=np.float64) + 0.5) / s - 0.5
        i = np.floor(coord).astype(np.int64)
        f = (coord - i).astype(np.float32)
        shp = [1, 1]
        shp[axis] = -1
        wm = (-0.5 * f + f * f - 0.5 * f ** 3).reshape(shp)
        w0 = (1.5 * f ** 3 - 2.5 * f * f + 1.0).reshape(shp)
        w1 = (-1.5 * f ** 3 + 2.0 * f * f + 0.5 * f).reshape(shp)
        w2 = (0.5 * f ** 3 - 0.5 * f * f).reshape(shp)
        return (wm * np.take(x, np.clip(i - 1, 0, n - 1), axis)
                + w0 * np.take(x, np.clip(i, 0, n - 1), axis)
                + w1 * np.take(x, np.clip(i + 1, 0, n - 1), axis)
                + w2 * np.take(x, np.clip(i + 2, 0, n - 1), axis))

    return along(along(a, 1), 0).astype(np.float32, copy=False)


def trace_contours(mask: np.ndarray, level: float = 0.5) -> list[np.ndarray]:
    """亚像素 marching squares，返回若干闭合轮廓 (N,2) 的 float32 (x,y)，首尾不重复。

    方向约定：沿轮廓行进时「纸」在左侧，故外轮廓的有向面积（shoelace）为正、孔为负；
    在 y 轴朝下的图像里看起来是外轮廓顺时针、孔逆时针，直接用 evenodd 填充即可。
    """
    P = np.pad(_as_field(mask), 1, mode="constant",
               constant_values=2.0 * level - 1.0 if level < 1.0 else level - 1.0)
    hp, wp = P.shape
    ins = P >= level
    cs = (ins[:-1, :-1].astype(np.uint8) | (ins[:-1, 1:].astype(np.uint8) << 1)
          | (ins[1:, 1:].astype(np.uint8) << 2) | (ins[1:, :-1].astype(np.uint8) << 3))
    n_h = hp * wp

    def eid(r, c, e):  # 局部边 → 全局边 id（水平边在前，竖直边在后）
        base = r * wp + c
        return np.where(e == 0, base, np.where(e == 2, base + wp,
                                               np.where(e == 1, n_h + base + 1, n_h + base)))

    lut_s = np.full(16, -1, np.int8)
    lut_e = np.full(16, -1, np.int8)
    for case, (hi, lo) in _CASE_TABLE.items():
        if lo is None:
            lut_s[case], lut_e[case] = hi[0]
    code = lut_s[cs]
    rr, cc = np.nonzero(code >= 0)
    starts = [eid(rr, cc, code[rr, cc])]
    ends = [eid(rr, cc, lut_e[cs[rr, cc]])]
    for case in _SADDLE:  # 鞍点按中心值二选一
        rr, cc = np.nonzero(cs == case)
        if rr.size == 0:
            continue
        cen = (P[rr, cc] + P[rr, cc + 1] + P[rr + 1, cc + 1] + P[rr + 1, cc]) >= 4.0 * level
        hi, lo = _CASE_TABLE[case]
        for use_hi, segs in ((True, hi), (False, lo)):
            sel = cen == use_hi
            r2, c2 = rr[sel], cc[sel]
            if r2.size == 0:
                continue
            for ea, eb in segs:
                starts.append(eid(r2, c2, ea))
                ends.append(eid(r2, c2, eb))
    starts = np.concatenate(starts)
    ends = np.concatenate(ends)

    nxt = dict(zip(starts.tolist(), ends.tolist()))  # 每条边恰好是某条线段的起点
    seen = bytearray(2 * n_h)
    loops = []
    for s in starts.tolist():
        if seen[s]:
            continue
        cur, loop = s, []
        while not seen[cur]:
            seen[cur] = 1
            loop.append(cur)
            cur = nxt[cur]
        loops.append(loop)
    if not loops:
        return []

    lens = [len(l) for l in loops]
    ids = np.fromiter(itertools.chain.from_iterable(loops), np.int64, sum(lens))
    is_v = ids >= n_h
    x = np.empty(ids.size, np.float32)
    y = np.empty(ids.size, np.float32)
    hid = ids[~is_v]  # 水平边：x 方向插值
    r, c = hid // wp, hid % wp
    a, b = P[r, c], P[r, c + 1]
    x[~is_v] = c + (level - a) / (b - a)
    y[~is_v] = r
    vid = ids[is_v] - n_h  # 竖直边：y 方向插值
    r, c = vid // wp, vid % wp
    a, b = P[r, c], P[r + 1, c]
    x[is_v] = c
    y[is_v] = r + (level - a) / (b - a)
    x -= 1.0
    y -= 1.0  # 去掉 padding 偏移

    out, o = [], 0
    for ln in lens:
        if ln >= 3:
            seg = np.stack([x[o:o + ln], y[o:o + ln]], 1)
            if _signed_area(seg) != 0.0:
                out.append(seg)
        o += ln
    return out


def _signed_area(p):
    """shoelace 有向面积。"""
    q = np.roll(p, -1, axis=0)
    return 0.5 * float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())


def _dp_open(pts, eps):
    """开折线的迭代版 Douglas–Peucker。"""
    n = len(pts)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = pts[a:b + 1]
        d = seg - seg[0]
        ln = d[-1]
        nn = float(ln[0] * ln[0] + ln[1] * ln[1])
        if nn < 1e-18:
            dist = np.hypot(d[:, 0], d[:, 1])
        else:
            proj = d - ((d @ ln) / nn)[:, None] * ln
            dist = np.hypot(proj[:, 0], proj[:, 1])
        i = int(np.argmax(dist))
        if dist[i] > eps:
            keep[a + i] = True
            stack.append((a, a + i))
            stack.append((a + i, b))
    return pts[keep]


def simplify_dp(points: np.ndarray, epsilon: float, closed: bool = True) -> np.ndarray:
    """手写（迭代版）Douglas–Peucker 折线简化，closed=True 时闭环首尾不重复。"""
    pts = np.asarray(points, np.float64)
    n = len(pts)
    if n < 3 or epsilon <= 0:
        return pts.astype(np.float32)
    if not closed:
        return _dp_open(pts, epsilon).astype(np.float32)
    k = int(np.argmax(((pts - pts[0]) ** 2).sum(1)))  # 离起点最远的点当第二个锚点
    if k == 0 or k == n - 1:
        k = n // 2
    a = _dp_open(pts[:k + 1], epsilon)
    b = _dp_open(np.vstack([pts[k:], pts[:1]]), epsilon)
    return np.vstack([a[:-1], b[:-1]]).astype(np.float32)


def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    return np.array([1.0, 0.0]) if n < 1e-12 else v / n


def _tan(arc, at_start, span=2.0):
    """弧端单侧切向：取弧长约 span 处的点求方向。"""
    p = arc if at_start else arc[::-1]
    if len(p) < 2:
        return np.array([1.0, 0.0])
    c = np.cumsum(np.hypot(*np.diff(p, axis=0).T))
    j = min(max(int(np.searchsorted(c, span)) + 1, 1), len(p) - 1)
    return _unit(p[j] - p[0])


def _find_corners(pts, closed, win=3.0, thresh=0.8, sat=1.6):
    """拐角检测：窗口 win 内的转角大于 thresh，且转角不随窗口加倍而增长（说明转折集中）。"""
    n = len(pts)
    if closed:
        ext = np.vstack([pts, pts[:1]])
    else:
        ext = pts
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ext, axis=0).T))])
    total = float(s[-1])
    if total < 8.0 or n < 3:
        return []
    w = min(win, total / 8.0)
    reps = 3 if closed else 1
    P = np.vstack([ext] * reps)
    S = np.concatenate([s + k * total for k in range(reps)])
    idx = np.arange(n)

    def at(t):  # 弧长 t 处的精确插值点
        j = np.clip(np.searchsorted(S, t) - 1, 0, len(S) - 2)
        f = ((t - S[j]) / np.maximum(S[j + 1] - S[j], 1e-12))[:, None]
        return P[j] + (P[j + 1] - P[j]) * f

    def ang(delta):
        tf, tb = S[idx] + delta, S[idx] - delta
        if closed:
            tf = np.where(tf < 0, tf + total, tf)
            tb = np.where(tb < 0, tb + total, tb)
        else:
            tf, tb = np.minimum(tf, total), np.maximum(tb, 0.0)
        a, b = P[idx] - at(tb), at(tf) - P[idx]  # 进入方向与离开方向，夹角即转角
        na, nb = np.hypot(a[:, 0], a[:, 1]), np.hypot(b[:, 0], b[:, 1])
        cos = (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]) / np.maximum(na * nb, 1e-12)
        out = np.arccos(np.clip(cos, -1.0, 1.0))
        out[(na < 1e-9) | (nb < 1e-9)] = 0.0
        return out

    a1, a2 = ang(w), ang(2.0 * w)
    cand = (a1 > thresh) & (a2 < sat * a1)
    if not closed:
        cand[0] = cand[-1] = False
    sel = []
    for i in np.argsort(-a1):  # 非极大值抑制：1 像素内只留转角最大的（拐角处的斜切点要成对保留）
        if not cand[i]:
            continue
        ds = np.abs(S[idx] - S[i])
        if closed:
            ds = np.minimum(ds, total - ds)
        sel.append(int(i))
        cand[ds < 1.0] = False
    return sorted(sel)


def _chord_params(p):
    u = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    return u / u[-1] if u[-1] > 1e-12 else np.linspace(0.0, 1.0, len(p))


def _gen_bezier(p, u, t1, t2):
    """最小二乘求控制点（Schneider 的 generateBezier）。"""
    p0, p3 = p[0], p[-1]
    if len(p) == 2:
        d = float(np.hypot(*(p3 - p0))) / 3.0
        return (p0, p0 + t1 * d, p3 + t2 * d, p3)
    v = 1.0 - u
    b0, b1 = v * v * v, 3.0 * u * v * v
    b2, b3 = 3.0 * u * u * v, u * u * u
    a1 = b1[:, None] * t1[None, :]
    a2 = b2[:, None] * t2[None, :]
    c00, c01, c11 = (a1 * a1).sum(), (a1 * a2).sum(), (a2 * a2).sum()
    tmp = p - (p0[None, :] * (b0 + b1)[:, None] + p3[None, :] * (b2 + b3)[:, None])
    x0, x1 = (a1 * tmp).sum(), (a2 * tmp).sum()
    det = c00 * c11 - c01 * c01
    if abs(det) > 1e-9:
        al1 = (x0 * c11 - x1 * c01) / det
        al2 = (c00 * x1 - c01 * x0) / det
    else:
        al1 = al2 = 0.0
    seg = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1]))
    if not (1e-6 * seg < al1 < 2.0 * seg and 1e-6 * seg < al2 < 2.0 * seg):
        al1 = al2 = seg / 3.0  # 退化或病态时退回 Wu/Barsky 启发式
    return (p0, p0 + t1 * al1, p3 + t2 * al2, p3)


def _reparam(p, u, bez):
    """牛顿迭代重参数化（Schneider 的 reparameterize）。"""
    p0, c1, c2, p3 = bez
    uu, v = u[:, None], 1.0 - u[:, None]
    q = (v ** 3) * p0 + 3 * uu * v * v * c1 + 3 * uu * uu * v * c2 + (uu ** 3) * p3
    q1 = 3 * (v * v * (c1 - p0) + 2 * uu * v * (c2 - c1) + uu * uu * (p3 - c2))
    q2 = 6 * (v * (c2 - 2 * c1 + p0) + uu * (p3 - 2 * c2 + c1))
    diff = q - p
    den = (q1 * q1).sum(1) + (diff * q2).sum(1)
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    return np.clip(u - (diff * q1).sum(1) / den, 0.0, 1.0)


def _max_err(p, bez, u):
    p0, c1, c2, p3 = bez
    uu, v = u[:, None], 1.0 - u[:, None]
    q = (v ** 3) * p0 + 3 * uu * v * v * c1 + 3 * uu * uu * v * c2 + (uu ** 3) * p3
    d = q - p
    dist = np.hypot(d[:, 0], d[:, 1])
    i = int(np.argmax(dist))
    return float(dist[i]), i


def _resample(p, step=2.0):
    """把折线按弧长重采样成近似等距的点，让拟合误差在整条弦上都被检查到。"""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    total = float(s[-1])
    n = int(round(total / step)) + 1
    if n <= 2 or len(p) <= 2:
        return p
    t = np.linspace(0.0, total, n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def _fit_cubic(p, t1, t2, err, out):
    """Schneider 拟合（显式栈，非递归），结果按路径顺序追加到 out。"""
    stack = [(_resample(p), t1, t2, 0)]
    while stack:
        p, t1, t2, depth = stack.pop()
        n = len(p)
        u = _chord_params(p)
        bez = _gen_bezier(p, u, t1, t2)
        e, i = _max_err(p, bez, u)
        if e <= err:
            out.append(bez)
            continue
        if e <= err * 4.0 and n > 3:  # 误差不大时先试重参数化
            for _ in range(4):
                u = _reparam(p, u, bez)
                bez = _gen_bezier(p, u, t1, t2)
                e, i = _max_err(p, bez, u)
                if e <= err:
                    break
            if e <= err:
                out.append(bez)
                continue
        if depth >= 24 or n <= 3:
            out.append(bez)
            continue
        i = min(max(i, 1), n - 2)
        tc = _unit(p[i - 1] - p[i + 1])  # 分裂点切向（指向后）
        stack.append((p[i:], -tc, t2, depth + 1))
        stack.append((p[:i + 1], t1, tc, depth + 1))


def fit_bezier(points: np.ndarray, max_error: float, closed: bool = True) -> list[tuple]:
    """Schneider 算法拟合三次贝塞尔，返回 [(p0, c1, c2, p3), ...]，点为 float32 (x,y)。

    先做拐角检测并在拐角处切分（单侧切向），因此真实尖角保持尖锐、其余部分保持光滑。
    """
    pts = np.asarray(points, np.float64)
    n = len(pts)
    out: list = []
    if closed:
        if n < 3:
            return []
        corners = _find_corners(pts, True)
        if len(corners) >= 1:
            for j, a in enumerate(corners):
                b = corners[(j + 1) % len(corners)]
                arc = pts[a:b + 1] if b > a else np.vstack([pts[a:], pts[:b + 1]])
                if len(arc) >= 2:
                    _fit_cubic(arc, _tan(arc, True), _tan(arc, False), max_error, out)
        else:  # 无拐角：在离起点最远处切成两段，端点用双侧切向保证光滑
            k = int(np.argmax(((pts - pts[0]) ** 2).sum(1)))
            if k == 0:
                k = n // 2
            m = min(max(1, int(round(2.0 / max(_poly_len(pts) / n, 1e-6)))), n - 1)
            t0 = _unit(pts[m % n] - pts[-m])
            tk = _unit(pts[(k + m) % n] - pts[k - m])
            _fit_cubic(pts[:k + 1], t0, -tk, max_error, out)
            _fit_cubic(np.vstack([pts[k:], pts[:1]]), tk, -t0, max_error, out)
    else:
        if n < 2:
            return []
        cuts = [0] + [c for c in _find_corners(pts, False) if 0 < c < n - 1] + [n - 1]
        for a, b in zip(cuts[:-1], cuts[1:]):
            arc = pts[a:b + 1]
            if len(arc) >= 2:
                _fit_cubic(arc, _tan(arc, True), _tan(arc, False), max_error, out)
    return [(np.asarray(a, np.float32), np.asarray(b, np.float32),
             np.asarray(c, np.float32), np.asarray(d, np.float32)) for a, b, c, d in out]


def _poly_len(p):
    return float(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T).sum())


def _prepare(mask, upscale, smooth=None):
    """蒙版 → 用于追踪的连续场（必要时模糊、放大）。"""
    a = _as_field(mask)
    if smooth is None:
        smooth = 0.0 if _is_soft(a) else _DEFAULT_SMOOTH
    if smooth > 0:
        a = _ndi.gaussian_filter(a, smooth, mode="nearest")
    if upscale > 1:
        a = _upsample(a, int(upscale))
    return a


def _trace_scaled(mask, upscale, smooth=None):
    cs = trace_contours(_prepare(mask, upscale, smooth), 0.5)
    if upscale > 1:
        cs = [((c + 0.5) / upscale - 0.5).astype(np.float32) for c in cs]
    return cs


def _fit_all(contours, max_error, simplify):
    """对每条轮廓做 DP + 贝塞尔拟合，返回按轮廓分组的线段列表。"""
    # DP 先滤掉残留的像素台阶；小轮廓按周长收紧容差，否则几个像素的小孔会被拟合得走样
    eps = max_error * 0.75 if simplify is None else simplify
    groups = []
    for c in contours:
        pts = simplify_dp(c, eps, True) if eps > 0 else c
        tol = max_error if simplify is not None else min(max_error, _poly_len(c) / 150.0)
        segs = fit_bezier(pts, tol, True)
        if segs:
            groups.append(segs)
    return groups


def _emit(groups) -> str:
    parts = []
    for segs in groups:
        arr = np.round(np.asarray(segs, np.float64).reshape(-1, 2), 2)
        vals = [f"{x:.2f} {y:.2f}" for x, y in arr.tolist()]
        parts.append("M" + vals[0])
        parts.extend("C" + " ".join(vals[i + 1:i + 4]) for i in range(0, len(vals), 4))
        parts.append("Z")
    return "".join(parts)


def mask_to_path(mask: np.ndarray, max_error: float = 0.6, upscale: int = 1,
                 simplify: float | None = None) -> str:
    """蒙版 → SVG path 数据（多个子路径，需配合 fill-rule="evenodd" 使用）。"""
    return _emit(_fit_all(_trace_scaled(mask, upscale), max_error, simplify))


def _flatten(segs, per=12):
    P = np.asarray(segs, np.float64).reshape(-1, 4, 2)
    t = np.linspace(0.0, 1.0, per + 1)
    v = 1.0 - t
    return ((v ** 3)[None, :, None] * P[:, 0:1] + (3 * t * v * v)[None, :, None] * P[:, 1:2]
            + (3 * t * t * v)[None, :, None] * P[:, 2:3] + (t ** 3)[None, :, None] * P[:, 3:4]
            ).reshape(-1, 2)


def vectorize(mask: np.ndarray, max_error: float = 0.6, upscale: int = 1) -> dict:
    """完整矢量化并给出路径、轮廓数、孔数、刀路总长、包围盒、纸张面积与贝塞尔段数。"""
    contours = _trace_scaled(mask, upscale)
    groups = _fit_all(contours, max_error, None)
    cut = area = 0.0
    n_seg = holes = 0
    x0 = y0 = np.inf
    x1 = y1 = -np.inf
    for segs in groups:
        poly = _flatten(segs)
        n_seg += len(segs)
        d = np.diff(np.vstack([poly, poly[:1]]), axis=0)
        cut += float(np.hypot(d[:, 0], d[:, 1]).sum())
        a = _signed_area(poly)
        area += a
        holes += a < 0
        x0, y0 = min(x0, float(poly[:, 0].min())), min(y0, float(poly[:, 1].min()))
        x1, y1 = max(x1, float(poly[:, 0].max())), max(y1, float(poly[:, 1].max()))
    if not groups:
        x0 = y0 = x1 = y1 = 0.0
    return {"path": _emit(groups), "contours": len(groups), "holes": holes, "cut_length": cut,
            "bbox": (x0, y0, x1, y1), "area": area, "points": n_seg}


def mask_to_svg(mask: np.ndarray, size_px: int | None = None, color: str = "#C8102E",
                background: str | None = None, max_error: float = 0.6, upscale: int = 1,
                metadata: dict | None = None) -> str:
    """生成独立可用的 SVG 文档字符串（坐标与蒙版像素坐标一致）。"""
    h, w = mask.shape[:2]
    info = vectorize(mask, max_error=max_error, upscale=upscale)
    size = f' width="{size_px}" height="{size_px}"' if size_px else f' width="{w}" height="{h}"'
    bg = f'<rect x="-0.5" y="-0.5" width="{w}" height="{h}" fill="{background}"/>' if background else ""
    meta = ""
    if metadata:
        txt = json.dumps(metadata, ensure_ascii=False).replace("&", "&amp;").replace("<", "&lt;")
        meta = f"<metadata>{txt}</metadata>"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-0.5 -0.5 {w} {h}"{size} '
            f'preserveAspectRatio="xMidYMid meet">{meta}{bg}'
            f'<path fill="{color}" fill-rule="evenodd" d="{info["path"]}"/></svg>')
