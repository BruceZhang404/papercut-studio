"""镂空纹样生成器：基于距离场与中轴的程序化传统剪纸纹样。

约定与项目一致：蒙版为 HxW，1/255 表示"有纸"，0 表示"镂空"。
所有采样与布局逻辑（泊松盘、SDF 梯度定向、等距内缩轮廓重采样、中轴行走）
均在本文件内手工实现，只依赖 numpy / scipy.ndimage / cv2 的基础栅格化。
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage as ndi

__all__ = ["MOTIF_TYPES", "MOTIF_INFO", "apply_hollow"]

# --------------------------------------------------------------------------
# 纹样词表
# --------------------------------------------------------------------------

MOTIF_TYPES: tuple[str, ...] = (
    "sawtooth", "crescent", "dot", "drop", "diamond", "star", "petal",
    "slit", "swirl", "wave", "stripe", "lattice", "crackle",
)

MOTIF_INFO: dict = {
    "sawtooth": {
        "label": "锯齿纹",
        "desc": "沿轮廓逐圈内缩的尖三角齿，形如毛发羽毛",
        "defaults": dict(spacing=13.0, size=11.0, margin=4.0, thickness_ratio=0.85,
                         angle_mode="gradient", angle=0.0, jitter=0.0),
    },
    "crescent": {
        "label": "月牙纹",
        "desc": "月牙形切口，默认沿中轴串联并垂直于中轴",
        "defaults": dict(spacing=32.0, size=30.0, margin=5.0, thickness_ratio=0.62,
                         angle_mode="gradient", angle=0.0, jitter=0.0, placement="medial"),
    },
    "dot": {
        "label": "圆点纹",
        "desc": "均匀分布的圆孔",
        "defaults": dict(spacing=17.0, size=8.0, margin=4.0, thickness_ratio=0.5,
                         angle_mode="gradient", angle=0.0, jitter=0.25),
    },
    "drop": {
        "label": "水滴纹",
        "desc": "尖头圆腹的水滴形切口，尖端指向形体内部",
        "defaults": dict(spacing=22.0, size=20.0, margin=4.0, thickness_ratio=0.6,
                         angle_mode="gradient", angle=0.0, jitter=0.15),
    },
    "diamond": {
        "label": "菱形纹",
        "desc": "菱形孔，长轴垂直于最近轮廓",
        "defaults": dict(spacing=24.0, size=21.0, margin=4.0, thickness_ratio=0.6,
                         angle_mode="gradient", angle=0.0, jitter=0.1),
    },
    "star": {
        "label": "星形纹",
        "desc": "五角星形孔，一个角指向形体内部",
        "defaults": dict(spacing=30.0, size=24.0, margin=4.0, thickness_ratio=0.62,
                         angle_mode="gradient", angle=0.0, jitter=0.1, points=5),
    },
    "petal": {
        "label": "柳叶纹",
        "desc": "两头尖的柳叶/花瓣形切口",
        "defaults": dict(spacing=20.0, size=22.0, margin=4.0, thickness_ratio=0.75,
                         angle_mode="gradient", angle=0.0, jitter=0.15),
    },
    "slit": {
        "label": "细缝纹",
        "desc": "细长圆头缝线，默认顺着轮廓方向排列",
        "defaults": dict(spacing=14.0, size=16.0, margin=4.0, thickness_ratio=0.7,
                         angle_mode="tangent", angle=0.0, jitter=0.1),
    },
    "swirl": {
        "label": "涡旋纹",
        "desc": "螺旋形切口，由粗到细向外旋出",
        "defaults": dict(spacing=38.0, size=36.0, margin=5.0, thickness_ratio=0.78,
                         angle_mode="random", angle=0.0, jitter=0.1, turns=1.75),
    },
    "wave": {
        "label": "水波纹",
        "desc": "横贯形体的波浪形细缝",
        "defaults": dict(spacing=17.0, size=54.0, margin=4.0, thickness_ratio=0.5,
                         angle_mode="fixed", angle=18.0, jitter=0.0,
                         amplitude=7.0, line_width=3.4),
    },
    "stripe": {
        "label": "平行条纹",
        "desc": "按 angle 方向排列的平行细缝",
        "defaults": dict(spacing=15.0, size=15.0, margin=4.0, thickness_ratio=0.5,
                         angle_mode="fixed", angle=45.0, jitter=0.0, line_width=5.0),
    },
    "lattice": {
        "label": "网格纹",
        "desc": "斜向菱形孔构成的网格，线条为纸",
        "defaults": dict(spacing=21.0, size=3.4, margin=4.0, thickness_ratio=0.6,
                         angle_mode="fixed", angle=45.0, jitter=0.0),
    },
    "crackle": {
        "label": "冰裂纹",
        "desc": "泰森多边形格子镂空，留下连通的细纸线",
        "defaults": dict(spacing=30.0, size=2.6, margin=4.0, thickness_ratio=0.6,
                         angle_mode="gradient", angle=0.0, jitter=0.0),
    },
}

# 最小留边：任何切口与已有边缘之间至少保留这么多像素，保证轮廓不断
_MIN_MARGIN = 2.0
# 相邻切口之间至少保留的纸缝
_MIN_GAP = 2.0
# 超采样倍数（抗锯齿）
_SS = 3
# 小于该面积的孤岛视为抗锯齿碎屑
_SPECK_AREA = 16

_STRUCT8 = np.ones((3, 3), np.int8)
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.int8)


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------

def _as_float(mask) -> np.ndarray:
    """把任意 0/1、0/255 的蒙版统一成 float32 的 [0,1]。"""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError("mask 必须是 HxW 二维数组")
    f = m.astype(np.float32)
    if m.dtype == np.uint8 or float(f.max()) > 1.5:
        f = f / 255.0
    return np.clip(f, 0.0, 1.0)


class _Params:
    """合并默认值后的参数表（未显式给出的 spacing/size 会随图像尺寸等比放大）。"""

    #: 这些默认值按图像尺度缩放，保证大图上的纹样不会细碎
    _SCALED = ("spacing", "size", "amplitude", "line_width")

    def __init__(self, params: dict | None, shape: tuple[int, int] = (420, 420)):
        p = dict(params or {})
        self.type = str(p.get("type", "sawtooth"))
        if self.type not in MOTIF_TYPES:
            raise ValueError(f"未知的纹样类型: {self.type}")
        d = dict(MOTIF_INFO[self.type]["defaults"])
        scale = float(np.clip(max(shape) / 420.0, 0.5, 8.0))
        for k in self._SCALED:
            if k in d and k not in p:
                d[k] = d[k] * scale
        self.scale = scale
        self.spacing = float(p.get("spacing", d["spacing"]))
        self.size = float(p.get("size", d["size"]))
        self.margin = max(_MIN_MARGIN, float(p.get("margin", d["margin"])))
        self.thickness_ratio = float(np.clip(p.get("thickness_ratio", d["thickness_ratio"]), 0.05, 1.0))
        self.angle_mode = str(p.get("angle_mode", d["angle_mode"]))
        if self.angle_mode not in ("gradient", "tangent", "fixed", "random"):
            raise ValueError(f"未知的 angle_mode: {self.angle_mode}")
        self.angle = float(p.get("angle", d["angle"]))
        self.jitter = float(np.clip(p.get("jitter", d["jitter"]), 0.0, 1.0))
        self.seed = int(p.get("seed", 0))
        self.region = p.get("region", None)
        self.keep_connected = bool(p.get("keep_connected", True))
        self.placement = str(p.get("placement", d.get("placement", "scatter")))
        # 各类型自选的附加参数
        self.extra = {k: p[k] for k in ("points", "turns", "amplitude", "line_width",
                                        "wavelength", "min_len", "max_side")
                      if k in p}
        for k in ("amplitude", "line_width"):
            if k not in self.extra and k in d:
                self.extra[k] = d[k]


class _Ctx:
    """一次镂空计算中共享的场数据。"""

    def __init__(self, paper_f: np.ndarray, P: _Params):
        self.P = P
        self.H, self.W = paper_f.shape
        self.paper_f = paper_f
        self.paper = paper_f >= 0.5
        # 到最近"非纸"像素的距离 = 局部纸张半厚
        self.dt = ndi.distance_transform_edt(self.paper).astype(np.float32)
        self.margin = P.margin
        # 允许下刀的软掩码：dt 至少为 margin 的地方才允许有孔
        self.allowed = np.clip(self.dt - P.margin + 0.5, 0.0, 1.0).astype(np.float32)
        if P.region is not None:
            r = _as_float(P.region)
            if r.shape != paper_f.shape:
                raise ValueError("region 尺寸必须与 mask 一致")
            self.region = (r >= 0.5).astype(np.float32)
        else:
            self.region = None
        self.rng = np.random.default_rng(P.seed)
        self._grad_cache: dict = {}
        self.gap = _MIN_GAP

    # -- 采样 -------------------------------------------------------------
    def dt_at(self, x: float, y: float) -> float:
        xi = int(min(max(x, 0.0), self.W - 1.0))
        yi = int(min(max(y, 0.0), self.H - 1.0))
        return float(self.dt[yi, xi])

    def region_at(self, x: float, y: float) -> bool:
        if self.region is None:
            return True
        xi = int(min(max(x, 0.0), self.W - 1.0))
        yi = int(min(max(y, 0.0), self.H - 1.0))
        return bool(self.region[yi, xi] >= 0.5)

    def grad(self, sigma: float = 1.5):
        """平滑后的距离场梯度（指向形体内部）；大 sigma 时降采样计算再放大。"""
        key = round(float(sigma), 2)
        if key not in self._grad_cache:
            if key > 2.5:
                f = max(1, int(key // 2))
                sw, sh = max(2, self.W // f), max(2, self.H // f)
                small = cv2.resize(self.dt, (sw, sh), interpolation=cv2.INTER_AREA)
                sm = ndi.gaussian_filter(small, key / f)
                gy, gx = np.gradient(sm)
                gx = cv2.resize(gx.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
                gy = cv2.resize(gy.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            else:
                sm = ndi.gaussian_filter(self.dt, key) if key > 0.3 else self.dt
                gy, gx = np.gradient(sm)
                gx = gx.astype(np.float32)
                gy = gy.astype(np.float32)
            self._grad_cache[key] = (gx, gy)
        return self._grad_cache[key]

    def normal_at(self, x: float, y: float, sigma: float = 1.5):
        """(x,y) 处的单位内法向；梯度退化时返回 None。"""
        gx, gy = self.grad(sigma)
        xi = int(min(max(x, 0.0), self.W - 1.0))
        yi = int(min(max(y, 0.0), self.H - 1.0))
        vx, vy = float(gx[yi, xi]), float(gy[yi, xi])
        n = math.hypot(vx, vy)
        if n < 1e-3:
            return None
        return vx / n, vy / n

    def angle_at(self, x: float, y: float, sigma: float) -> float:
        """按 angle_mode 给出纹样主轴方向（弧度）。"""
        mode = self.P.angle_mode
        if mode == "fixed":
            return math.radians(self.P.angle)
        if mode == "random":
            return float(self.rng.uniform(0.0, 2.0 * math.pi))
        n = self.normal_at(x, y, sigma)
        if n is None:
            return float(self.rng.uniform(0.0, math.pi))
        a = math.atan2(n[1], n[0])
        return a if mode == "gradient" else a + math.pi / 2.0


class _Item:
    """一个待镂空的纹样单元：多边形（绝对坐标）或现成的软掩码块。"""

    __slots__ = ("polys", "patch", "group")

    def __init__(self, polys=None, patch=None, group=0):
        self.polys = polys
        self.patch = patch
        self.group = group


# --------------------------------------------------------------------------
# 泊松盘采样（手工实现：网格加速 + 随机顺序投点）
# --------------------------------------------------------------------------

def _poisson_disk(valid: np.ndarray, r: float, rng: np.random.Generator, k: int = 12) -> np.ndarray:
    """在 valid 区域内做泊松盘采样，返回 (N,2) 的 (x,y) 浮点坐标。"""
    H, W = valid.shape
    r = max(float(r), 1.0)
    cell = r / math.sqrt(2.0)
    gw = int(W / cell) + 1
    gh = int(H / cell) + 1
    pad = 2
    gwid = gw + 2 * pad
    grid = [-1] * (gwid * (gh + 2 * pad))
    offs = [dy * gwid + dx for dy in range(-2, 3) for dx in range(-2, 3)]
    r2 = r * r
    px: list = []
    py: list = []

    ys, xs = np.nonzero(valid)
    if len(ys) == 0:
        return np.zeros((0, 2), np.float32)
    order = rng.permutation(len(ys))
    si = 0
    n_valid = len(ys)

    def try_insert(x: float, y: float) -> bool:
        gx = int(x / cell) + pad
        gy = int(y / cell) + pad
        base = gy * gwid + gx
        for o in offs:
            j = grid[base + o]
            if j >= 0:
                dx = px[j] - x
                dy = py[j] - y
                if dx * dx + dy * dy < r2:
                    return False
        grid[base] = len(px)
        px.append(x)
        py.append(y)
        return True

    active: list = []
    two_pi = 2.0 * math.pi
    max_seed = 200 + 40 * max(1, n_valid // int(r * r + 1))
    seeds = 0
    while True:
        if not active:
            # 找一个尚未被覆盖的种子点
            found = False
            while si < n_valid and seeds < max_seed:
                i = order[si]
                si += 1
                seeds += 1
                if try_insert(float(xs[i]) + 0.5, float(ys[i]) + 0.5):
                    active.append(len(px) - 1)
                    found = True
                    break
            if not found:
                break
            continue
        p = int(rng.integers(len(active)))
        idx = active[p]
        x0, y0 = px[idx], py[idx]
        placed = False
        for _ in range(k):
            a = float(rng.uniform(0.0, two_pi))
            d = float(rng.uniform(r, 2.0 * r))
            x = x0 + d * math.cos(a)
            y = y0 + d * math.sin(a)
            if 0.0 <= x < W and 0.0 <= y < H and valid[int(y), int(x)] and try_insert(x, y):
                active.append(len(px) - 1)
                placed = True
                break
        if not placed:
            active[p] = active[-1]
            active.pop()
    return np.stack([np.asarray(px, np.float32), np.asarray(py, np.float32)], 1)


class _Grid:
    """带半径的粗网格索引，用于切口之间的最小间隔检测。"""

    def __init__(self, cell: float):
        self.cell = max(1.0, float(cell))
        self.d: dict = {}

    def _key(self, x: float, y: float):
        return (int(y / self.cell), int(x / self.cell))

    def conflict(self, x: float, y: float, r: float, gap: float) -> bool:
        cy, cx = int(y / self.cell), int(x / self.cell)
        for yy in range(cy - 2, cy + 3):
            for xx in range(cx - 2, cx + 3):
                for (qx, qy, qr) in self.d.get((yy, xx), ()):
                    lim = r + qr + gap
                    if (qx - x) ** 2 + (qy - y) ** 2 < lim * lim:
                        return True
        return False

    def add(self, x: float, y: float, r: float) -> None:
        self.d.setdefault(self._key(x, y), []).append((x, y, r))


# --------------------------------------------------------------------------
# 曲线工具：等弧长重采样 / 平滑 / 轮廓内缩
# --------------------------------------------------------------------------

def _smooth_closed(pts: np.ndarray, k: int = 4) -> np.ndarray:
    n = len(pts)
    if n < 2 * k + 3:
        return pts
    pad = np.concatenate([pts[-k:], pts, pts[:k]])
    ker = np.ones(2 * k + 1, np.float32) / (2 * k + 1)
    return np.stack([np.convolve(pad[:, i], ker, "valid") for i in (0, 1)], 1).astype(np.float32)


def _smooth_open(pts: np.ndarray, k: int = 3) -> np.ndarray:
    n = len(pts)
    if n < 2 * k + 3:
        return pts
    pad = np.concatenate([np.repeat(pts[:1], k, 0), pts, np.repeat(pts[-1:], k, 0)])
    ker = np.ones(2 * k + 1, np.float32) / (2 * k + 1)
    return np.stack([np.convolve(pad[:, i], ker, "valid") for i in (0, 1)], 1).astype(np.float32)


def _resample_closed(pts: np.ndarray, step: float, phase: float = 0.0) -> np.ndarray:
    """闭合折线按弧长等距重采样。"""
    sm = _smooth_closed(pts)
    if len(sm) < 3:
        return sm
    seg = np.hypot(np.diff(sm[:, 0]), np.diff(sm[:, 1]))
    d = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(d[-1] + math.hypot(*(sm[0] - sm[-1])))
    if total < step * 0.6:
        return np.zeros((0, 2), np.float32)
    n = max(1, int(round(total / step)))
    t = (np.arange(n) + phase) * (total / n)
    smc = np.vstack([sm, sm[:1]])
    dc = np.concatenate([d, [total]])
    return np.stack([np.interp(t, dc, smc[:, 0]), np.interp(t, dc, smc[:, 1])], 1).astype(np.float32)


def _resample_open(pts: np.ndarray, step: float):
    """开放折线按弧长等距重采样，返回 [(x, y, tx, ty)]（含单位切向）。"""
    sm = _smooth_open(pts)
    if len(sm) < 2:
        return []
    seg = np.hypot(np.diff(sm[:, 0]), np.diff(sm[:, 1]))
    d = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(d[-1])
    if total < step * 0.5:
        return []
    n = max(1, int(round(total / step)))
    t = (np.arange(n) + 0.5) * (total / n)
    x = np.interp(t, d, sm[:, 0])
    y = np.interp(t, d, sm[:, 1])
    e = max(1.0, step * 0.5)
    xa = np.interp(np.clip(t - e, 0, total), d, sm[:, 0])
    ya = np.interp(np.clip(t - e, 0, total), d, sm[:, 1])
    xb = np.interp(np.clip(t + e, 0, total), d, sm[:, 0])
    yb = np.interp(np.clip(t + e, 0, total), d, sm[:, 1])
    tx, ty = xb - xa, yb - ya
    nrm = np.maximum(np.hypot(tx, ty), 1e-6)
    return [(float(x[i]), float(y[i]), float(tx[i] / nrm[i]), float(ty[i] / nrm[i])) for i in range(n)]


def _level_contours(dt: np.ndarray, level: float):
    """距离场等值线 = 轮廓的等距内缩曲线。"""
    m = (dt >= level).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(np.float32) for c in cs if len(c) >= 6]


# --------------------------------------------------------------------------
# 纹样形状（局部坐标：x 为纹样主轴方向，单位为像素）
# --------------------------------------------------------------------------

def _poly_circle(size: float, n: int = 32) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], 1).astype(np.float32) * (size * 0.5)


def _poly_drop(size: float) -> np.ndarray:
    """水滴：圆腹在 -x，尖端在 +x。"""
    r = size * 0.27
    c = -size * 0.5 + r
    tip = size * 0.5
    d = tip - c
    th = math.asin(min(0.999, r / d))
    a0 = th
    a1 = 2.0 * math.pi - th
    arc = np.linspace(a0, a1, 26)
    pts = np.stack([c + r * np.cos(arc), r * np.sin(arc)], 1)
    return np.vstack([pts, [[tip, 0.0]]]).astype(np.float32)


def _poly_diamond(size: float, ratio: float = 0.62) -> np.ndarray:
    a, b = size * 0.5, size * 0.5 * ratio
    return np.array([[a, 0], [0, b], [-a, 0], [0, -b]], np.float32)


def _poly_star(size: float, points: int = 5, inner: float = 0.42) -> np.ndarray:
    ro, ri = size * 0.5, size * 0.5 * inner
    pts = []
    for i in range(points * 2):
        r = ro if i % 2 == 0 else ri
        a = math.pi * i / points
        pts.append([r * math.cos(a), r * math.sin(a)])
    return np.array(pts, np.float32)


def _arc_through(a: float, b: float, n: int, sign: float = 1.0) -> np.ndarray:
    """过 (±a, 0) 与 (0, sign*b) 的圆弧。"""
    R = (a * a + b * b) / (2.0 * abs(b))
    cy = sign * (abs(b) - R)
    x = np.linspace(-a, a, n)
    y = cy + sign * np.sqrt(np.maximum(R * R - x * x, 0.0))
    return np.stack([x, y], 1)


def _poly_petal(size: float, ratio: float = 0.44) -> np.ndarray:
    """柳叶：两段圆弧围成的尖叶。"""
    a = size * 0.5
    b = size * 0.5 * ratio
    up = _arc_through(a, b, 15, 1.0)
    dn = _arc_through(a, b, 15, -1.0)[::-1]
    return np.vstack([up, dn[1:-1]]).astype(np.float32)


def _poly_slit(size: float, ratio: float = 0.2) -> np.ndarray:
    """圆头细缝。"""
    a = size * 0.5
    r = size * 0.5 * ratio
    r = max(r, 0.9)
    if r >= a:
        return _poly_circle(size * ratio)
    th = np.linspace(-math.pi / 2, math.pi / 2, 9)
    right = np.stack([a - r + r * np.cos(th), r * np.sin(th)], 1)
    left = np.stack([-(a - r) - r * np.cos(th), r * np.sin(th)], 1)
    return np.vstack([right, left]).astype(np.float32)


def _poly_crescent(size: float, b_out: float = 0.35, b_in: float = 0.15) -> np.ndarray:
    """月牙：两角沿 ±x，腹部朝 +y。"""
    a = size * 0.5
    up = _arc_through(a, size * b_out, 21, 1.0)
    dn = _arc_through(a, size * b_in, 21, 1.0)[::-1]
    return np.vstack([up, dn[1:-1]]).astype(np.float32)


def _ribbon(pts: np.ndarray, width, caps: bool = True) -> np.ndarray:
    """把中心线折线加宽成带状多边形（width 可为标量或逐点数组）。"""
    pts = np.asarray(pts, np.float32)
    n = len(pts)
    if n < 2:
        return pts
    w = np.broadcast_to(np.asarray(width, np.float32), (n,)).astype(np.float32)
    tan = np.gradient(pts, axis=0)
    ln = np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-6)
    nx = -tan[:, 1] / ln
    ny = tan[:, 0] / ln
    left = np.stack([pts[:, 0] + nx * w * 0.5, pts[:, 1] + ny * w * 0.5], 1)
    right = np.stack([pts[:, 0] - nx * w * 0.5, pts[:, 1] - ny * w * 0.5], 1)
    if not caps:
        return np.vstack([left, right[::-1]]).astype(np.float32)
    a0 = math.atan2(ny[0], nx[0])
    r0 = w[0] * 0.5
    th = np.linspace(0.0, math.pi, 7)[1:-1]
    # 起点处向后鼓出，终点处向前鼓出（否则多边形会自交）
    cap0 = np.stack([pts[0, 0] + r0 * np.cos(a0 + th), pts[0, 1] + r0 * np.sin(a0 + th)], 1)
    a1 = math.atan2(ny[-1], nx[-1])
    r1 = w[-1] * 0.5
    cap1 = np.stack([pts[-1, 0] + r1 * np.cos(a1 - th), pts[-1, 1] + r1 * np.sin(a1 - th)], 1)
    return np.vstack([left, cap1, right[::-1], cap0]).astype(np.float32)


def _poly_swirl(size: float, turns: float = 1.75) -> np.ndarray:
    """涡旋：一条由粗到细的螺旋带。"""
    r_out = size * 0.5
    r_in = size * 0.085
    th = np.linspace(0.0, 2.0 * math.pi * turns, int(60 * turns) + 8)
    r = r_in + (r_out - r_in) * (th / th[-1])
    # 带宽随半径线性收细，保证纸线宽度大致均匀
    w = size * (0.15 - 0.05 * (th / th[-1]))
    pts = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    return _ribbon(pts, w, caps=True)


def _xform(poly: np.ndarray, cx: float, cy: float, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    out = np.empty_like(poly)
    out[:, 0] = cx + poly[:, 0] * c - poly[:, 1] * s
    out[:, 1] = cy + poly[:, 0] * s + poly[:, 1] * c
    return out


# --------------------------------------------------------------------------
# 栅格化
# --------------------------------------------------------------------------

def _rasterise(polys) -> tuple[int, int, np.ndarray]:
    """把若干多边形超采样填充后缩回原分辨率，返回 (y0, x0, 软掩码)。"""
    allp = np.concatenate(polys, 0)
    H = max(1, int(math.ceil(float(allp[:, 1].max()))) + 1)
    W = max(1, int(math.ceil(float(allp[:, 0].max()))) + 1)
    x0 = int(math.floor(float(allp[:, 0].min()))) - 1
    y0 = int(math.floor(float(allp[:, 1].min()))) - 1
    W = W - x0 + 1
    H = H - y0 + 1
    canvas = np.zeros((H * _SS, W * _SS), np.uint8)
    for p in polys:
        q = np.round((p - np.array([x0, y0], np.float32)) * (_SS * 16.0)).astype(np.int32)
        cv2.fillPoly(canvas, [q], 255, lineType=cv2.LINE_AA, shift=4)
    small = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)
    return y0, x0, small.astype(np.float32) / 255.0


# --------------------------------------------------------------------------
# 中轴（Zhang-Suen 细化 + 骨架图上取最长路径）
# --------------------------------------------------------------------------

def _ascend(dt: np.ndarray, gx: np.ndarray, gy: np.ndarray, x: float, y: float,
            iters: int = 10) -> tuple[float, float]:
    """沿距离场梯度上升，直到落在中轴（脊）上。"""
    H, W = dt.shape
    for _ in range(iters):
        xi = int(min(max(x, 0.0), W - 1.0))
        yi = int(min(max(y, 0.0), H - 1.0))
        vx, vy = float(gx[yi, xi]), float(gy[yi, xi])
        m = math.hypot(vx, vy)
        if m < 0.2:
            break
        nx = x + vx / m
        ny = y + vy / m
        if not (0.0 <= nx < W - 1.0 and 0.0 <= ny < H - 1.0):
            break
        if float(dt[int(round(ny)), int(round(nx))]) <= float(dt[yi, xi]):
            break
        x, y = nx, ny
    return x, y


def _ridge_tangent(gxx: np.ndarray, gxy: np.ndarray, gyy: np.ndarray,
                   x: float, y: float) -> tuple[float, float]:
    """由 Hessian 的较大特征值方向给出脊（沿中轴）的切向。"""
    xi = int(min(max(x, 0.0), gxx.shape[1] - 1.0))
    yi = int(min(max(y, 0.0), gxx.shape[0] - 1.0))
    a, b, c = float(gxx[yi, xi]), float(gxy[yi, xi]), float(gyy[yi, xi])
    l2 = (a + c) * 0.5 + math.sqrt(((a - c) * 0.5) ** 2 + b * b)
    if abs(l2 - c) >= abs(l2 - a):
        vx, vy = l2 - c, b
    else:
        vx, vy = b, l2 - a
    m = math.hypot(vx, vy)
    if m < 1e-9:
        return 1.0, 0.0
    return vx / m, vy / m


def _recentre(dt: np.ndarray, gx: np.ndarray, gy: np.ndarray, x: float, y: float,
              tx: float, ty: float, iters: int = 6) -> tuple[float, float]:
    """只沿垂直于切向的方向做梯度上升，把点拉回脊上而不改变沿脊的位置。"""
    H, W = dt.shape
    for _ in range(iters):
        xi = int(min(max(x, 0.0), W - 1.0))
        yi = int(min(max(y, 0.0), H - 1.0))
        vn = float(gx[yi, xi]) * (-ty) + float(gy[yi, xi]) * tx
        if abs(vn) < 0.2:
            break
        s = 1.0 if vn > 0 else -1.0
        nx = x - ty * s
        ny = y + tx * s
        if not (0.0 <= nx < W - 1.0 and 0.0 <= ny < H - 1.0):
            break
        if float(dt[int(round(ny)), int(round(nx))]) <= float(dt[yi, xi]):
            break
        x, y = nx, ny
    return x, y


def _walk(dt: np.ndarray, gx: np.ndarray, gy: np.ndarray,
          gxx: np.ndarray, gxy: np.ndarray, gyy: np.ndarray,
          x: float, y: float, tx: float, ty: float,
          step: float, max_steps: int = 500) -> list:
    """沿中轴行走：每步先按切向前进，再横向回到脊上。"""
    H, W = dt.shape
    pts = [(x, y)]
    best = float(dt[int(round(y)), int(round(x))])
    for _ in range(max_steps):
        nx = x + tx * step
        ny = y + ty * step
        if not (0.0 <= nx < W - 1.0 and 0.0 <= ny < H - 1.0):
            break
        if float(dt[int(round(ny)), int(round(nx))]) < 1.2:
            break
        ax, ay = _recentre(dt, gx, gy, nx, ny, tx, ty)
        d = math.hypot(ax - x, ay - y)
        if d < 0.35 * step:
            break  # 被拉回原处，说明已到脊的末端
        cur = float(dt[int(round(ay)), int(round(ax))])
        if cur < 0.45 * best:
            break  # 纸厚明显变薄，脊已结束
        best = max(best, cur)
        x, y = ax, ay
        pts.append((x, y))
        # 用脊方向修正切向，保持与当前前进方向同号
        rx, ry = _ridge_tangent(gxx, gxy, gyy, x, y)
        if rx * tx + ry * ty < 0.0:
            rx, ry = -rx, -ry
        if rx * tx + ry * ty > 0.2:
            tx, ty = rx, ry
    return pts


def _medial_paths(paper: np.ndarray, max_side: int = 360, cover: float = 10.0,
                  min_dt: float = 2.0) -> list:
    """提取形体的中轴折线（降采样后做梯度上升 + 脊上行走，再还原坐标）。"""
    H, W = paper.shape
    f = max(1, int(math.ceil(max(H, W) / float(max_side))))
    if f > 1:
        small = cv2.resize(paper.astype(np.uint8) * 255, (max(1, W // f), max(1, H // f)),
                           interpolation=cv2.INTER_AREA) >= 128
    else:
        small = paper.copy()
    sh, sw = small.shape
    dt = ndi.distance_transform_edt(small).astype(np.float32)
    sm = ndi.gaussian_filter(dt, 1.2)
    gy, gx = np.gradient(sm)
    gyy, gyx = np.gradient(gy)
    gxy, gxx = np.gradient(gx)
    rc = max(2.0, cover / f)
    rb = rc * 2.5
    ri_s, ri_b = int(math.ceil(rc)), int(math.ceil(rb))
    yy, xx = np.mgrid[-ri_b:ri_b + 1, -ri_b:ri_b + 1]
    d2 = xx * xx + yy * yy
    disc_s = d2[ri_b - ri_s:ri_b + ri_s + 1, ri_b - ri_s:ri_b + ri_s + 1] <= rc * rc
    disc_b = d2 <= rb * rb
    cov = np.zeros(small.shape, bool)

    def mark(px: float, py: float, big: bool = False) -> None:
        disc, r_int = (disc_b, ri_b) if big else (disc_s, ri_s)
        xi, yi = int(round(px)), int(round(py))
        y0, x0 = yi - r_int, xi - r_int
        y1, x1 = y0 + disc.shape[0], x0 + disc.shape[1]
        ya, xa = max(0, y0), max(0, x0)
        yb, xb = min(sh, y1), min(sw, x1)
        if yb > ya and xb > xa:
            cov[ya:yb, xa:xb] |= disc[ya - y0:yb - y0, xa - x0:xb - x0]

    paths = []
    step = max(1.0, 2.0 / f)
    for _ in range(200):
        cand = np.where(small & ~cov, dt, 0.0)
        idx = int(cand.argmax())
        if float(cand.flat[idx]) < min_dt:
            break
        y0, x0 = divmod(idx, sw)
        ax, ay = _ascend(dt, gx, gy, float(x0), float(y0))
        if cov[int(round(ay)), int(round(ax))]:
            # 这条支路已经被已有的中轴覆盖，把周围一大片标掉免得反复试探
            mark(float(x0), float(y0), big=True)
            mark(ax, ay, big=True)
            continue
        tx, ty = _ridge_tangent(gxx, gxy, gyy, ax, ay)
        fwd = _walk(dt, gx, gy, gxx, gxy, gyy, ax, ay, tx, ty, step)
        bwd = _walk(dt, gx, gy, gxx, gxy, gyy, ax, ay, -tx, -ty, step)
        path = bwd[::-1] + fwd[1:]
        for px, py in path:
            mark(px, py)
        if len(path) >= 3:
            paths.append(np.array(path, np.float32))
    out = []
    for p in paths:
        q = _smooth_open((p + 0.5) * f, k=2)
        if len(q) >= 2:
            out.append(q)
    return out


# --------------------------------------------------------------------------
# 各类纹样的布局
# --------------------------------------------------------------------------

def _scatter(ctx: _Ctx, poly_fn, r_frac: float = 1.0) -> list:
    """泊松盘布点 + 按局部纸厚自适应尺寸 + 最小间隔约束。"""
    P = ctx.P
    size = P.size
    gap = ctx.gap
    r_cap = max(1.0, (P.spacing - gap) * 0.5)
    r_min = max(1.1, 0.32 * size * 0.5)
    need = P.margin + r_min
    valid = (ctx.dt >= need)
    if ctx.region is not None:
        valid &= ctx.region >= 0.5
    valid = valid & ctx.paper
    pts = _poisson_disk(valid, P.spacing, ctx.rng)
    grid = _Grid(P.spacing / math.sqrt(2.0))
    sigma = min(12.0, max(1.5, 0.3 * size))
    items = []
    jit = P.jitter * 0.5 * P.spacing
    for x, y in pts:
        x = float(x)
        y = float(y)
        if jit > 0:
            a = float(ctx.rng.uniform(0.0, 2.0 * math.pi))
            d = float(ctx.rng.uniform(0.0, jit))
            x += d * math.cos(a)
            y += d * math.sin(a)
        if not (0 <= x < ctx.W and 0 <= y < ctx.H):
            continue
        if not ctx.region_at(x, y):
            continue
        d = ctx.dt_at(x, y)
        r = min(size * 0.5 * r_frac, r_cap, P.thickness_ratio * d, d - P.margin)
        if r < r_min:
            continue
        if grid.conflict(x, y, r, gap):
            continue
        grid.add(x, y, r)
        ang = ctx.angle_at(x, y, sigma)
        items.append(_Item(polys=[_xform(poly_fn(2.0 * r), x, y, ang)]))
    return items


def _gen_sawtooth(ctx: _Ctx) -> list:
    """锯齿纹：沿距离场等值线（等距内缩轮廓）排布尖三角。"""
    P = ctx.P
    pitch = max(4.0, P.spacing)
    tooth = max(3.0, P.size)
    ring_gap = max(2.0, 0.42 * pitch)
    base_w = pitch * 0.78
    items = []
    level = P.margin + 1.0
    max_dt = float(ctx.dt.max())
    k = 0
    while level + tooth * 0.7 <= max_dt and k < 40:
        phase = 0.5 if (k % 2) else 0.0
        for cnt in _level_contours(ctx.dt, level):
            for x, y in _resample_closed(cnt, pitch, phase):
                n = ctx.normal_at(float(x), float(y), 1.5)
                if n is None:
                    continue
                # 牛顿迭代，把采样点拉回到精确的等距线上
                x = float(x) + (level - ctx.dt_at(float(x), float(y))) * n[0]
                y = float(y) + (level - ctx.dt_at(float(x), float(y))) * n[1]
                if not (0 <= x < ctx.W and 0 <= y < ctx.H):
                    continue
                # 尖端处仍需有足够"进深"，否则说明快到中轴了
                ax = x + n[0] * tooth
                ay = y + n[1] * tooth
                room = ctx.dt_at(ax, ay) - level
                h = min(tooth, 2.0 * P.thickness_ratio * max(room, 0.0))
                if h < max(2.5, 0.4 * tooth):
                    continue
                ax = x + n[0] * h
                ay = y + n[1] * h
                tx, ty = -n[1], n[0]
                hw = base_w * 0.5 * (0.6 + 0.4 * h / tooth)
                tri = np.array([
                    [x - tx * hw, y - ty * hw],
                    [x + tx * hw, y + ty * hw],
                    [ax, ay],
                ], np.float32)
                items.append(_Item(polys=[tri]))
        level += tooth + ring_gap
        k += 1
    return items


def _gen_crescent(ctx: _Ctx) -> list:
    """月牙纹：默认沿中轴串联、垂直于中轴；也可改为散点布局。"""
    P = ctx.P
    if P.placement != "medial":
        return _scatter(ctx, lambda s: _poly_crescent(s))
    gap = ctx.gap
    r_cap = max(1.0, (P.spacing - gap) * 0.5)
    r_min = max(1.6, 0.3 * P.size * 0.5)
    grid = _Grid(P.spacing / math.sqrt(2.0))
    items = []
    for path in _medial_paths(ctx.paper, max_side=int(P.extra.get("max_side", 360)),
                              cover=max(4.0, P.spacing * 0.8)):
        for x, y, tx, ty in _resample_open(path, P.spacing):
            d = ctx.dt_at(x, y)
            r = min(P.size * 0.5, r_cap, P.thickness_ratio * d, d - P.margin)
            if r < r_min:
                continue
            if grid.conflict(x, y, r, gap):
                continue
            grid.add(x, y, r)
            ang = math.atan2(ty, tx) + math.pi / 2.0
            if P.angle_mode == "fixed":
                ang = math.radians(P.angle)
            elif P.angle_mode == "random":
                ang = float(ctx.rng.uniform(0.0, 2.0 * math.pi))
            items.append(_Item(polys=[_xform(_poly_crescent(2.0 * r), x, y, ang)]))
    return items


def _gen_line_pattern(ctx: _Ctx, wavy: bool) -> list:
    """水波纹 / 平行条纹：按 angle 方向生成一组平行（波浪）细缝。"""
    P = ctx.P
    ang = math.radians(P.angle if P.angle_mode == "fixed" else P.angle)
    spacing = max(4.0, P.spacing)
    lw = float(P.extra.get("line_width", max(2.0, min(8.0, 0.3 * spacing))))
    if wavy:
        wl = max(8.0, float(P.extra.get("wavelength", P.size)))
        amp = float(P.extra.get("amplitude", 0.4 * spacing))
    else:
        wl, amp = 1.0, 0.0
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux
    R = math.hypot(ctx.W, ctx.H) * 0.5 + 4.0
    step = 0.5
    s = np.arange(-R, R, step, dtype=np.float32)
    need = P.margin + lw * 0.5 + 0.6
    cx0, cy0 = ctx.W * 0.5, ctx.H * 0.5
    items = []
    t = -R
    while t <= R:
        off = t + (amp * np.sin(2.0 * math.pi * s / wl) if amp else 0.0)
        xs = cx0 + s * ux + off * nx
        ys = cy0 + s * uy + off * ny
        xi = np.clip(xs.astype(np.int32), 0, ctx.W - 1)
        yi = np.clip(ys.astype(np.int32), 0, ctx.H - 1)
        ok = (xs >= 0) & (xs < ctx.W - 1) & (ys >= 0) & (ys < ctx.H - 1)
        ok &= ctx.dt[yi, xi] >= need
        if ctx.region is not None:
            ok &= ctx.region[yi, xi] >= 0.5
        # 找出连续的有效段
        d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
        starts = np.nonzero(d == 1)[0]
        ends = np.nonzero(d == -1)[0]
        for a, b in zip(starts, ends):
            if (b - a) * step < max(6.0, 1.5 * lw):
                continue
            sel = np.arange(a, b, 2)
            pts = np.stack([xs[sel], ys[sel]], 1)
            if len(pts) < 3:
                continue
            items.append(_Item(polys=[_ribbon(pts, lw, caps=True)]))
        t += spacing
    return items


def _gen_lattice(ctx: _Ctx) -> list:
    """网格纹：斜向菱形孔阵列。"""
    P = ctx.P
    pitch = max(6.0, P.spacing)
    line = max(1.6, P.size)
    ang = math.radians(P.angle)
    a = max(1.0, (pitch - line) * 0.5)  # 菱形半对角线 = 外接圆半径
    need = P.margin + a + 0.5
    ux, uy = math.cos(ang), math.sin(ang)
    vx, vy = -uy, ux
    R = math.hypot(ctx.W, ctx.H) * 0.5 + pitch
    n = int(R / pitch) + 2
    items = []
    shape = np.array([[a, 0], [0, a], [-a, 0], [0, -a]], np.float32)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x = ctx.W * 0.5 + (i * ux + j * vx) * pitch
            y = ctx.H * 0.5 + (i * uy + j * vy) * pitch
            if not (0 <= x < ctx.W and 0 <= y < ctx.H):
                continue
            if ctx.dt_at(x, y) < need or not ctx.region_at(x, y):
                continue
            # 菱形的顶点落在网格对角线方向上，纸线呈斜向网格
            items.append(_Item(polys=[_xform(shape, x, y, ang + math.pi / 4.0)]))
    return items


def _gen_crackle(ctx: _Ctx) -> list:
    """冰裂纹：泰森多边形格子镂空，留下的细线为纸。"""
    P = ctx.P
    pitch = max(6.0, P.spacing)
    half = max(0.9, P.size * 0.5)
    need = P.margin + 2.0
    valid = (ctx.dt >= need) & ctx.paper
    if ctx.region is not None:
        valid &= ctx.region >= 0.5
    seeds = _poisson_disk(valid, pitch, ctx.rng)
    if len(seeds) == 0:
        return []
    seed_mask = np.ones((ctx.H, ctx.W), bool)
    si = np.clip(seeds[:, 1].astype(np.int32), 0, ctx.H - 1)
    sj = np.clip(seeds[:, 0].astype(np.int32), 0, ctx.W - 1)
    seed_mask[si, sj] = False
    _, (iy, ix) = ndi.distance_transform_edt(seed_mask, return_indices=True)
    lab = (iy * ctx.W + ix).astype(np.int32)
    edge = np.zeros(lab.shape, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    d_edge = ndi.distance_transform_edt(~edge).astype(np.float32)
    hole = np.clip(d_edge - half + 0.5, 0.0, 1.0)
    hole *= ctx.allowed * ctx.paper_f
    if ctx.region is not None:
        hole *= ctx.region
    # 每个格子是一个独立的镂空单元
    cc, n = ndi.label(hole >= 0.5, structure=_STRUCT8)
    if n == 0:
        return []
    sl = ndi.find_objects(cc)
    items = []
    for i, so in enumerate(sl):
        sub = hole[so]
        m = cc[so] == (i + 1)
        if m.sum() < 6:
            continue
        items.append(_Item(patch=(so[0].start, so[1].start, sub * m)))
    return items


_GENERATORS = {
    "sawtooth": _gen_sawtooth,
    "crescent": _gen_crescent,
    "dot": lambda ctx: _scatter(ctx, lambda s: _poly_circle(s)),
    "drop": lambda ctx: _scatter(ctx, lambda s: _poly_drop(s)),
    "diamond": lambda ctx: _scatter(ctx, lambda s: _poly_diamond(s)),
    "star": lambda ctx: _scatter(ctx, lambda s: _poly_star(s, int(ctx.P.extra.get("points", 5)))),
    "petal": lambda ctx: _scatter(ctx, lambda s: _poly_petal(s)),
    "slit": lambda ctx: _scatter(ctx, lambda s: _poly_slit(s)),
    "swirl": lambda ctx: _scatter(ctx, lambda s: _poly_swirl(s, float(ctx.P.extra.get("turns", 1.75)))),
    "wave": lambda ctx: _gen_line_pattern(ctx, True),
    "stripe": lambda ctx: _gen_line_pattern(ctx, False),
    "lattice": _gen_lattice,
    "crackle": _gen_crackle,
}


# --------------------------------------------------------------------------
# 连通性保护
# --------------------------------------------------------------------------

def _keep_connected(paper: np.ndarray, patches: list, pad: int, strict: bool = False) -> np.ndarray:
    """逐个试切：若某切口会把纸分成两块以上则取消它。

    判据：切口外圈紧邻的纸像素若落在 (纸 - 切口) 的两个以上连通域里，
    说明这一刀把纸切断了。窗口内的连通域只会比全局更细，所以该判据是保守的。
    strict=True 时按 4 连通判定（对角相连不算连通），用于兜底。
    """
    H, W = paper.shape
    cur = paper.copy()
    keep = np.ones(len(patches), bool)
    struct = _CROSS if strict else _STRUCT8
    for i, (y0, x0, soft) in enumerate(patches):
        h, w = soft.shape
        hole = soft >= 0.5
        wy0, wx0 = max(0, y0 - pad), max(0, x0 - pad)
        wy1, wx1 = min(H, y0 + h + pad), min(W, x0 + w + pad)
        sub = cur[wy0:wy1, wx0:wx1]
        hw = np.zeros(sub.shape, bool)
        hw[y0 - wy0:y0 - wy0 + h, x0 - wx0:x0 - wx0 + w] = hole
        # 膨胀只在切口自己的小邻域里做，避免对整个窗口做形态学
        dy0, dx0 = max(0, y0 - 1), max(0, x0 - 1)
        dy1, dx1 = min(H, y0 + h + 1), min(W, x0 + w + 1)
        hp = np.zeros((dy1 - dy0, dx1 - dx0), np.uint8)
        hp[y0 - dy0:y0 - dy0 + h, x0 - dx0:x0 - dx0 + w] = hole
        ring = np.zeros(sub.shape, bool)
        ring[dy0 - wy0:dy1 - wy0, dx0 - wx0:dx1 - wx0] = ndi.maximum_filter(hp, 3) > 0
        ring &= sub & ~hw
        after = sub & ~hw
        cc, _ = ndi.label(after, structure=struct)
        ids = np.unique(cc[ring])
        ids = ids[ids > 0]
        if len(ids) >= 2:
            # 抗锯齿在切口边缘留下的碎纸屑不算数（之后由 _despeckle 清掉）；
            # 面积够大或延伸到窗口外的连通域才算真正的"另一块纸"
            area = np.bincount(cc.ravel())
            edge = np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]]))
            real = [int(i) for i in ids
                    if area[i] > _SPECK_AREA or bool((edge == i).any())]
            if len(real) >= 2:
                keep[i] = False
                continue
        sub[hw] = False
    return keep


def _count_pieces(b: np.ndarray, strict: bool = True) -> int:
    """纸的连通块数。"""
    _, n = ndi.label(b, structure=_CROSS if strict else _STRUCT8)
    return int(n)


def _despeckle(paper: np.ndarray, out_b: np.ndarray, max_area: int = 16) -> np.ndarray:
    """找出镂空后新产生的碎纸屑（4 连通下面积很小的孤岛）。"""
    lab_in, _ = ndi.label(paper, structure=_CROSS)
    area_in = np.bincount(lab_in.ravel())
    lab, n = ndi.label(out_b, structure=_CROSS)
    area = np.bincount(lab.ravel())
    small = np.nonzero(area <= max_area)[0]
    small = small[small > 0]
    if len(small) == 0:
        return np.zeros(out_b.shape, bool)
    kill = np.zeros(n + 1, bool)
    sl = ndi.find_objects(lab)
    for i in small:
        so = sl[i - 1]
        ids = lab_in[so][lab[so] == i]
        j = ids[0]
        if (ids == j).all() and area_in[j] == area[i]:
            continue  # 原本就是一整块小纸片，保留
        kill[i] = True
    return kill[lab]


def _split_units(y0: int, x0: int, soft: np.ndarray, limit: int = 20000):
    """过大的切口（长缝线）按长轴切成小块做连通性检测。"""
    h, w = soft.shape
    if h * w <= limit:
        return [(y0, x0, soft)]
    out = []
    if w >= h:
        n = int(math.ceil(w * h / limit))
        step = int(math.ceil(w / n))
        for a in range(0, w, step):
            b = min(w, a + step)
            if (soft[:, a:b] >= 0.5).any():
                out.append((y0, x0 + a, soft[:, a:b]))
    else:
        n = int(math.ceil(w * h / limit))
        step = int(math.ceil(h / n))
        for a in range(0, h, step):
            b = min(h, a + step)
            if (soft[a:b, :] >= 0.5).any():
                out.append((y0 + a, x0, soft[a:b, :]))
    return out or [(y0, x0, soft)]


# --------------------------------------------------------------------------
# 对外接口
# --------------------------------------------------------------------------

def apply_hollow(mask: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, dict]:
    """在蒙版上镂空传统纹样，返回 (新蒙版, 信息字典)。"""
    paper_f = _as_float(mask)
    P = _Params(params, paper_f.shape)
    info = {"type": P.type, "count": 0, "removed": 0}
    if not (paper_f >= 0.5).any():
        return (mask.copy() if isinstance(mask, np.ndarray) else paper_f), info

    ctx = _Ctx(paper_f, P)
    items = _GENERATORS[P.type](ctx)

    # 栅格化并裁剪到"允许下刀"的区域
    patches: list = []
    for it in items:
        if it.patch is not None:
            y0, x0, soft = it.patch
        else:
            y0, x0, soft = _rasterise(it.polys)
        h, w = soft.shape
        ya, xa = max(0, y0), max(0, x0)
        yb, xb = min(ctx.H, y0 + h), min(ctx.W, x0 + w)
        if yb <= ya or xb <= xa:
            continue
        soft = soft[ya - y0:yb - y0, xa - x0:xb - x0] * ctx.allowed[ya:yb, xa:xb]
        if ctx.region is not None:
            soft = soft * ctx.region[ya:yb, xa:xb]
        if float(soft.max()) < 0.5:
            continue
        patches.append((ya, xa, soft.astype(np.float32)))

    removed = 0
    all_patches = patches
    n_in = _count_pieces(ctx.paper) if P.keep_connected else 0

    def _compose(sel):
        holes = np.zeros((ctx.H, ctx.W), np.float32)
        for y0, x0, soft in sel:
            h, w = soft.shape
            np.maximum(holes[y0:y0 + h, x0:x0 + w], soft, out=holes[y0:y0 + h, x0:x0 + w])
        return paper_f * (1.0 - holes)

    out = _compose(all_patches)
    if P.keep_connected and all_patches:
        pad = int(min(56, max(14, P.size + 2.0 * P.margin + 6.0)))
        units, owner = [], []
        for i, (y0, x0, soft) in enumerate(all_patches):
            for u in _split_units(y0, x0, soft):
                units.append(u)
                owner.append(i)
        for strict in (False, True):
            keep_u = _keep_connected(ctx.paper, units, pad, strict=strict)
            # 一个纹样只要有一块被判定会切断纸，整组丢弃
            keep = np.ones(len(all_patches), bool)
            for u, o in zip(keep_u, owner):
                if not u:
                    keep[o] = False
            removed = int((~keep).sum())
            out = _compose([p for p, k in zip(all_patches, keep) if k])
            # 清掉抗锯齿在切口边缘留下的碎纸屑
            out_b = out >= 0.5
            junk = _despeckle(ctx.paper, out_b)
            if junk.any():
                out = np.where(junk, 0.0, out).astype(np.float32)
            if _count_pieces(out >= 0.5) <= n_in:
                break
    if isinstance(mask, np.ndarray) and mask.dtype == np.uint8:
        out = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    info["count"] = len(all_patches) - removed
    info["removed"] = removed
    info["spacing"] = P.spacing
    info["size"] = P.size
    return out, info
