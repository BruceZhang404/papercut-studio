"""papercut.vectorize 的自测：轮廓追踪 / DP / 贝塞尔拟合 / 整条流水线的精度与耗时。"""
import re
import time

import cv2
import numpy as np
import pytest

from papercut import vectorize as V


# ---------------------------------------------------------------- 自渲染工具
def _flatten_path(d, per=16):
    """把 'M ... C ... Z' 路径数据解析并展平成折线列表（用来独立校验输出）。"""
    tok = re.findall(r"[MCZ]|-?\d+(?:\.\d+)?", d)
    polys, cur, i, start = [], [], 0, None
    while i < len(tok):
        t = tok[i]
        if t == "M":
            if cur:
                polys.append(np.array(cur, np.float64))
            cur = [(float(tok[i + 1]), float(tok[i + 2]))]
            start = cur[0]
            i += 3
        elif t == "C":
            p0 = cur[-1]
            c1 = (float(tok[i + 1]), float(tok[i + 2]))
            c2 = (float(tok[i + 3]), float(tok[i + 4]))
            p3 = (float(tok[i + 5]), float(tok[i + 6]))
            u = np.linspace(0.0, 1.0, per + 1)[1:, None]
            v = 1.0 - u
            pts = (v ** 3) * p0 + 3 * u * v * v * c1 + 3 * u * u * v * c2 + (u ** 3) * p3
            cur.extend(map(tuple, pts))
            i += 7
        elif t == "Z":
            if cur:
                polys.append(np.array(cur, np.float64))
            cur = []
            i += 1
        else:
            raise AssertionError(f"路径里出现了意外记号 {t}")
    if cur:
        polys.append(np.array(cur, np.float64))
    return polys


def render(d, shape, ss=4):
    """按 evenodd 规则把路径栅格化回蒙版（4 倍超采样后取面积平均）。"""
    h, w = shape
    img = np.zeros((h * ss, w * ss), np.uint8)
    polys = [np.round((p + 0.5) * ss * 16).astype(np.int32) for p in _flatten_path(d)]
    if polys:
        cv2.fillPoly(img, polys, 255, shift=4)  # fillPoly 多轮廓即 evenodd
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def iou(a, b):
    a, b = a > 0.5, b > 0.5
    return float((a & b).sum()) / max(int((a | b).sum()), 1)


def disc(h, w, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (np.hypot(xx - cx, yy - cy) <= r).astype(np.float32)


# ---------------------------------------------------------------- 形状
def butterfly(h=512, w=512):
    m = np.zeros((h, w), np.uint8)
    c = (w // 2, h // 2)
    for sgn in (-1, 1):
        cv2.ellipse(m, (c[0] + sgn * 110, c[1] - 60), (120, 95), sgn * 25, 0, 360, 255, -1)
        cv2.ellipse(m, (c[0] + sgn * 90, c[1] + 85), (85, 70), -sgn * 30, 0, 360, 255, -1)
        cv2.line(m, (c[0], c[1] - 60), (c[0] + sgn * 55, c[1] - 190), 255, 6)
        cv2.circle(m, (c[0] + sgn * 150, c[1] - 70), 26, 0, -1)
        cv2.circle(m, (c[0] + sgn * 105, c[1] + 90), 20, 0, -1)
    cv2.ellipse(m, c, (16, 105), 0, 0, 360, 255, -1)
    return (m > 0).astype(np.float32)


def sawtooth_ring(h=512, w=512, n=18):
    m = np.zeros((h, w), np.uint8)
    c = (w // 2, h // 2)
    cv2.circle(m, c, 215, 255, -1)
    th = np.linspace(0, 2 * np.pi, 3 * n, endpoint=False)
    r = np.where(np.arange(3 * n) % 3 == 0, 185, np.where(np.arange(3 * n) % 3 == 1, 120, 150))
    hole = np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)], 1)
    cv2.fillPoly(m, [hole.astype(np.int32)], 0)
    cv2.circle(m, c, 60, 0, -1)
    return (m > 0).astype(np.float32)


def glyph(h=512, w=512):
    """用笔画拼一个类似汉字的色块（"吉"字）。"""
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (110, 90), (400, 130), 255, -1)
    cv2.rectangle(m, (240, 60), (275, 200), 255, -1)
    cv2.rectangle(m, (150, 170), (360, 205), 255, -1)
    cv2.rectangle(m, (140, 250), (370, 430), 255, -1)
    cv2.rectangle(m, (185, 295), (325, 385), 0, -1)
    cv2.circle(m, (255, 340), 20, 255, -1)
    return (m > 0).astype(np.float32)


# ---------------------------------------------------------------- 基础算法
def test_trace_orientation_and_subpixel():
    m = disc(200, 200, 100, 100, 60)
    cs = V.trace_contours(m)
    assert len(cs) == 1 and cs[0].dtype == np.float32 and cs[0].shape[1] == 2
    assert np.allclose(cs[0][0], cs[0][-1], atol=1e-3) is False  # 首尾不重复
    outer = 0.5 * (cs[0][:, 0] * np.roll(cs[0][:, 1], -1) - np.roll(cs[0][:, 0], -1) * cs[0][:, 1]).sum()
    assert outer > 0  # 外轮廓有向面积为正（纸在行进方向左侧）
    ring = m.copy()
    ring[np.hypot(*np.mgrid[0:200, 0:200][::-1] - 100) <= 20] = 0
    cs2 = V.trace_contours(ring)
    assert len(cs2) == 2
    areas = [0.5 * (c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]).sum() for c in cs2]
    assert max(areas) > 0 > min(areas)  # 孔的绕向相反


def test_trace_subpixel_position():
    """线性插值应把边界放在半像素处，而不是像素中心。"""
    m = np.zeros((40, 40), np.float32)
    m[:, 10:30] = 1.0
    c = V.trace_contours(m)[0]
    assert abs(c[:, 0].min() - 9.5) < 1e-4 and abs(c[:, 0].max() - 29.5) < 1e-4


def test_simplify_dp():
    pts = np.array([[0, 0], [1, 0.05], [2, 0], [3, 0.05], [4, 0]], np.float32)
    out = V.simplify_dp(pts, 0.1, closed=False)
    assert len(out) == 2 and np.allclose(out[0], [0, 0]) and np.allclose(out[-1], [4, 0])
    out2 = V.simplify_dp(pts, 0.01, closed=False)
    assert len(out2) == 5
    sq = np.array([[0, 0], [50, 0], [50, 50], [0, 50]], np.float32)
    assert len(V.simplify_dp(sq, 0.5, closed=True)) == 4


def test_fit_bezier_shape():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    c = np.stack([60 * np.cos(t) + 100, 60 * np.sin(t) + 100], 1).astype(np.float32)
    segs = V.fit_bezier(c, 0.3, closed=True)
    assert len(segs) >= 4
    for a, b in zip(segs, segs[1:] + segs[:1]):
        assert np.allclose(a[3], b[0], atol=1e-4)  # 段间首尾相接
    poly = V._flatten(segs)
    d = np.diff(np.vstack([poly, poly[:1]]), axis=0)
    assert abs(np.hypot(d[:, 0], d[:, 1]).sum() - 2 * np.pi * 60) / (2 * np.pi * 60) < 0.01


def test_fit_bezier_open_and_corner():
    pts = np.array([[0, 0], [40, 0], [40, 40]], np.float32)
    segs = V.fit_bezier(pts, 0.3, closed=False)
    assert len(segs) == 2 and np.allclose(segs[0][0], [0, 0]) and np.allclose(segs[-1][3], [40, 40])


# ---------------------------------------------------------------- 形状用例
@pytest.mark.parametrize("name", ["circle", "ring", "corner", "holes", "butterfly", "sawtooth", "glyph"])
def test_shapes_iou(name):
    if name == "circle":
        m = disc(512, 512, 256, 256, 150)
    elif name == "ring":
        m = disc(512, 512, 256, 256, 180)
        m[disc(512, 512, 256, 256, 100) > 0] = 0
    elif name == "corner":
        m = np.zeros((512, 512), np.float32)
        m[100:400, 120:380] = 1
        m[100:250, 120:250] = 0  # L 形：两个真实尖角
    elif name == "holes":
        m = disc(512, 512, 256, 256, 230)
        rng = np.random.RandomState(1)
        yy, xx = np.mgrid[0:512, 0:512]
        for _ in range(60):
            a, d, r = rng.uniform(0, 6.28), rng.uniform(0, 190), rng.uniform(6, 18)
            m[np.hypot(xx - 256 - d * np.cos(a), yy - 256 - d * np.sin(a)) <= r] = 0
    else:
        m = {"butterfly": butterfly, "sawtooth": sawtooth_ring, "glyph": glyph}[name]()
    info = V.vectorize(m)
    assert info["path"].startswith("M") and info["path"].endswith("Z")
    got = render(info["path"], m.shape)
    assert iou(got, m) > 0.98, f"{name} IoU={iou(got, m):.4f}"
    assert info["contours"] >= 1 and 0 <= info["holes"] < info["contours"]
    assert info["area"] > 0 and info["cut_length"] > 0


def test_circle_cut_length():
    for r in (40, 100, 180):
        m = disc(512, 512, 256, 256, r)
        info = V.vectorize(m)
        assert abs(info["cut_length"] - 2 * np.pi * r) / (2 * np.pi * r) < 0.01


def test_ring_hole_count_and_area():
    m = disc(400, 400, 200, 200, 180)
    m[disc(400, 400, 200, 200, 120) > 0] = 0
    info = V.vectorize(m)
    assert info["contours"] == 2 and info["holes"] == 1
    assert abs(info["area"] - m.sum()) / m.sum() < 0.01
    assert abs(info["cut_length"] - 2 * np.pi * (180 + 120)) / (2 * np.pi * 300) < 0.01


def test_sharp_corner_kept():
    """直角在拟合后仍应是尖角：拐点处切线不连续。"""
    m = np.zeros((300, 300), np.float32)
    m[60:240, 60:240] = 1
    m[60:150, 60:150] = 0
    segs = V.fit_bezier(V.simplify_dp(V.trace_contours(V._prepare(m, 1))[0], 0.3, True), 0.6, True)
    best = 0.0
    for a, b in zip(segs, segs[1:] + segs[:1]):
        v1, v2 = a[3] - a[2], b[1] - b[0]
        best = max(best, float(np.degrees(np.arccos(np.clip(
            (v1 @ v2) / max(np.hypot(*v1) * np.hypot(*v2), 1e-9), -1, 1)))))
    assert best > 60, f"最大拐角只有 {best:.1f}°"


def test_empty_and_full():
    empty = np.zeros((128, 128), np.float32)
    assert V.trace_contours(empty) == []
    assert V.mask_to_path(empty) == ""
    info = V.vectorize(empty)
    assert info["contours"] == 0 and info["holes"] == 0 and info["points"] == 0 and info["area"] == 0.0
    full = np.ones((128, 128), np.float32)
    info = V.vectorize(full)
    assert info["contours"] == 1 and info["holes"] == 0
    assert abs(info["area"] - 128 * 128) / (128 * 128) < 0.01
    assert iou(render(info["path"], full.shape), full) > 0.98


def test_random_noise():
    """纯噪声没有"真"形状，只要求不崩、路径合法。"""
    rng = np.random.RandomState(7)
    m = (rng.rand(160, 160) > 0.5).astype(np.float32)
    info = V.vectorize(m)
    assert info["contours"] >= 1 and info["points"] >= info["contours"]
    assert np.isfinite(info["cut_length"]) and info["cut_length"] > 0
    assert info["path"].count("M") == info["contours"]
    assert iou(render(info["path"], m.shape), m) > 0.5


def test_blob_noise():
    """平滑噪声阈值化出来的斑块：形状有意义，IoU 要高。"""
    rng = np.random.RandomState(3)
    f = cv2.GaussianBlur(rng.rand(256, 256).astype(np.float32), (0, 0), 10)
    m = (f > np.median(f)).astype(np.float32)
    info = V.vectorize(m)
    assert iou(render(info["path"], m.shape), m) > 0.98


def test_uint8_and_upscale():
    m8 = (disc(256, 256, 128, 128, 90) * 255).astype(np.uint8)
    info = V.vectorize(m8)
    assert iou(render(info["path"], m8.shape), m8) > 0.98
    up = V.vectorize(m8, upscale=2)
    assert iou(render(up["path"], m8.shape), m8) > 0.98
    assert abs(up["cut_length"] - 2 * np.pi * 90) / (2 * np.pi * 90) < 0.01


def test_svg_document():
    m = disc(128, 128, 64, 64, 40)
    svg = V.mask_to_svg(m, size_px=256, color="#123456", background="#fff",
                        metadata={"name": "圆"})
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert 'fill-rule="evenodd"' in svg and "#123456" in svg and "圆" in svg
    assert 'width="256"' in svg


def test_speed_1024():
    m = disc(1024, 1024, 512, 512, 480)
    rng = np.random.RandomState(0)
    yy, xx = np.mgrid[0:1024, 0:1024]
    pts = []
    while len(pts) < 200:  # 拒绝采样，保证 200 个互不重叠的孔
        a, d, r = rng.uniform(0, 6.283), rng.uniform(0, 420), rng.uniform(6, 22)
        cx, cy = 512 + d * np.cos(a), 512 + d * np.sin(a)
        if all(np.hypot(cx - px, cy - py) > r + pr + 2 for px, py, pr in pts):
            pts.append((cx, cy, r))
    for cx, cy, r in pts:
        m[np.hypot(xx - cx, yy - cy) <= r] = 0
    V.vectorize(m[:64, :64])  # 预热
    best = min((lambda t0: (V.vectorize(m), time.time() - t0)[1])(time.time()) for _ in range(3))
    info = V.vectorize(m)
    print(f"\n1024x1024 / {info['holes']} 孔: {best:.3f}s, {info['points']} 段")
    assert info["holes"] == 200 and best < 4.0


def make_demo(path=None):
    """生成对比图：左列蒙版，右列本模块输出的 SVG 路径渲染结果。"""
    from PIL import Image, ImageDraw, ImageFont

    from papercut.config import FONT_DIR, RESULTS_DIR
    out = str(RESULTS_DIR / "vectorize_demo.png") if path is None else path
    font = None
    if (FONT_DIR / "MaShanZheng-Regular.ttf").exists():
        font = ImageFont.truetype(str(FONT_DIR / "MaShanZheng-Regular.ttf"), 30)
    shapes = [("蝴蝶", butterfly()), ("锯齿孔环", sawtooth_ring()), ("字形色块", glyph())]
    tiles = []
    for name, m in shapes:
        info = V.vectorize(m)
        svg = render(info["path"], m.shape)
        canvas = np.full((512, 1024, 3), 245, np.uint8)
        canvas[:, :512][m > 0.5] = (60, 60, 60)
        canvas[:, 512:][svg > 0.5] = (46, 16, 200)  # BGR 下的 #C8102E
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        draw.text((14, 10), f"{name} 蒙版", fill=(0, 0, 0), font=font)
        draw.text((526, 10), f"SVG path  {info['points']} 段 / {info['contours']} 轮廓",
                  fill=(0, 0, 0), font=font)
        tiles.append(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    cv2.imwrite(out, np.vstack(tiles))
    return out


if __name__ == "__main__":
    print(make_demo())
