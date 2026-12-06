"""papercut.motifs 的测试与纹样图集渲染。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from papercut.motifs import MOTIF_INFO, MOTIF_TYPES, apply_hollow  # noqa: E402

SIZE = 420


# --------------------------------------------------------------------------
# 测试用剪影
# --------------------------------------------------------------------------

def _canvas(size: int = SIZE) -> np.ndarray:
    return np.zeros((size, size), np.uint8)


def _ellipse(img, cx, cy, ax, ay, ang=0.0):
    cv2.ellipse(img, (int(cx), int(cy)), (int(ax), int(ay)), ang, 0, 360, 255, -1, cv2.LINE_AA)


def make_butterfly(size: int = SIZE) -> np.ndarray:
    """蝴蝶形剪影：四片翅膀 + 身体 + 细触角。"""
    s = size
    img = _canvas(s)
    for sx in (-1, 1):
        _ellipse(img, s * (0.5 + sx * 0.24), s * 0.34, s * 0.20, s * 0.155, sx * -24)
        _ellipse(img, s * (0.5 + sx * 0.20), s * 0.66, s * 0.150, s * 0.125, sx * 26)
        # 触角
        pts = np.array([[s * 0.5, s * 0.30], [s * (0.5 + sx * 0.05), s * 0.18],
                        [s * (0.5 + sx * 0.14), s * 0.09]], np.int32)
        cv2.polylines(img, [pts], False, 255, max(2, s // 130), cv2.LINE_AA)
    _ellipse(img, s * 0.5, s * 0.50, s * 0.036, s * 0.21)
    return img


def make_fish(size: int = SIZE) -> np.ndarray:
    """鱼形剪影：椭圆身体 + 尾鳍 + 背鳍。"""
    s = size
    img = _canvas(s)
    _ellipse(img, s * 0.44, s * 0.52, s * 0.30, s * 0.17)
    tail = np.array([[s * 0.68, s * 0.52], [s * 0.93, s * 0.30], [s * 0.86, s * 0.52],
                     [s * 0.93, s * 0.74]], np.int32)
    cv2.fillPoly(img, [tail], 255, cv2.LINE_AA)
    fin = np.array([[s * 0.34, s * 0.37], [s * 0.52, s * 0.24], [s * 0.56, s * 0.38]], np.int32)
    cv2.fillPoly(img, [fin], 255, cv2.LINE_AA)
    fin2 = np.array([[s * 0.36, s * 0.67], [s * 0.50, s * 0.79], [s * 0.55, s * 0.66]], np.int32)
    cv2.fillPoly(img, [fin2], 255, cv2.LINE_AA)
    return img


def make_blob(size: int = SIZE) -> np.ndarray:
    """带细长附肢的团块：圆团 + 细腿 + 细触须。"""
    s = size
    img = _canvas(s)
    _ellipse(img, s * 0.5, s * 0.52, s * 0.22, s * 0.20)
    _ellipse(img, s * 0.40, s * 0.44, s * 0.13, s * 0.12)
    thick = max(3, s // 90)
    for ang in (-150, -110, -60, -20, 20, 60, 110, 150):
        a = np.deg2rad(ang)
        p0 = (int(s * (0.5 + 0.16 * np.cos(a))), int(s * (0.52 + 0.15 * np.sin(a))))
        p1 = (int(s * (0.5 + 0.40 * np.cos(a))), int(s * (0.52 + 0.38 * np.sin(a))))
        cv2.line(img, p0, p1, 255, thick, cv2.LINE_AA)
    return img


SILHOUETTES = {"butterfly": make_butterfly, "fish": make_fish, "blob": make_blob}


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------

def _pieces(mask: np.ndarray, connectivity: int = 4) -> int:
    """纸的连通块数。"""
    b = (mask.astype(np.float32) / (255.0 if mask.dtype == np.uint8 else 1.0)) >= 0.5
    n, _ = cv2.connectedComponents(b.astype(np.uint8), connectivity=connectivity)
    return int(n - 1)


def _boundary_band(mask: np.ndarray) -> np.ndarray:
    """原始轮廓内侧 1 像素的纸带。"""
    b = (mask >= 128) if mask.dtype == np.uint8 else (mask >= 0.5)
    er = cv2.erode(b.astype(np.uint8), np.ones((3, 3), np.uint8))
    return b & (er == 0)


def _run(mask, mtype, **kw):
    params = {"type": mtype}
    params.update(kw)
    return apply_hollow(mask, params)


# --------------------------------------------------------------------------
# 测试
# --------------------------------------------------------------------------

def test_all_types_listed():
    assert len(MOTIF_TYPES) == 13
    for t in MOTIF_TYPES:
        assert t in MOTIF_INFO
        info = MOTIF_INFO[t]
        assert set(("label", "desc", "defaults")) <= set(info)
        assert all(isinstance(info[k], str) and info[k] for k in ("label", "desc"))


def test_cuts_something_and_keeps_pieces():
    for name, fn in SILHOUETTES.items():
        src = fn()
        n0 = _pieces(src)
        for t in MOTIF_TYPES:
            out, info = _run(src, t, seed=7)
            assert out.shape == src.shape, (name, t)
            assert info["type"] == t
            assert info["count"] > 0, f"{name}/{t} 一个孔都没剪出来"
            assert out.dtype == src.dtype
            for conn in (4, 8):
                n1 = _pieces(out, conn)
                assert n1 <= n0, f"{name}/{t} conn={conn}: 纸块 {n0} -> {n1}"


def test_outline_band_untouched():
    for name, fn in SILHOUETTES.items():
        src = fn()
        band = _boundary_band(src)
        for t in MOTIF_TYPES:
            out, _ = _run(src, t, seed=3)
            paper = (out >= 128) if out.dtype == np.uint8 else (out >= 0.5)
            assert paper[band].all(), f"{name}/{t} 切到了外轮廓"


def test_region_respected():
    src = make_butterfly()
    region = np.zeros_like(src)
    region[src.shape[0] // 2:, :] = 255  # 只在下半身下刀
    for t in MOTIF_TYPES:
        out, info = _run(src, t, seed=5, region=region)
        holes = ((src >= 128) & (out < 128)) if out.dtype == np.uint8 else ((src >= 0.5) & (out < 0.5))
        assert not holes[: src.shape[0] // 2].any(), f"{t} 在 region 之外下刀了"
        assert holes.any(), f"{t} 在 region 内没有任何孔"


def test_reproducible():
    src = make_fish()
    # 这些纹样本身不含随机量，换种子结果不变
    deterministic = {"sawtooth", "stripe", "wave", "lattice", "crescent"}
    for t in MOTIF_TYPES:
        a, ia = _run(src, t, seed=11)
        b, ib = _run(src, t, seed=11)
        assert np.array_equal(a, b) and ia == ib, f"{t} 结果不可复现"
        c, _ = _run(src, t, seed=12)
        if t not in deterministic:
            assert not np.array_equal(a, c), f"{t} 换了种子结果却一样"


def test_param_effects():
    src = make_blob()
    small, i_small = _run(src, "dot", seed=1, spacing=12, size=5)
    big, i_big = _run(src, "dot", seed=1, spacing=30, size=16)
    assert i_small["count"] > i_big["count"]
    assert (small < 128).sum() != (big < 128).sum()

    _, i0 = _run(src, "dot", seed=1, margin=4)
    _, i1 = _run(src, "dot", seed=1, margin=12)
    assert i1["count"] <= i0["count"]

    _, i2 = _run(src, "stripe", seed=1, angle=0)
    _, i3 = _run(src, "stripe", seed=1, angle=90)
    assert i2["count"] > 0 and i3["count"] > 0

    thin, _ = _run(src, "petal", seed=1, thickness_ratio=0.2)
    thick, _ = _run(src, "petal", seed=1, thickness_ratio=1.0)
    assert (thin < 128).sum() <= (thick < 128).sum()


def test_float_and_uint8_inputs():
    src = make_butterfly()
    out_u8, _ = _run(src, "diamond", seed=2)
    out_f, _ = _run(src.astype(np.float32) / 255.0, "diamond", seed=2)
    assert out_u8.dtype == np.uint8 and out_f.dtype == np.float32
    assert np.allclose(out_u8.astype(np.float32) / 255.0, out_f, atol=2.0 / 255.0)


def test_keep_connected_flag():
    src = make_blob()
    n0 = _pieces(src)
    out, info = _run(src, "slit", seed=4, keep_connected=True)
    assert _pieces(out) <= n0
    assert info["removed"] >= 0


def test_existing_holes_respected():
    """已有的镂空孔洞边缘同样要留边，不能被新纹样咬破。"""
    src = make_fish()
    cv2.circle(src, (160, 210), 30, 0, -1)
    n0 = _pieces(src)
    band = _boundary_band(src)
    for t in MOTIF_TYPES:
        out, info = _run(src, t, seed=9)
        assert info["count"] > 0
        assert _pieces(out) <= n0, f"{t} 切碎了纸"
        assert (out >= 128)[band].all(), f"{t} 咬到了已有孔洞的边缘"


# --------------------------------------------------------------------------
# 图集
# --------------------------------------------------------------------------

CJK_FONTS = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def _load_font(size: int):
    from PIL import ImageFont
    for f in CJK_FONTS:
        if Path(f).exists():
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_gallery(out_path: Path, silhouette: str = "butterfly", panel: int = 400):
    """渲染每个纹样类型一个面板的图集。"""
    from PIL import Image, ImageDraw

    src = SILHOUETTES[silhouette](panel)
    cols = 4
    rows = int(np.ceil((len(MOTIF_TYPES) + 1) / cols))
    head = 46
    W = cols * panel
    H = rows * (panel + head)
    img = Image.new("RGB", (W, H), (247, 241, 230))
    draw = ImageDraw.Draw(img)
    font = _load_font(24)
    small = _load_font(15)

    panels = [("原剪影", src, {})] + [(MOTIF_INFO[t]["label"], src, {"type": t}) for t in MOTIF_TYPES]
    for i, (label, mask, params) in enumerate(panels):
        r, c = divmod(i, cols)
        x0, y0 = c * panel, r * (panel + head)
        t0 = time.perf_counter()
        if params:
            out, info = apply_hollow(mask, params)
        else:
            out, info = mask, {"count": 0, "removed": 0}
        dt = time.perf_counter() - t0
        f = out.astype(np.float32) / (255.0 if out.dtype == np.uint8 else 1.0)
        rgb = np.zeros((panel, panel, 3), np.uint8)
        rgb[:] = (247, 241, 230)
        paper = np.array([196, 30, 48], np.float32)
        rgb = (rgb * (1 - f[..., None]) + paper * f[..., None]).astype(np.uint8)
        img.paste(Image.fromarray(rgb), (x0, y0 + head))
        draw.text((x0 + 10, y0 + 8), label, fill=(60, 30, 25), font=font)
        if params:
            draw.text((x0 + 110, y0 + 16), f"{info['count']} 刀 · {dt * 1000:.0f}ms",
                      fill=(130, 100, 90), font=small)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


if __name__ == "__main__":
    p = render_gallery(ROOT / "train" / "results" / "motifs_gallery.png")
    print("saved", p)
