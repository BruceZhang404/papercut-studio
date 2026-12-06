"""文字剪纸：把"福""囍""春"等文字直接做成剪纸。

版式：一圈带装饰纹样的边框（纸）+ 中间的字。
阳刻时文字笔画是纸，需要用连接桥把笔画和边框连起来；
阴刻时文字是被剪掉的孔，但字里封闭的"字腔"会变成孤岛，同样需要搭桥。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import connectivity, rosette, sdf
from .config import FONT_DIR

FONTS: dict[str, dict] = {
    "mashanzheng": {"label": "马善政楷书", "path": FONT_DIR / "MaShanZheng-Regular.ttf"},
    "zcool": {"label": "站酷快乐体", "path": FONT_DIR / "ZCOOLKuaiLe-Regular.ttf"},
    "zhimangxing": {"label": "志莽行书", "path": FONT_DIR / "ZhiMangXing-Regular.ttf"},
    "hiragino": {"label": "系统黑体", "path": Path("/System/Library/Fonts/Hiragino Sans GB.ttc")},
    "songti": {"label": "系统宋体", "path": Path("/System/Library/Fonts/Supplemental/Songti.ttc")},
}
FALLBACK_ORDER = ("mashanzheng", "hiragino", "songti", "zcool", "zhimangxing")

STYLES = ("positive", "negative")
_CMAP_CACHE: dict[str, set] = {}


def available_fonts() -> list[dict]:
    return [{"key": k, "label": v["label"], "available": Path(v["path"]).exists()} for k, v in FONTS.items()]


def _cmap(key: str) -> set:
    if key not in _CMAP_CACHE:
        try:
            from fontTools.ttLib import TTFont

            _CMAP_CACHE[key] = set(TTFont(str(FONTS[key]["path"]), fontNumber=0).getBestCmap().keys())
        except Exception:
            _CMAP_CACHE[key] = set()
    return _CMAP_CACHE[key]


def _font(key: str, size: int, ch: str | None = None) -> ImageFont.FreeTypeFont:
    """取字体；所选字体缺字时按 FALLBACK_ORDER 换一个有该字的字体。"""
    keys = [key] + [k for k in FALLBACK_ORDER if k != key]
    if ch is not None and _cmap(key) and ord(ch) not in _cmap(key):
        for k in keys:
            if Path(FONTS[k]["path"]).exists() and ord(ch) in _cmap(k):
                key = k
                break
    path = Path(FONTS.get(key, FONTS["mashanzheng"])["path"])
    if not path.exists():
        path = next(Path(v["path"]) for v in FONTS.values() if Path(v["path"]).exists())
    return ImageFont.truetype(str(path), size)


def _layout(text: str, layout: str) -> tuple[list[str], int]:
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if layout == "auto":
        layout = "single" if n <= 1 else ("grid" if n >= 4 else "horizontal")
    if layout == "single" or n <= 1:
        return chars[:1], 1
    if layout == "vertical":
        return chars, 1
    if layout == "grid":
        return chars, int(math.ceil(math.sqrt(n)))
    return chars, n


def _draw_char(img: Image.Image, c: str, font_key: str, fsize: int, cx: float, cy: float, cell_w: float, cell_h: float) -> None:
    if c == "囍":
        # 多数毛笔字体没有"囍"字形，用两个"喜"并排、略微重叠拼出来
        f = _font(font_key, fsize, "喜")
        tmp = Image.new("L", (int(cell_w * 1.2) + 8, int(cell_h * 1.2) + 8), 0)
        ImageDraw.Draw(tmp).text((tmp.width / 2, tmp.height / 2), "喜", fill=255, font=f, anchor="mm")
        box = tmp.getbbox()
        if box is None:
            return
        glyph = tmp.crop(box)
        w2 = max(2, int(glyph.width * 0.6))
        g = glyph.resize((w2, glyph.height), Image.LANCZOS)
        y = int(cy - g.height / 2)
        img.paste(g, (int(cx - w2 * 0.97), y), g)
        img.paste(g, (int(cx - w2 * 0.03), y), g)
        return
    draw = ImageDraw.Draw(img)
    draw.text((cx, cy), c, fill=255, font=_font(font_key, fsize, c), anchor="mm")


def render_text(
    text: str,
    canvas: tuple[int, int],
    font_key: str = "mashanzheng",
    layout: str = "auto",
    margin: float = 0.14,
    weight: int = 0,
    spacing: float = 0.08,
) -> np.ndarray:
    """把文字排进画布，返回浮点蒙版（1 = 笔画）。margin 为四周留白占画布边长的比例。"""
    h, w = canvas
    chars, cols = _layout(text, layout)
    if not chars:
        return np.zeros((h, w), np.float32)
    rows = int(math.ceil(len(chars) / cols))
    ref = 240
    font = _font(font_key, ref, chars[0])
    boxes = [font.getbbox(c) for c in chars]
    cw = max(b[2] - b[0] for b in boxes)
    ch = max(b[3] - b[1] for b in boxes)
    if "囍" in chars:
        cw *= 1.16  # 两个"喜"并排后总宽约为单个字的 1.16 倍
    cell_w, cell_h = cw * (1.0 + spacing), ch * (1.0 + spacing)
    total_w, total_h = cell_w * cols, cell_h * rows
    scale = min(w * (1.0 - 2 * margin) / total_w, h * (1.0 - 2 * margin) / total_h)
    fsize = max(8, int(ref * scale))
    img = Image.new("L", (w, h), 0)
    cw_s, ch_s = cell_w * scale, cell_h * scale
    x0 = (w - cw_s * cols) / 2.0
    y0 = (h - ch_s * rows) / 2.0
    for i, c in enumerate(chars):
        r, col = divmod(i, cols)
        _draw_char(img, c, font_key, fsize, x0 + (col + 0.5) * cw_s, y0 + (r + 0.5) * ch_s, cw_s, ch_s)
    m = np.asarray(img, np.float32) / 255.0
    if weight > 0:
        m = sdf.morph(m, "dilate", weight)
    return m


def text_mask_fn(font_key: str = "mashanzheng", weight: int = 0):
    """返回 text_mask_fn(text, diameter)，供团花中心放字。"""

    def fn(text: str, diameter: int) -> np.ndarray:
        d = max(16, int(diameter))
        return render_text(text, (d, d), font_key, "single", margin=0.02, weight=weight) > 0.5

    return fn


def text_papercut(
    text: str,
    size: int = 1024,
    font_key: str = "mashanzheng",
    layout: str = "auto",
    frame: str = "circle",
    style: str = "positive",
    ornament: str = "sawtooth",
    weight: int | None = None,
    border: float = 0.16,
    bridge_width: float | None = None,
    folds: int = 8,
) -> dict:
    """生成文字剪纸图案。

    frame     外形：circle / diamond / square / rounded / none
    style     positive 阳刻（字是纸）/ negative 阴刻（字是孔）
    ornament  边框上的装饰纹样：sawtooth / petal / dot / arc / none
    border    边框宽度（占纸张半径的比例）
    """
    if style not in STYLES:
        raise ValueError(f"unknown style: {style}")
    shape = (int(size), int(size))
    if frame == "none":
        frame = "full"
    sheet = sdf.frame_mask(shape, frame)
    rho, r, th, _, Rs = rosette.polar(shape, frame)
    inner = 1.0 - border
    weight = int(round(size / 190.0)) if weight is None else int(weight)
    bw = bridge_width or max(5.0, size / 150.0)
    half_box = 0.62 * Rs * inner
    text_m = render_text(text, shape, font_key, layout, margin=0.5 - half_box / size, weight=weight)
    text_m = text_m * ((rho < Rs * inner) & (sheet > 0.5))
    band = (sheet > 0.5) & (rho >= Rs * inner)
    paper = (band | (text_m > 0.5)) if style == "positive" else (sheet > 0.5) & ~(text_m > 0.5)
    if ornament and ornament != "none" and frame != "full":
        spec = {
            "sawtooth": {"type": "sawtooth", "r0": inner + 0.012, "r1": inner + border * 0.6, "per": 3},
            "petal": {"type": "petal", "r0": inner + 0.012, "r1": inner + border * 0.72, "per": 2, "fill": 0.8},
            "dot": {"type": "dot", "r": inner + border * 0.5, "rad": border * 0.2, "per": 2},
            "arc": {"type": "arc", "r": inner + border * 0.5, "width": border * 0.42, "per": 1, "span": 0.8},
        }.get(ornament)
        if spec:
            paper &= ~rosette.ring_cut(rho, r, th, Rs, spec, int(folds))
    m = sdf.clean(paper.astype(np.float32), min_paper=10)
    m, rep = connectivity.repair(
        m, width=bw, max_len=size * 0.3, min_island_area=10, strengthen=max(3.0, bw * 0.7)
    )
    info = {"style": style, "frame": frame, "bridges": len(rep["bridges"]), "pieces_before": rep["pieces_before"]}
    info.update(connectivity.analyze(m))
    return {"mask": m, "info": info}
