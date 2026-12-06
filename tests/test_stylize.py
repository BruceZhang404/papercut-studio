"""文字剪纸、半调镂空与照片风格化的测试。"""
import numpy as np
import cv2
import pytest

from papercut import connectivity, halftone, sdf, stylize, textcut


# ---------------- 文字剪纸 ----------------
def test_available_fonts():
    fonts = textcut.available_fonts()
    assert any(f["key"] == "mashanzheng" and f["available"] for f in fonts)


def test_render_text_basic():
    m = textcut.render_text("福", (256, 256))
    assert m.shape == (256, 256)
    assert 0.05 < m.mean() < 0.6
    # 笔画应大致居中
    ys, xs = np.nonzero(m > 0.5)
    assert abs(ys.mean() - 128) < 40 and abs(xs.mean() - 128) < 40


def test_render_double_happiness_is_wider_than_single():
    xi = textcut.render_text("囍", (400, 400), margin=0.05)
    dan = textcut.render_text("喜", (400, 400), margin=0.05)
    ys, xs = np.nonzero(xi > 0.5)
    ys2, xs2 = np.nonzero(dan > 0.5)
    w_xi, h_xi = xs.max() - xs.min(), ys.max() - ys.min()
    w_dan, h_dan = xs2.max() - xs2.min(), ys2.max() - ys2.min()
    assert w_xi >= h_xi, "囍 应是宽不小于高的字形"
    assert w_dan < h_dan, "单个喜 是瘦高的字形"
    assert w_xi / h_xi > 1.1 * w_dan / h_dan, "囍 由两个喜并排拼成，宽高比应明显更大"


def test_font_fallback_for_missing_glyph():
    # 马善政楷书没有"龍"，应自动换用有该字的字体，而不是画成方框
    assert ord("龍") not in textcut._cmap("mashanzheng")
    m = textcut.render_text("龍", (200, 200), font_key="mashanzheng")
    box = textcut.render_text("囍", (200, 200), font_key="mashanzheng", margin=0.3)
    assert m.mean() > 0.08
    assert abs(m.mean() - box.mean()) > 0.01


def test_text_layouts():
    four = textcut.render_text("新年快乐", (400, 400), layout="grid", margin=0.05)
    row = textcut.render_text("新年快乐", (400, 400), layout="horizontal", margin=0.05)
    col = textcut.render_text("新年快乐", (400, 400), layout="vertical", margin=0.05)
    assert four.mean() > row.mean() * 1.3, "方阵排版字更大"
    assert abs(row.mean() - col.mean()) < 0.01, "横排与竖排在方形画布里占的面积相当"


@pytest.mark.parametrize("style,frame", [("positive", "circle"), ("negative", "circle"), ("positive", "square"), ("negative", "diamond")])
def test_text_papercut_is_one_piece(style, frame):
    res = textcut.text_papercut("福", size=400, style=style, frame=frame)
    assert res["mask"].shape == (400, 400)
    assert connectivity.count_pieces(res["mask"]) == 1
    assert res["info"]["style"] == style


def test_text_papercut_ornament_cuts():
    plain = textcut.text_papercut("囍", size=400, ornament="none")["mask"]
    saw = textcut.text_papercut("囍", size=400, ornament="sawtooth")["mask"]
    assert saw.sum() < plain.sum(), "边框上的锯齿纹会剪掉一些纸"


def test_text_mask_fn():
    fn = textcut.text_mask_fn()
    m = fn("福", 120)
    assert m.shape == (120, 120) and m.dtype == bool and m.any()


# ---------------- 半调镂空 ----------------
def gradient(size=256):
    yy, xx = np.mgrid[0:size, 0:size]
    g = (xx / size * 255).astype(np.uint8)
    return np.stack([g, g, g], -1)


def test_halftone_holes_follow_darkness():
    img = gradient()
    holes = halftone.halftone_holes(img, cell=12, angle=0, contrast=2.0)
    left = holes[:, :128].mean()
    right = holes[:, 128:].mean()
    assert left > right * 2, "暗处孔应比亮处大"
    # 对称的图 + 角度 0 → 孔的分布也应左右对称
    yy, xx = np.mgrid[0:256, 0:256]
    sym = np.stack([np.abs(xx - 127.5).astype(np.uint8)] * 3, -1)
    sh = halftone.halftone_holes(sym, cell=12, angle=0)
    assert (sh == sh[:, ::-1]).all()


def test_halftone_paper_stays_connected():
    img = gradient()
    sheet = sdf.frame_mask((256, 256), "circle")
    for shape in halftone.SHAPES:
        m = halftone.halftone_papercut(img, sheet, None, cell=12, shape=shape, contrast=1.5)
        assert connectivity.count_pieces(m) == 1, f"{shape} 孔形不应把纸切断"
        assert connectivity.count_holes(m) > 20


def test_halftone_region_and_invert():
    img = gradient()
    sheet = sdf.frame_mask((256, 256), "circle")
    region = np.zeros((256, 256), np.float32)
    region[100:156, 100:156] = 1
    m = halftone.halftone_papercut(img, sheet, region, cell=10)
    outside = m.copy()
    outside[90:166, 90:166] = 1
    assert (outside == sheet).all(), "选区之外不应有孔"
    a = halftone.halftone_holes(img, cell=10, angle=0)
    b = halftone.halftone_holes(img, cell=10, angle=0, invert=True)
    assert a[:, 10].mean() > b[:, 10].mean()


def test_line_halftone():
    lines = halftone.line_halftone(gradient(), cell=8)
    assert lines[:, 20].mean() > lines[:, 230].mean()


# ---------------- 照片风格化 ----------------
def photo_and_subject(size=256):
    yy, xx = np.mgrid[0:size, 0:size]
    sub = ((xx - 128) ** 2 + (yy - 128) ** 2 < 70**2).astype(np.float32)
    rgb = np.full((size, size, 3), 240, np.uint8)
    rgb[sub > 0.5] = np.stack([(xx * 255 // size), (yy * 255 // size), np.full((size, size), 90)], -1)[sub > 0.5]
    cv2.circle(rgb, (128, 128), 30, (20, 20, 20), 3)
    return rgb, sub


@pytest.mark.parametrize("mode", list(stylize.MODES))
def test_stylize_modes(mode):
    rgb, sub = photo_and_subject()
    res = stylize.stylize(rgb, sub, {"mode": mode, "smooth": 2.0})
    assert res["mode"] == mode
    if mode == "layers":
        assert len(res["layers"]) >= 2
        for layer in res["layers"]:
            assert layer["mask"].shape == sub.shape
            assert connectivity.count_pieces(layer["mask"]) == 1
    else:
        m = res["mask"]
        assert m.shape == sub.shape
        assert connectivity.count_pieces(m) == 1
        assert m.mean() > 0.02


def test_stylize_negative_keeps_frame_and_cuts_subject():
    rgb, sub = photo_and_subject()
    m = stylize.stylize(rgb, sub, {"mode": "negative", "frame": "circle", "smooth": 2.0})["mask"]
    assert m[128, 128] < 0.5, "主体中心应被镂空"
    assert m[30, 128] > 0.5, "边框应保留"


def test_stylize_layers_traditional_palette():
    rgb, sub = photo_and_subject()
    res = stylize.stylize(rgb, sub, {"mode": "layers", "n_layers": 3, "palette": "traditional"})
    assert all(l["color"].startswith("#") for l in res["layers"])


def test_edge_lines_are_thin_and_inside():
    rgb, sub = photo_and_subject()
    lines = stylize.edge_lines(rgb, detail=0.8, width=2.0)
    assert lines.max() <= 1.0
    dense = lines > 0.5
    assert dense.sum() > 20
    thick = cv2.dilate(dense.astype(np.uint8), np.ones((3, 3), np.uint8))
    assert thick.sum() < dense.sum() * 4, "线条应是细线而不是大块"


def test_kmeans():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 0.3, (200, 3)), rng.normal(5, 0.3, (200, 3)), rng.normal(-5, 0.3, (200, 3))])
    centers = stylize.kmeans(x.astype(np.float32), 3, seed=0)
    assert centers.shape == (3, 3)
    assert sorted(np.round(centers[:, 0]).tolist()) == [-5, 0, 5]


def test_stylize_rejects_unknown_mode():
    rgb, sub = photo_and_subject()
    with pytest.raises(ValueError):
        stylize.stylize(rgb, sub, {"mode": "woodcut"})
