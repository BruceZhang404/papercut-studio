"""生成"效果展示"拼图：把主要功能的输出排成一张图，用于报告与 README。

用法：.venv/bin/python scripts/make_showcase.py [输出路径]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papercut import connectivity, motifs, rosette, sdf, stylize, textcut  # noqa: E402
from papercut.api.routes import _fit_square  # noqa: E402
from papercut.config import DATA_DIR, RESULTS_DIR  # noqa: E402

TILE = 480
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def paper_tile(mask: np.ndarray, color=(200, 16, 46)) -> Image.Image:
    """把蒙版渲染成带投影的纸片。"""
    m = (np.clip(mask, 0, 1) * 255).astype(np.uint8)
    alpha = Image.fromarray(m, "L")
    shadow = Image.new("RGBA", alpha.size, (40, 20, 10, 0))
    shadow.putalpha(alpha.filter(ImageFilter.GaussianBlur(7)).point(lambda v: int(v * 0.45)))
    out = Image.new("RGBA", alpha.size, (0, 0, 0, 0))
    out.alpha_composite(shadow, (4, 6))
    layer = Image.new("RGBA", alpha.size, color + (255,))
    layer.putalpha(alpha)
    out.alpha_composite(layer)
    return out


def layers_tile(layers: list[dict]) -> Image.Image:
    out = Image.new("RGBA", (TILE, TILE), (0, 0, 0, 0))
    for i, layer in enumerate(layers):
        rgb = tuple(int(layer["color"][k : k + 2], 16) for k in (1, 3, 5))
        tile = paper_tile(layer["mask"], rgb)
        out.alpha_composite(tile, (i, i * 2))
    return out


def caption(img: Image.Image, text: str) -> Image.Image:
    card = Image.new("RGB", (TILE, TILE + 44), (250, 246, 238))
    card.paste(img, (0, 0), img)
    d = ImageDraw.Draw(card)
    font = ImageFont.truetype(FONT, 22)
    tw = d.textlength(text, font=font)
    d.text(((TILE - tw) / 2, TILE + 8), text, fill=(42, 36, 32), font=font)
    return card


def load_photo() -> np.ndarray:
    files = sorted((DATA_DIR / "DUTS" / "DUTS-TE" / "Image").glob("*.jpg"))
    if files:
        pick = next((f for f in files if "00000025" in f.name), files[0])  # 一只落在叶子上的蝴蝶
        return _fit_square(np.asarray(Image.open(pick).convert("RGB")), TILE), None
    # 没有数据集时用文生图代替
    from papercut import text2img

    gen = text2img.Text2Image()
    gen.load()
    img, _ = gen.generate("a butterfly with spread wings, single object, centered, on a plain white backdrop, product photo", seed=7)
    return _fit_square(np.asarray(img.convert("RGB")), TILE), None


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR / "showcase.png"
    tiles: list[Image.Image] = []

    from papercut.models import saliency as sal

    rgb, _ = load_photo()
    subject = sal.SaliencyModel().predict(rgb)
    base = dict(smooth=2.0, detail=0.7)
    tiles.append(caption(paper_tile(stylize.stylize(rgb, subject, {**base, "mode": "positive"})["mask"]), "照片 → 阳刻"))
    tiles.append(caption(paper_tile(stylize.stylize(rgb, subject, {**base, "mode": "carve", "line_detail": 0.6})["mask"]), "照片 → 线刻"))
    tiles.append(caption(paper_tile(stylize.stylize(rgb, subject, {**base, "mode": "halftone", "cell": 9, "contrast": 1.6})["mask"]), "照片 → 半调镂空"))
    layers = stylize.stylize(rgb, subject, {**base, "mode": "layers", "n_layers": 4, "palette": "traditional"})["layers"]
    tiles.append(caption(layers_tile(layers), "照片 → 套色分层"))

    xi = textcut.text_papercut("囍", size=TILE, style="positive")["mask"]
    tiles.append(caption(paper_tile(xi), "文字剪纸「囍」"))
    fu = textcut.text_papercut("福", size=TILE, style="negative", frame="diamond")["mask"]
    tiles.append(caption(paper_tile(fu), "文字剪纸「福」（阴刻）"))
    tiles.append(caption(paper_tile(rosette.make_rosette(size=TILE, preset="classic")["mask"]), "程序化团花"))
    tiles.append(caption(paper_tile(rosette.snowflake(size=TILE, seed=5)["mask"], (40, 90, 170)), "程序化雪花"))

    sil = sdf.smooth_shape(subject > 0.5, 2.0, 1.5)
    for kind, label in (("sawtooth", "锯齿纹镂空"), ("crescent", "月牙纹镂空")):
        m, info = motifs.apply_hollow(sil, {"type": kind})
        tiles.append(caption(paper_tile(m), f"{label}（{info['count']} 个）"))
    m, _ = connectivity.repair(sil, width=6)
    tiles.append(caption(paper_tile(m), "连接修复后"))
    tiles.append(caption(paper_tile(sdf.frame_mask((TILE, TILE), "circle") * (1 - sil)), "阴刻剪影"))

    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    gap = 16
    sheet = Image.new("RGB", (cols * TILE + (cols + 1) * gap, rows * (TILE + 44) + (rows + 1) * gap), (236, 228, 214))
    for i, t in enumerate(tiles):
        sheet.paste(t, (gap + (i % cols) * (TILE + gap), gap + (i // cols) * (TILE + 44 + gap)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    print("已保存", out_path)


if __name__ == "__main__":
    main()
