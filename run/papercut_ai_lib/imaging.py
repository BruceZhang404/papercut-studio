"""Image I/O helpers: letterboxing, subject cutout, Lab-aware binarisation, rendering."""
from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .prompts import hex_to_rgb

WORK_SIZE = 1024
Image.MAX_IMAGE_PIXELS = 36_000_000


def load_rgb(path: str) -> np.ndarray:
    """Load JPEG/PNG/WebP, apply EXIF orientation and convert to RGB uint8."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def letterbox(rgb: np.ndarray, size: int, fill=(255, 255, 255), margin: float = 0.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Contain-fit an arbitrary aspect ratio photo into a square white canvas."""
    h, w = rgb.shape[:2]
    inner = size - 2 * int(round(size * margin))
    scale = inner / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:] = np.array(fill, dtype=np.uint8)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas, {"src_w": w, "src_h": h, "scale": round(scale, 4), "offset": [x0, y0], "fit": [nw, nh]}


def make_subject_cutout(rgb: np.ndarray, alpha: np.ndarray, size: int, fill_ratio: float = 0.84,
                        bg=(255, 255, 255)) -> tuple[np.ndarray, dict[str, Any]]:
    """Place the segmented subject on a clean white canvas as img2img initial image."""
    ys, xs = np.nonzero(alpha > 0.06)
    if len(xs) == 0:
        raise ValueError("empty subject mask")
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    # include a small safety margin around the subject bbox
    pad = int(round(0.02 * max(x1 - x0, y1 - y0)))
    x0, x1 = max(0, x0 - pad), min(rgb.shape[1], x1 + pad)
    y0, y1 = max(0, y0 - pad), min(rgb.shape[0], y1 + pad)
    crop_rgb = rgb[y0:y1, x0:x1].astype(np.float32)
    crop_a = alpha[y0:y1, x0:x1].astype(np.float32)
    ch, cw = crop_a.shape
    scale = fill_ratio * size / float(max(ch, cw))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    rgb_s = cv2.resize(crop_rgb, (nw, nh), interpolation=interp)
    a_s = np.clip(cv2.resize(crop_a, (nw, nh), interpolation=interp), 0.0, 1.0)
    a_s = cv2.GaussianBlur(a_s, (0, 0), 0.6)
    a3 = a_s[..., None]
    bgv = np.array(bg, dtype=np.float32)
    comp = rgb_s * a3 + bgv * (1.0 - a3)
    canvas = np.empty((size, size, 3), dtype=np.float32)
    canvas[:] = bgv
    xo, yo = (size - nw) // 2, (size - nh) // 2
    canvas[yo:yo + nh, xo:xo + nw] = comp
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    return out, {"bbox": [x0, y0, x1, y1], "resized": [nw, nh], "offset": [xo, yo], "scale": round(scale, 4)}
    # (crop saved by caller separately if needed)


def cutout_from_alpha(rgb: np.ndarray, alpha: np.ndarray, bg=(255, 255, 255)) -> np.ndarray:
    a3 = np.clip(alpha, 0, 1)[..., None].astype(np.float32)
    return np.clip(rgb.astype(np.float32) * a3 + np.array(bg, dtype=np.float32) * (1 - a3), 0, 255).astype(np.uint8)


def _otsu_threshold(score: np.ndarray) -> float:
    lo, hi = np.percentile(score, [0.2, 99.8])
    if hi - lo < 1e-6:
        return float(lo)
    s8 = np.clip((score - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    t8, _ = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(lo + (float(t8) / 255.0) * (hi - lo))


def binarize_art(art_rgb: np.ndarray, work_size: int = WORK_SIZE) -> tuple[np.ndarray, dict[str, Any]]:
    """Colour-aware foreground extraction from the red-paper AI artwork.

    Red paper is strongly positive on the CIELAB a* (red-green) axis, while
    white/cream background, paper-fibre texture, grey drop shadows and JPEG
    noise are close to neutral.  We build score = a* + 0.12*(85 - L*): the small
    darkness term recovers dark-crimson strokes and rejects pale pink shadows.
    Otsu picks the threshold, the score map is smoothly up-sampled to 1024 px
    and thresholded there for anti-aliased, smooth silhouette curves.

    Robustness fallback: when the img2img strength is too low the model may
    keep the photo's dark fur / clothing and only add red outlines.  The red
    measure then collapses to a thin fraction while a darkness measure
    (dark ink = paper) captures the complete subject silhouette.  If the red
    extraction is very sparse and darkness covers clearly more of the frame
    (but not most of it, which would be a dark background), we automatically
    switch to the darkness binarisation and flag it in the returned info.
    """
    img = art_rgb
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0].astype(np.float32) / 255.0 * 100.0
    a = lab[:, :, 1].astype(np.float32) - 128.0

    def _score_otsu(raw: np.ndarray):
        sc = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 1.15)
        thr_ = _otsu_threshold(sc)
        return sc, thr_, float((sc > thr_).mean())

    red_raw = a + 0.12 * (85.0 - L)
    dark_raw = (100.0 - L) + 0.35 * a
    score, thr, cov = _score_otsu(red_raw)
    cov_red = cov
    method = "lab-a-redness"
    dark_score, dark_thr, cov_dark = _score_otsu(dark_raw)
    fallback = False
    if cov_red < 0.012 or cov_red > 0.86:
        fallback = True
        fallback_reason = "red measure empty or degenerate"
    elif cov_red < 0.10 and 0.06 <= cov_dark <= 0.86 and cov_dark > max(0.08, 1.8 * cov_red):
        fallback = True
        fallback_reason = "red extraction sparse; photo-like dark subject preserved"
    if fallback:
        score, thr, cov = dark_score, dark_thr, cov_dark
        method = "lab-darkness-fallback"
    else:
        fallback_reason = ""
    if work_size != img.shape[0]:
        score_up = cv2.resize(score, (work_size, work_size), interpolation=cv2.INTER_CUBIC)
        mask = score_up > thr
    else:
        mask = score > thr
    # drop single-pixel / few-pixel noise produced by JPEG ringing
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    removed = 0
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        for i, area in enumerate(areas, start=1):
            if area < 8:
                mask[labels == i] = False
                removed += 1
    info = {
        "method": method,
        "fallback": bool(fallback),
        "fallback_reason": fallback_reason,
        "threshold": round(float(thr), 3),
        "red_coverage": round(cov_red, 5),
        "dark_coverage": round(cov_dark, 5),
        "a_range": [round(float(a.min()), 1), round(float(a.max()), 1)],
        "L_range": [round(float(L.min()), 1), round(float(L.max()), 1)],
        "specks_removed": removed,
        "paper_ratio_raw": round(float(mask.mean()), 5),
        "art_size": [int(img.shape[1]), int(img.shape[0])],
        "work_size": work_size,
    }
    return mask, info


def legacy_mask(rgb: np.ndarray, size: int = WORK_SIZE, threshold: float = 155.0) -> np.ndarray:
    """The pre-existing traditional photo import: grayscale threshold on letterboxed photo."""
    lb, _ = letterbox(rgb, size)
    gray = 0.299 * lb[:, :, 0].astype(np.float32) + 0.587 * lb[:, :, 1].astype(np.float32) + 0.114 * lb[:, :, 2].astype(np.float32)
    return gray < threshold


def render_rgba(mask: np.ndarray, paper_hex: str, bg_hex: str | None) -> Image.Image:
    """Paper colour on optional background; transparent when bg_hex is None."""
    h, w = mask.shape
    paper = np.array(hex_to_rgb(paper_hex), dtype=np.uint8)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    if bg_hex is not None:
        out[..., :3] = np.array(hex_to_rgb(bg_hex), dtype=np.uint8)
        out[..., 3] = 255
    out[mask, :3] = paper
    out[mask, 3] = 255
    return Image.fromarray(out, mode="RGBA")



def render_final_aa(mask: np.ndarray, paper_hex: str, bg_hex: str | None, sigma: float = 0.55) -> Image.Image:
    """Anti-aliased presentation render of the binary (already topology-optimised) mask.

    The binary mask remains the source of truth for SVG, canvas loading and
    metrics; this render only smooths the 1-pixel staircase for the PNG preview
    by compositing a lightly blurred coverage field.  Transparent background is
    supported (RGBA).
    """
    h, w = mask.shape
    cover = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), float(sigma))
    cover = np.clip(cover, 0.0, 1.0)
    paper = np.array(hex_to_rgb(paper_hex), dtype=np.float32)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    if bg_hex is None:
        out[..., :3] = np.round(paper).astype(np.uint8)
        out[..., 3] = np.round(cover * 255.0).astype(np.uint8)
    else:
        bg = np.array(hex_to_rgb(bg_hex), dtype=np.float32)
        rgb = bg[None, None, :] * (1.0 - cover[..., None]) + paper[None, None, :] * cover[..., None]
        out[..., :3] = np.round(np.clip(rgb, 0, 255)).astype(np.uint8)
        out[..., 3] = 255
    return Image.fromarray(out, mode="RGBA")


def render_rgb_on_white(mask: np.ndarray, paper_hex: str, size: int | None = None) -> Image.Image:
    h, w = mask.shape
    paper = np.array(hex_to_rgb(paper_hex), dtype=np.uint8)
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[:] = 255
    arr[mask] = paper
    im = Image.fromarray(arr, mode="RGB")
    if size and size != w:
        im = im.resize((size, size), Image.LANCZOS)
    return im


def render_bw(mask: np.ndarray, paper_black: bool = True, size: int | None = None) -> Image.Image:
    arr = np.where(mask, 0, 255).astype(np.uint8) if paper_black else np.where(mask, 255, 0).astype(np.uint8)
    im = Image.fromarray(arr, mode="L")
    if size and size != arr.shape[0]:
        im = im.resize((size, size), Image.LANCZOS)
    return im


def to_png_bytes(im: Image.Image, optimize: bool = True) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=optimize)
    return buf.getvalue()


def data_url_bytes(data: bytes, mime: str = "image/png") -> str:
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode("ascii"))


def data_url_image(im: Image.Image, mime: str = "image/png", quality: int | None = None) -> str:
    buf = io.BytesIO()
    if mime == "image/jpeg":
        im.convert("RGB").save(buf, format="JPEG", quality=quality or 88, optimize=True)
    else:
        im.save(buf, format="PNG", optimize=True)
    return data_url_bytes(buf.getvalue(), mime)


def thumb(im: Image.Image, size: int = 640) -> Image.Image:
    if im.width <= size and im.height <= size:
        return im
    return im.resize((size, int(round(im.height * size / im.width))), Image.LANCZOS)
