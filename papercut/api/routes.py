"""FastAPI 路由：把剪纸算法封装成前端可调用的 JSON 接口。

图像与蒙版一律用 data URL（PNG）传输，蒙版为 8 位灰度图：255 = 有纸，0 = 镂空。
"""
from __future__ import annotations

import os
import threading
import time
import traceback

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import connectivity, halftone, imgio, rosette, sdf, stylize, symmetry, textcut

router = APIRouter(prefix="/api")

MAX_SIDE = 2048
T2I_IDLE_SECONDS = float(os.environ.get("PAPERCUT_T2I_IDLE", "300"))  # 文生图模型闲置多久后卸载（秒）
_t2i_last_use = 0.0
_t2i_lock = threading.Lock()
_t2i = None  # 全局只保留一份文生图管线，避免每次请求都重新加载


def _get_t2i():
    global _t2i
    if _t2i is None:
        from .. import text2img as t2i

        _t2i = t2i.Text2Image()
    return _t2i


def _t2i_watchdog() -> None:
    """文生图模型占好几 GB 内存，闲置几分钟后自动卸载。"""
    global _t2i_last_use
    while True:
        time.sleep(min(30.0, max(1.0, T2I_IDLE_SECONDS / 4)))
        with _t2i_lock:
            if _t2i_last_use and time.time() - _t2i_last_use > T2I_IDLE_SECONDS:
                try:
                    if _t2i is not None:
                        _t2i.unload()
                except Exception:
                    traceback.print_exc()
                _t2i_last_use = 0.0


threading.Thread(target=_t2i_watchdog, daemon=True, name="t2i-watchdog").start()


def _fail(exc: Exception) -> HTTPException:
    traceback.print_exc()
    return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


def _load_mask(data_url: str, max_side: int = MAX_SIDE) -> np.ndarray:
    m = imgio.dataurl_to_mask(data_url)
    h, w = m.shape
    if max(h, w) > max_side:
        raise HTTPException(400, f"蒙版尺寸过大（{w}x{h}），上限 {max_side}")
    return m


def _fit_square(rgb: np.ndarray, size: int) -> np.ndarray:
    """把图像等比缩放并居中放进 size×size 的白底画布。"""
    import cv2

    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), 255, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


class PrepareReq(BaseModel):
    image: str
    size: int = Field(1024, ge=256, le=2048)
    segment: bool = True


@router.get("/status")
def status() -> dict:
    from ..models import saliency as sal

    s = sal.SaliencyModel()
    t = _get_t2i()
    return {
        "saliency": s.available,
        "text2img": t.available,
        "text2img_loaded": t.loaded,
        "fonts": textcut.available_fonts(),
        "motif_types": _motif_info(),
        "rosette_presets": [{"key": k, "label": v["label"], "folds": v["folds"]} for k, v in rosette.PRESETS.items()],
        "stylize_modes": list(stylize.MODES),
        "symmetry_kinds": list(symmetry.KINDS),
        "halftone_shapes": list(halftone.SHAPES),
        "frame_shapes": ["none", "circle", "square", "diamond", "rounded"],
    }


def _motif_info() -> list[dict]:
    try:
        from .. import motifs

        return [{"key": k, **motifs.MOTIF_INFO.get(k, {})} for k in motifs.MOTIF_TYPES]
    except Exception:
        return []


@router.post("/prepare")
def prepare(req: PrepareReq) -> dict:
    """上传的照片 → 画布尺寸的图像 + 显著性主体蒙版。"""
    t0 = time.time()
    try:
        rgb = _fit_square(imgio.dataurl_to_rgb(req.image), req.size)
        out: dict = {"image": imgio.image_to_dataurl(rgb), "size": req.size}
        if req.segment:
            from ..models import saliency as sal

            model = sal.SaliencyModel()
            if not model.available:
                raise HTTPException(
                    503,
                    "分割网络权重不存在（papercut/models/weights/saliency_resunet.pt）。"
                    "请先运行 scripts/download_weights.py 下载，或按 README 重新训练",
                )
            out["saliency"] = imgio.mask_to_dataurl(model.predict(rgb))
        out["time_ms"] = round((time.time() - t0) * 1000)
        return out
    except HTTPException:
        raise
    except Exception as exc:
        raise _fail(exc)


class Text2ImgReq(BaseModel):
    prompt: str
    steps: int = Field(1, ge=1, le=4)
    seed: int | None = None
    n: int = Field(4, ge=1, le=6)
    size: int = Field(512, ge=256, le=768)
    plain_background: bool = True


@router.post("/text2img")
def text2img(req: Text2ImgReq) -> dict:
    """文字描述 → 图像（SD-Turbo，本地推理）。"""
    global _t2i_last_use
    t0 = time.time()
    try:
        gen = _get_t2i()
        if not gen.available:
            raise HTTPException(503, "文生图模型尚未下载（data/models/sd-turbo），请查看 README 的下载步骤")
        with _t2i_lock:
            gen.load()
            _t2i_last_use = time.time()
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(400, "请输入文字描述")
        full = prompt + (", single object, centered, on a plain white backdrop, product photo" if req.plain_background else "")
        base_seed = req.seed if req.seed is not None else int(time.time() * 1000) % (2**31)
        images, infos = [], []
        for i in range(req.n):
            img, info = gen.generate(full, seed=base_seed + i, steps=req.steps, size=req.size)
            images.append(imgio.pil_to_dataurl(img))
            infos.append(info)
            with _t2i_lock:
                _t2i_last_use = time.time()
        return {"images": images, "infos": infos, "prompt": full, "time_ms": round((time.time() - t0) * 1000)}
    except HTTPException:
        raise
    except Exception as exc:
        raise _fail(exc)


class StylizeReq(BaseModel):
    image: str
    mask: str
    params: dict = Field(default_factory=dict)


@router.post("/stylize")
def stylize_endpoint(req: StylizeReq) -> dict:
    """照片 + 主体蒙版 → 剪纸图案（阳刻 / 阴刻 / 线刻 / 半调 / 线描 / 套色分层）。"""
    t0 = time.time()
    try:
        rgb = imgio.dataurl_to_rgb(req.image)
        mask = _load_mask(req.mask)
        if rgb.shape[:2] != mask.shape:
            raise HTTPException(400, "图像与蒙版尺寸不一致")
        res = stylize.stylize(rgb, mask, req.params)
        out: dict = {"info": res["info"], "mode": res["mode"]}
        if res.get("layers"):
            out["layers"] = [
                {"mask": imgio.mask_to_dataurl(l["mask"]), "color": l["color"], "name": l["name"]}
                for l in res["layers"]
            ]
            out["mask"] = out["layers"][0]["mask"]
        else:
            out["mask"] = imgio.mask_to_dataurl(res["mask"])
        out["time_ms"] = round((time.time() - t0) * 1000)
        return out
    except HTTPException:
        raise
    except Exception as exc:
        raise _fail(exc)


class HollowReq(BaseModel):
    mask: str
    params: dict = Field(default_factory=dict)
    region: str | None = None


@router.post("/hollow")
def hollow(req: HollowReq) -> dict:
    """镂空：在蒙版上刻出装饰纹样。"""
    t0 = time.time()
    try:
        from .. import motifs

        mask = _load_mask(req.mask)
        params = dict(req.params)
        if req.region:
            region = _load_mask(req.region)
            if region.shape != mask.shape:
                raise HTTPException(400, "选区与蒙版尺寸不一致")
            params["region"] = region
        new, info = motifs.apply_hollow(mask, params)
        return {"mask": imgio.mask_to_dataurl(new), "info": info, "time_ms": round((time.time() - t0) * 1000)}
    except HTTPException:
        raise
    except Exception as exc:
        raise _fail(exc)


class ConnectReq(BaseModel):
    mask: str
    params: dict = Field(default_factory=dict)


@router.post("/connect")
def connect(req: ConnectReq) -> dict:
    """自动连接修复：加桥、丢弃纸屑、加固细颈。"""
    t0 = time.time()
    try:
        mask = _load_mask(req.mask)
        p = {"width": 6.0, "max_len": 200.0, "min_island_area": 40, "strengthen": 0.0, "fillet": True}
        p.update(req.params)
        new, report = connectivity.repair(mask, **p)
        report["stats"] = connectivity.analyze(new)
        return {"mask": imgio.mask_to_dataurl(new), "report": report, "time_ms": round((time.time() - t0) * 1000)}
    except Exception as exc:
        raise _fail(exc)


class AnalyzeReq(BaseModel):
    mask: str
    weak_width: float = 3.0
    overlay: bool = True


@router.post("/analyze")
def analyze(req: AnalyzeReq) -> dict:
    """连通性体检：纸片数、镂空数、薄弱点。"""
    try:
        from PIL import Image

        mask = _load_mask(req.mask)
        weak, _, min_th = connectivity._geometry(mask, req.weak_width)
        out: dict = {"stats": connectivity.analyze(mask, req.weak_width, weak, min_th)}
        if req.overlay:
            out["overlay"] = imgio.pil_to_dataurl(Image.fromarray(connectivity.overlay(mask, req.weak_width, weak), "RGBA"))
        return out
    except Exception as exc:
        raise _fail(exc)


class SymmetryReq(BaseModel):
    mask: str
    kind: str = "none"
    folds: int = Field(8, ge=2, le=24)
    mode: str = "union"


@router.post("/symmetry")
def symmetry_endpoint(req: SymmetryReq) -> dict:
    """折叠对称：把基本域内的图案按对称群展开。"""
    try:
        mask = _load_mask(req.mask)
        new = symmetry.apply(mask, req.kind, req.folds, req.mode)
        return {
            "mask": imgio.mask_to_dataurl(new),
            "fold_lines": symmetry.fold_lines(mask.shape, req.kind, req.folds),
            "stats": connectivity.analyze(new),
        }
    except Exception as exc:
        raise _fail(exc)


class MorphReq(BaseModel):
    mask: str
    op: str = "smooth"
    radius: float = 2.0
    min_paper: int = 0
    min_hole: int = 0
    keep_thin: float = 0.0


@router.post("/morph")
def morph(req: MorphReq) -> dict:
    """通用后处理：膨胀 / 腐蚀 / 开 / 闭 / 平滑 / 去碎屑 / 填孔。"""
    try:
        mask = _load_mask(req.mask)
        op = req.op
        if op in ("dilate", "erode", "open", "close"):
            new = sdf.morph(mask, op, req.radius)
        elif op == "smooth":
            new = sdf.smooth_shape(mask, req.radius, req.keep_thin)
        elif op == "clean":
            new = sdf.clean(mask, req.min_paper, req.min_hole)
        elif op == "fill_holes":
            new = sdf.fill_holes(mask)
        elif op == "invert":
            new = 1.0 - (mask > 0.5).astype(np.float32)
        else:
            raise HTTPException(400, f"未知操作: {op}")
        return {"mask": imgio.mask_to_dataurl(new), "stats": connectivity.analyze(new)}
    except HTTPException:
        raise
    except Exception as exc:
        raise _fail(exc)


class TextCutReq(BaseModel):
    text: str = "囍"
    size: int = Field(1024, ge=256, le=2048)
    font_key: str = "mashanzheng"
    layout: str = "auto"
    frame: str = "circle"
    style: str = "positive"
    ornament: str = "sawtooth"
    weight: int | None = None
    border: float = Field(0.16, ge=0.04, le=0.4)
    folds: int = Field(8, ge=2, le=24)


@router.post("/textcut")
def textcut_endpoint(req: TextCutReq) -> dict:
    """文字剪纸。"""
    t0 = time.time()
    try:
        res = textcut.text_papercut(**req.model_dump())
        return {"mask": imgio.mask_to_dataurl(res["mask"]), "info": res["info"], "time_ms": round((time.time() - t0) * 1000)}
    except Exception as exc:
        raise _fail(exc)


class RosetteReq(BaseModel):
    size: int = Field(1024, ge=256, le=2048)
    preset: str | None = None
    folds: int = Field(8, ge=2, le=24)
    seed: int = 0
    center_text: str | None = None
    center_style: str = "negative"
    center_radius: float = Field(0.14, ge=0.05, le=0.4)
    font_key: str = "mashanzheng"


@router.post("/rosette")
def rosette_endpoint(req: RosetteReq) -> dict:
    """程序化团花。preset 可为 classic / lotus / sun / coin / random。"""
    t0 = time.time()
    try:
        center = None
        if req.center_text:
            center = {"type": "text", "text": req.center_text, "radius": req.center_radius, "style": req.center_style}
        res = rosette.make_rosette(
            size=req.size, folds=req.folds, preset=req.preset, seed=req.seed, center=center,
            text_mask_fn=textcut.text_mask_fn(req.font_key),
        )
        return {
            "mask": imgio.mask_to_dataurl(res["mask"]), "folds": res["folds"], "rings": res["rings"],
            "center": res["center"], "info": res["info"], "time_ms": round((time.time() - t0) * 1000),
        }
    except Exception as exc:
        raise _fail(exc)


class SnowflakeReq(BaseModel):
    size: int = Field(1024, ge=256, le=2048)
    seed: int = 0
    arms: int = Field(6, ge=3, le=12)
    levels: int = Field(2, ge=0, le=3)
    density: float = Field(1.0, ge=0.4, le=2.0)


@router.post("/snowflake")
def snowflake_endpoint(req: SnowflakeReq) -> dict:
    try:
        res = rosette.snowflake(**req.model_dump())
        return {"mask": imgio.mask_to_dataurl(res["mask"]), "folds": res["folds"], "info": res["info"]}
    except Exception as exc:
        raise _fail(exc)


class VectorizeReq(BaseModel):
    mask: str
    max_error: float = Field(0.6, ge=0.1, le=5.0)
    upscale: int = Field(1, ge=1, le=4)


@router.post("/vectorize")
def vectorize_endpoint(req: VectorizeReq) -> dict:
    """蒙版 → 贝塞尔曲线 SVG 路径。"""
    t0 = time.time()
    try:
        from .. import vectorize

        res = vectorize.vectorize(_load_mask(req.mask), max_error=req.max_error, upscale=req.upscale)
        res["time_ms"] = round((time.time() - t0) * 1000)
        return res
    except Exception as exc:
        raise _fail(exc)


class ExportLayer(BaseModel):
    mask: str
    color: str = "#C8102E"
    name: str = "图层"
    visible: bool = True


class ExportSvgReq(BaseModel):
    layers: list[ExportLayer]
    title: str = "剪纸作品"
    size_mm: float = Field(150.0, ge=10, le=2000)
    fold_kind: str = "none"
    fold_folds: int = 8
    max_error: float = 0.6
    upscale: int = Field(2, ge=1, le=4)


@router.post("/export/svg")
def export_svg(req: ExportSvgReq) -> dict:
    """导出可直接用于刻字机 / 激光切割的 SVG：每层一条路径 + 折痕线 + 统计信息。"""
    t0 = time.time()
    try:
        from .. import vectorize
        from xml.sax.saxutils import escape

        layers = [l for l in req.layers if l.visible]
        if not layers:
            raise HTTPException(400, "没有可见图层")
        masks = [_load_mask(l.mask) for l in layers]
        h, w = masks[0].shape
        for m in masks[1:]:
            if m.shape != (h, w):
                raise HTTPException(400, "图层尺寸不一致")
        scale = req.size_mm / max(h, w)
        parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{req.size_mm:.2f}mm" height="{req.size_mm * h / w:.2f}mm" '
            f'viewBox="-0.5 -0.5 {w} {h}">',
            f"<title>{escape(req.title)}</title>",
            "<!-- 由「剪纸工坊」生成：实线为剪切线，虚线为折痕；坐标单位为像素，1 像素 = "
            f"{scale:.4f} mm -->",
        ]
        stats = []
        for i, (layer, m) in enumerate(zip(layers, masks)):
            res = vectorize.vectorize(m, max_error=req.max_error, upscale=req.upscale)
            k = 1.0 / req.upscale
            transform = f' transform="scale({k})"' if req.upscale != 1 else ""
            parts.append(
                f'<g id="layer-{i + 1}" data-name="{escape(layer.name)}"{transform}>'
                f'<path d="{res["path"]}" fill="{layer.color}" fill-rule="evenodd" stroke="#000" stroke-width="0.4"/></g>'
            )
            stats.append(
                {"name": layer.name, "color": layer.color, "contours": res["contours"], "holes": res["holes"],
                 "cut_length_px": round(res["cut_length"], 1), "cut_length_mm": round(res["cut_length"] * scale, 1),
                 "segments": res["points"]}
            )
        lines = symmetry.fold_lines((h, w), req.fold_kind, req.fold_folds)
        if lines:
            parts.append('<g id="fold-lines" fill="none" stroke="#1E88E5" stroke-width="1" stroke-dasharray="8 6">')
            for ln in lines:
                dash = "" if ln["type"] == "valley" else ' stroke-dasharray="2 6"'
                parts.append(
                    f'<line x1="{ln["a"][0]:.1f}" y1="{ln["a"][1]:.1f}" x2="{ln["b"][0]:.1f}" y2="{ln["b"][1]:.1f}"{dash}/>'
                )
            parts.append("</g>")
        parts.append("</svg>")
        return {"svg": "\n".join(parts), "stats": stats, "time_ms": round((time.time() - t0) * 1000)}
    except HTTPException:
        raise
    except Exception as exc:
        raise _fail(exc)
