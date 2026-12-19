#!/usr/bin/env python3
"""JianChun AI image-to-papercut pipeline (CLI + library entry point).

    photo ──▶ [optional deep subject cutout] ──▶ Z-Image-Turbo img2img (GPU)
          ──▶ CIELAB colour-aware binarisation ──▶ island removal + organic bridging
          ──▶ local thin-line repair + small-hole filling ──▶ 1024 PNG + smooth SVG
          ──▶ stage images + metrics JSON

Run from anywhere: the script resolves the JianChun `run/` directory from its
own location, so `sd-cli`, models and library modules are always found.

Exit codes: 0 success, 1 pipeline error (a JSON with ok=false is written when
--json-out is supplied), 2 bad arguments.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

RUN_DIR = Path(__file__).resolve().parent
if str(RUN_DIR) not in sys.path:
    sys.path.insert(0, str(RUN_DIR))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from papercut_ai_lib import __version__  # noqa: E402
from papercut_ai_lib import imaging, prompts, segment, topology, vectorize  # noqa: E402

WORK_SIZE = 1024
GEN_SIZE_DEFAULT = 768
SD_MODELS = [
    ("models/z_image_turbo-Q4_0.gguf", 3683370944),
    ("models/Qwen3-4B-Instruct-2507-Q4_K_S.gguf", 2383309920),
    ("models/ae.safetensors", 335304388),
]
DEFAULT_PAPER = "#c9271c"
DEFAULT_BG = "#fffdf7"


class PipelineError(RuntimeError):
    """User-facing pipeline error."""


# ----------------------------------------------------------------------------- args
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="纸上生花 图生剪纸：深度学习图像艺术化 + 拓扑/可剪性优化")
    p.add_argument("--input", required=True, help="输入原图路径（JPEG/PNG/WebP）")
    p.add_argument("--out-dir", default="", help="输出目录（保存各阶段 PNG、SVG、指标）")
    p.add_argument("--json-out", default="", help="把完整结果 JSON 写入该路径（供 Go 服务端读取）")
    p.add_argument("--data-urls", action="store_true", help="JSON 中内嵌各阶段 dataURL（Go 服务使用）")
    p.add_argument("--art", default="", help="调试/回归：复用已有 AI 艺术稿，跳过 GPU 生成与去背景")
    p.add_argument("--prompt", default="", help="可选补充描述（如：一只戴围巾的巴哥犬）")
    p.add_argument("--mode", default="smart", choices=["smart", "yang", "yin", "yinyang"], help="刻法")
    p.add_argument("--decoration", type=float, default=0.62, help="纹样/装饰细节强度 0.2–1.0")
    p.add_argument("--strength", type=float, default=0.90, help="img2img 艺术化程度 0.70–0.96（默认 0.90）")
    p.add_argument("--steps", type=int, default=8, help="采样步数 4–12")
    p.add_argument("--size", type=int, default=GEN_SIZE_DEFAULT, choices=[512, 640, 768, 1024], help="生成尺寸")
    p.add_argument("--seed", type=int, default=-1, help="随机种子，-1 为随机")
    p.add_argument("--threads", type=int, default=12, help="sd-cli CPU 线程数")
    p.add_argument("--timeout", type=float, default=180.0, help="sd-cli 超时（秒）")
    p.add_argument("--remove-bg", dest="remove_bg", action="store_true", help="启用深度主体分割去除背景（默认）")
    p.add_argument("--no-bg", dest="remove_bg", action="store_false", help="不去背景，直接以原照片构图作为初始图")
    p.set_defaults(remove_bg=True)
    p.add_argument("--force-connected", dest="force_connected", action="store_true", help="强制连通：所有非噪声孤岛都自动搭桥（默认）")
    p.add_argument("--no-force-connected", dest="force_connected", action="store_false", help="关闭自动搭桥，仅清理极小噪点")
    p.set_defaults(force_connected=True)
    p.add_argument("--bridge-strength", type=float, default=1.0, help="自动搭桥强度 0.5–2.0")
    p.add_argument("--min-width-mm", type=float, default=0.6, help="最小纸线条宽度 mm")
    p.add_argument("--min-hole-mm", type=float, default=1.5, help="最小镂空直径 mm（0 关闭）")
    p.add_argument("--size-cm", type=float, default=21.0, help="成品作品边长 cm（换算 px/mm）")
    p.add_argument("--paper-color", default=DEFAULT_PAPER, help="纸色 #rrggbb")
    p.add_argument("--bg-color", default=DEFAULT_BG, help="背景色 #rrggbb，或 transparent")
    p.add_argument("--sd-cli", default="", help="覆盖 sd-cli 路径（测试用）")
    p.add_argument("--version", action="version", version="papercut_ai " + __version__)
    return p


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ----------------------------------------------------------------------------- sd-cli
def _tail(path: Path, n: int = 500) -> str:
    try:
        data = path.read_bytes()[-n:]
        return data.decode("utf-8", errors="ignore").replace("\x00", "").strip()
    except Exception:
        return ""


def run_sd_cli(run_dir: Path, init_path: Path, art_path: Path, prompt: str, strength: float,
               steps: int, size: int, seed: int, threads: int, log_path: Path,
               timeout: float = 180.0, sd_cli: str = "") -> float:
    """Invoke the bundled stable-diffusion.cpp binary in img2img mode."""
    sd = Path(sd_cli) if sd_cli else (run_dir / "cuda" / "sd-cli")
    if not sd.is_file():
        raise PipelineError("未找到本地推理引擎 run/cuda/sd-cli，请使用完整的 JianChun 发行包")
    missing = []
    for rel, expected in SD_MODELS:
        f = run_dir / rel
        if not f.is_file() or f.stat().st_size != expected:
            missing.append(rel)
    if missing:
        raise PipelineError("模型文件缺失或不完整：" + "、".join(missing) + "。请重新运行下载脚本补齐模型。")
    args = [
        str(sd),
        "--diffusion-model", "models/z_image_turbo-Q4_0.gguf",
        "--llm", "models/Qwen3-4B-Instruct-2507-Q4_K_S.gguf",
        "--vae", "models/ae.safetensors",
        "--cfg-scale", "1", "--steps", str(int(steps)),
        "-W", str(int(size)), "-H", str(int(size)), "-s", str(int(seed)),
        "--mmap", "--sampling-method", "euler", "-t", str(int(max(1, min(threads, os.cpu_count() or 8)))),
        "-i", str(init_path), "--strength", ("%.3f" % float(strength)).rstrip("0").rstrip("."),
        "-p", prompt, "-o", str(art_path),
    ]
    env = os.environ.copy()
    cuda_dir = str(run_dir / "cuda")
    env["LD_LIBRARY_PATH"] = cuda_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    t0 = time.time()
    with open(log_path, "wb") as lf:
        proc = subprocess.Popen(args, cwd=str(run_dir), stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)

        def _kill():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill()
            raise PipelineError("AI 艺术化生成超时（超过 %d 秒），请降低生成尺寸或重试" % int(timeout))
        except BaseException:
            _kill()
            raise
    elapsed = time.time() - t0
    if rc != 0:
        tail = _tail(log_path, 700)
        raise PipelineError("AI 艺术化生成失败（sd-cli 退出码 %d）：%s" % (rc, tail[-320:] or "无日志"))
    if not art_path.is_file() or art_path.stat().st_size < 1024:
        raise PipelineError("AI 艺术化生成失败：推理引擎没有输出有效图片")
    return round(elapsed, 2)


# ----------------------------------------------------------------------------- pipeline
def run_pipeline(args, out_dir: Path, json_out: Path | None = None) -> dict[str, Any]:
    t_start = time.time()
    warnings: list[str] = []
    timings: dict[str, float] = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- normalise parameters
    strength = clamp(float(args.strength), 0.50, 0.98)
    steps = int(clamp(int(args.steps), 1, 16))
    size = int(args.size)
    threads = int(clamp(int(args.threads), 1, 32))
    decoration = clamp(float(args.decoration), 0.0, 1.0)
    bridge_strength = clamp(float(args.bridge_strength), 0.3, 2.5)
    size_cm = clamp(float(args.size_cm), 5.0, 120.0)
    min_width_mm = clamp(float(args.min_width_mm), 0.0, 8.0)
    min_hole_mm = clamp(float(args.min_hole_mm), 0.0, 20.0)
    paper_hex = prompts.normalize_hex(args.paper_color, DEFAULT_PAPER)
    bg_raw = (args.bg_color or "").strip().lower()
    bg_hex = None if bg_raw in ("transparent", "none", "") else prompts.normalize_hex(bg_raw, DEFAULT_BG)
    seed = int(args.seed)
    if seed < 0:
        seed = random.SystemRandom().randint(0, 2_147_483_647)
    seed = int(seed) % 2_147_483_648
    px_per_mm = WORK_SIZE / (size_cm * 10.0)
    min_width_px = min_width_mm * px_per_mm
    min_hole_px = min_hole_mm * px_per_mm
    prompt_extra = " ".join((args.prompt or "").split())[:260]

    # ---- 1. load source photo
    t0 = time.time()
    input_path = Path(args.input)
    if not input_path.is_file():
        raise PipelineError("找不到输入图片")
    try:
        rgb = imaging.load_rgb(str(input_path))
    except Exception as exc:
        raise PipelineError("图片解码失败，请上传 JPEG/PNG/WebP 图片（≤15 MB）") from exc
    src_h, src_w = rgb.shape[:2]
    timings["load_ms"] = round((time.time() - t0) * 1000, 1)
    orig_lb, lb_meta = imaging.letterbox(rgb, WORK_SIZE)
    Image.fromarray(orig_lb).save(out_dir / "01_original.png", optimize=True)

    # ---- 2. optional deep subject segmentation + cutout
    stages: list[dict[str, Any]] = [{
        "key": "original", "label": "原图", "path": "01_original.png", "mime": "image/jpeg", "size": 640,
    }]
    has_subject = False
    seg_meta: dict[str, Any] = {"attempted": bool(args.remove_bg and not args.art)}
    t0 = time.time()
    init_rgb = None
    init_source = "original-letterbox"
    if seg_meta["attempted"]:
        try:
            alpha = segment.foreground_alpha(rgb, str(RUN_DIR))
            alpha = segment.clean_alpha(alpha)
            cov = float((alpha > 0.35).mean())
            seg_meta["coverage"] = round(cov, 4)
            if cov < 0.15 or cov > 0.92:
                seg_meta["accepted"] = False
                seg_meta["reason"] = "coverage_out_of_range"
                warnings.append("主体分割置信度不足（显著主体仅占画面 %.0f%%），已保留原图构图继续生成" % (cov * 100))
            else:
                cutout, cut_meta = imaging.make_subject_cutout(rgb, alpha, size, fill_ratio=0.84)
                Image.fromarray(cutout).save(out_dir / "init.png", optimize=True)
                Image.fromarray(cutout).save(out_dir / "02_subject.png", optimize=True)
                stages.append({"key": "subject", "label": "去背景主体", "path": "02_subject.png", "mime": "image/png", "size": 640})
                Image.fromarray((alpha * 255).astype(np.uint8), mode="L").save(out_dir / "02_subject_mask.png", optimize=True)
                seg_meta.update({"accepted": True, "model": "DeepLabV3-MobileNetV3 (COCO/VOC)", "cutout": cut_meta})
                init_rgb = cutout
                init_source = "subject-cutout-white"
                has_subject = True
        except segment.SegmentationUnavailable as exc:
            seg_meta["accepted"] = False
            seg_meta["reason"] = "unavailable"
            warnings.append("去背景未启用：" + str(exc))
        except Exception as exc:  # never let optional segmentation break the pipeline
            seg_meta["accepted"] = False
            seg_meta["reason"] = "error: " + type(exc).__name__
            warnings.append("去背景失败，已回退为原图构图：" + str(exc)[:120])
    timings["seg_ms"] = round((time.time() - t0) * 1000, 1)
    if init_rgb is None:
        init_rgb, _meta = imaging.letterbox(rgb, size)
        init_source = "original-letterbox"
        seg_meta["accepted"] = False if seg_meta["attempted"] else seg_meta.get("accepted")

    # ---- 3. prompt + img2img generation (or reuse --art for offline regression)
    auto_mode = "yinyang"
    try:
        legacy_cov = float(imaging.legacy_mask(rgb, 256).mean())
        auto_mode = "yin" if legacy_cov > 0.55 else ("yang" if legacy_cov < 0.20 else "yinyang")
    except Exception:
        pass
    prompt_info = prompts.build_prompt(args.mode, decoration, prompt_extra, has_subject, auto=auto_mode)
    if args.mode == "smart":
        prompt_info["smart_auto"] = auto_mode
    timings["gen_ms"] = 0.0
    art_path = out_dir / "03_ai_art.png"
    t0 = time.time()
    if args.art:
        try:
            with Image.open(args.art) as im:
                art_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            art_rgb.copy()
            Image.fromarray(art_rgb).save(art_path, optimize=True)
            init_meta = {"source": "reused-art", "init": init_source}
        except Exception as exc:
            raise PipelineError("无法读取 --art 指定的艺术稿") from exc
    else:
        init_path = out_dir / "init.png"
        Image.fromarray(init_rgb).save(init_path, optimize=True)
        gen_seconds = run_sd_cli(
            RUN_DIR, init_path, art_path, prompt_info["prompt"], strength, steps, size, seed, threads,
            out_dir / "sd.log", timeout=float(args.timeout), sd_cli=args.sd_cli,
        )
        timings["gen_ms"] = round(gen_seconds * 1000, 1)
        try:
            with Image.open(art_path) as im:
                art_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        except Exception as exc:
            raise PipelineError("AI 艺术稿无法解码：" + str(exc)[:100]) from exc
        init_meta = {"source": "z-image-turbo-img2img", "init": init_source, "strength": round(strength, 3),
                     "steps": steps, "seed": seed, "size": size, "seconds": gen_seconds}
    # normalise AI art to a readable RGB copy for the stage gallery
    stages.append({"key": "art", "label": "AI 艺术稿", "path": "03_ai_art.png", "mime": "image/jpeg", "size": 640})

    # ---- 4. colour-aware binarisation
    t0 = time.time()
    mask_bin, bin_info = imaging.binarize_art(art_rgb, WORK_SIZE)
    timings["binarize_ms"] = round((time.time() - t0) * 1000, 1)
    if bin_info["method"] != "lab-a-redness":
        warnings.append("AI 艺术稿中红色纸面很少（可能艺术化程度偏低、仍保留照片暗部），已自动改用暗度感知二值化；建议把艺术化程度调到 0.90 左右获得更完整的纸面纹样")
    if not mask_bin.any():
        raise PipelineError("二值化后没有提取到纸面，请提高艺术化程度或更换图片重试")
    imaging.render_bw(mask_bin, True).save(out_dir / "_binary_mask.png")
    imaging.render_rgb_on_white(mask_bin, paper_hex).save(out_dir / "04_binary.png", optimize=True)
    raw_metrics = topology.mask_metrics(mask_bin, px_per_mm, min_width_px, min_hole_px)
    stages.append({"key": "binary", "label": "颜色感知二值化", "path": "04_binary.png", "mime": "image/png", "size": 640})

    # ---- 5. topology: noise cleanup, island bridging
    t0 = time.time()
    force = bool(args.force_connected)
    mask_bridged, bridge_info = topology.plan_and_bridge(
        mask_bin, force_connected=force, px_per_mm=px_per_mm, min_width_px=min_width_px,
        bridge_strength=bridge_strength, guide=None,
    )
    timings["bridge_ms"] = round((time.time() - t0) * 1000, 1)
    bridged_metrics = topology.mask_metrics(mask_bridged, px_per_mm, min_width_px, min_hole_px)

    # ---- 6. cuttability: local thin-line repair + small-hole filling
    t0 = time.time()
    thin_info: dict[str, Any] = {}
    hole_info: dict[str, Any] = {}
    mask_thick = mask_bridged.copy()
    for pass_no in range(2):
        if min_width_px > 1.05:
            mask_thick, thin_info = topology.repair_thin(mask_thick, min_width_px)
            thin_info["result_thin_ratio"] = round(float(topology.thin_mask(mask_thick, min_width_px)[0].sum()) / max(1, int(mask_thick.sum())), 5)
            thin_info["result_thin_px"] = int(topology.thin_mask(mask_thick, min_width_px)[0].sum())
        else:
            thin_info = {"radius_px": 0, "iterations": 0, "thin_px_before": 0, "thin_px_after": 0,
                         "thin_ratio_before": 0.0, "thin_ratio_after": 0.0, "thickened_px": 0, "skipped": True}
        pre_holes = topology.holes_info(mask_thick)
        small_before = [h for h in pre_holes if h["diameter"] < min_hole_px - 1e-6]
        if min_hole_px > 1.0 and small_before:
            mask_thick, hole_info = topology.fill_small_holes(mask_thick, min_hole_px)
            hole_info["holes_before"] = len(pre_holes)
            hole_info["small_holes_before"] = len(small_before)
            hole_info["holes_after"] = len(topology.holes_info(mask_thick))
            hole_info["small_holes_after"] = len([h for h in topology.holes_info(mask_thick) if h["diameter"] < min_hole_px - 1e-6])
        else:
            hole_info = {"holes": len(pre_holes), "filled": 0, "filled_area": 0, "holes_before": len(pre_holes),
                         "small_holes_before": len(small_before), "holes_after": len(pre_holes),
                         "small_holes_after": len(small_before)}
        residual_thin = topology.thin_mask(mask_thick, min_width_px)[0].sum() if min_width_px > 1.05 else 0
        residual_small = len([h for h in topology.holes_info(mask_thick) if h["diameter"] < min_hole_px - 1e-6]) if min_hole_px > 1.0 else 0
        if residual_thin == 0 and residual_small == 0:
            break
    mask_final = mask_thick
    final_metrics = topology.mask_metrics(mask_final, px_per_mm, min_width_px, min_hole_px)
    timings["cuttability_ms"] = round((time.time() - t0) * 1000, 1)
    # stages: topology preview = after bridging + thin-line repair (before hole filling)
    imaging.render_rgb_on_white(mask_thick, paper_hex).save(out_dir / "05_topology.png", optimize=True)
    stages.append({"key": "topology", "label": "连通与可剪性修复", "path": "05_topology.png", "mime": "image/png", "size": 640})
    if final_metrics["components"] > 1:
        warnings.append("当前仍有 %d 片纸面未连通（未启用强制连通），可在画布中用「连接」笔继续修补" % final_metrics["components"])
    if final_metrics["thin_ratio"] > 0.001:
        warnings.append("仍有 %.2f%% 的纸面低于最小线宽，可增大最小线宽或使用画布加固" % (final_metrics["thin_ratio"] * 100))
    if final_metrics["small_holes"] > 0:
        warnings.append("仍有 %d 个镂空小于目标最小镂空尺寸" % final_metrics["small_holes"])

    # ---- 7. smooth vector SVG
    t0 = time.time()
    vec = vectorize.vectorize(mask_final, paper_hex, bg_hex if bg_hex else None, transparent=(bg_hex is None),
                              tmp_dir=str(out_dir), opts={"filter_speckle": 2, "corner_threshold": 62, "length_threshold": 3.5})
    warnings.extend(vec.get("warnings", []))
    timings["vector_ms"] = round((time.time() - t0) * 1000, 1)
    (out_dir / "final.svg").write_text(vec["svg"], encoding="utf-8")

    # ---- 8. final renders
    final_rgba = imaging.render_final_aa(mask_final, paper_hex, bg_hex)
    final_img = final_rgba.convert("RGB") if bg_hex is not None else final_rgba
    final_img.save(out_dir / "06_final.png", optimize=True)
    imaging.render_bw(mask_final, True).save(out_dir / "final_mask.png", optimize=True)
    stages.append({"key": "final", "label": "最终成品", "path": "06_final.png", "mime": "image/png", "size": 0})

    # legacy comparison (old grayscale-threshold import) for UI "对比传统模式"
    legacy = imaging.legacy_mask(rgb, WORK_SIZE)
    legacy_img = imaging.render_rgb_on_white(legacy, paper_hex)
    legacy_img.save(out_dir / "compare_traditional.png", optimize=True)

    timings["total_ms"] = round((time.time() - t_start) * 1000, 1)
    timings["total_sec"] = round(time.time() - t_start, 2)

    bridge_meta = {k: v for k, v in bridge_info.items() if k not in ("bridge_list",)}
    bridge_meta["bridges_detail"] = bridge_info.get("bridge_list", [])[:40]
    summary = {
        "components_before": raw_metrics["components"],
        "components_after": final_metrics["components"],
        "paper_ratio": final_metrics["paper_ratio"],
        "paper_ratio_raw": raw_metrics["paper_ratio"],
        "thin_ratio_before": raw_metrics["thin_ratio"],
        "thin_ratio_after": final_metrics["thin_ratio"],
        "holes_before": raw_metrics["holes"],
        "holes_after": final_metrics["holes"],
        "small_holes_before": raw_metrics["small_holes"],
        "small_holes_after": final_metrics["small_holes"],
        "bridges": bridge_info.get("bridges", 0),
        "bridge_length_px": bridge_info.get("bridge_length_px", 0.0),
        "removed_islands": bridge_info.get("removed_count", 0),
        "thickened_px": thin_info.get("thickened_px", 0),
        "filled_holes": hole_info.get("filled", 0),
        "min_width_mm": round(float(min_width_mm), 2),
        "min_hole_mm": round(float(min_hole_mm), 2),
        "size_cm": round(size_cm, 1),
        "px_per_mm": round(px_per_mm, 3),
        "min_width_px": round(min_width_px, 2),
        "min_hole_px": round(min_hole_px, 2),
        "ridge_p5_mm": final_metrics.get("ridge_width", {}).get("p5_mm"),
        "ridge_median_mm": final_metrics.get("ridge_width", {}).get("median_mm"),
        "gen_seconds": round(timings["gen_ms"] / 1000.0, 2),
        "total_seconds": timings["total_sec"],
        "svg_paths": vec["path_count"],
        "svg_bytes": vec["bytes"],
        "vector_backend": vec["backend"],
    }
    result: dict[str, Any] = {
        "ok": True,
        "version": __version__,
        "warnings": warnings,
        "prompt": prompt_info,
        "params": {
            "mode": args.mode, "strength": round(strength, 3), "steps": steps, "size": size, "seed": seed,
            "decoration": round(decoration, 3), "remove_bg": bool(args.remove_bg and not args.art),
            "force_connected": force, "bridge_strength": round(bridge_strength, 3),
            "min_width_mm": round(min_width_mm, 2), "min_hole_mm": round(min_hole_mm, 2), "size_cm": round(size_cm, 1),
            "paper_color": paper_hex, "bg_color": bg_hex if bg_hex else "transparent",
            "work_size": WORK_SIZE, "extra_prompt": prompt_extra,
        },
        "source": {"width": int(src_w), "height": int(src_h), "letterbox": lb_meta},
        "segmentation": seg_meta,
        "init": init_meta,
        "model": {
            "generator": "Z-Image-Turbo (Q4_0 GGUF, img2img via stable-diffusion.cpp)",
            "text_encoder": "Qwen3-4B-Instruct-2507 (Q4_K_S GGUF)",
            "vae": "ae.safetensors",
            "segmentation": "torchvision DeepLabV3-MobileNetV3 (COCO/VOC, optional)",
            "vectorizer": "VTracer 1.0.0 (spline, bw preset)" if vec["backend"] == "vtracer" else "OpenCV/Chaikin fallback",
        },
        "summary": summary,
        "metrics": {
            "raw": raw_metrics,
            "bridged": bridged_metrics,
            "final": final_metrics,
            "binarization": bin_info,
            "bridges": bridge_meta,
            "thin_repair": thin_info,
            "hole_fill": hole_info,
            "vector": {k: v for k, v in vec.items() if k != "svg"},
        },
        "timings": timings,
        "stages": stages,
        "files": {
            "final_png": "06_final.png", "final_svg": "final.svg", "mask_png": "final_mask.png",
            "traditional_png": "compare_traditional.png", "original": "01_original.png", "art": "03_ai_art.png",
            "binary": "04_binary.png", "topology": "05_topology.png",
        },
    }
    if args.data_urls:
        stage_out = []
        for st in stages:
            path = out_dir / st["path"]
            with Image.open(path) as im:
                if st["key"] == "final":
                    im = im.convert("RGB") if bg_hex is not None else im.convert("RGBA")
                    url = imaging.data_url_bytes(imaging.to_png_bytes(im, optimize=True), "image/png")
                else:
                    size_thumb = st.get("size", 640)
                    im2 = imaging.thumb(im.convert("RGB"), size_thumb) if size_thumb else im
                    if st.get("mime") == "image/jpeg":
                        url = imaging.data_url_image(im2, "image/jpeg", 90)
                    else:
                        url = imaging.data_url_image(im2, "image/png")
            stage_out.append({"key": st["key"], "label": st["label"], "dataUrl": url})
        result["stageImages"] = stage_out
        result["finalPng"] = imaging.data_url_bytes(imaging.to_png_bytes(final_img, optimize=True), "image/png")
        result["maskPng"] = imaging.data_url_bytes(imaging.to_png_bytes(imaging.render_bw(mask_final, True), optimize=True), "image/png")
        result["svg"] = vec["svg"]
        legacy_thumb = imaging.thumb(legacy_img, 640)
        result["traditionalPng"] = imaging.data_url_bytes(imaging.to_png_bytes(legacy_thumb, optimize=True), "image/png")
        result["paperColor"] = paper_hex
        result["bgColor"] = bg_hex if bg_hex else "transparent"
    return result


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    json_out = Path(args.json_out) if args.json_out else None
    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="papercut_ai_"))
    try:
        result = run_pipeline(args, out_dir, json_out)
    except PipelineError as exc:
        err = {"ok": False, "error": str(exc)}
        if json_out:
            try:
                json_out.parent.mkdir(parents=True, exist_ok=True)
                json_out.write_text(json.dumps(err, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        print("PAPERCUT_ERROR: " + str(exc), file=sys.stderr)
        return 1
    except Exception as exc:  # unexpected internal error: keep a short friendly message + traceback in stderr
        traceback.print_exc()
        msg = "处理失败：%s" % str(exc)[:200]
        if json_out:
            try:
                json_out.parent.mkdir(parents=True, exist_ok=True)
                json_out.write_text(json.dumps({"ok": False, "error": msg}, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        print("PAPERCUT_ERROR: " + msg, file=sys.stderr)
        return 1
    # save plain metrics (no dataURLs) for reproducibility
    plain = {k: v for k, v in result.items() if k not in ("stageImages", "finalPng", "maskPng", "svg", "traditionalPng")}
    try:
        (out_dir / "metrics.json").write_text(json.dumps(plain, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    else:
        printable = {k: v for k, v in plain.items() if k not in ("metrics",)}
        printable["summary"] = result["summary"]
        print(json.dumps(printable, ensure_ascii=False, indent=2))
    print("PAPERCUT_OK out_dir=%s total=%.2fs gen=%.2fs bridges=%d comps=%d->%d" % (
        out_dir, result["timings"]["total_sec"], result["timings"]["gen_ms"] / 1000.0,
        result["summary"]["bridges"], result["summary"]["components_before"], result["summary"]["components_after"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
