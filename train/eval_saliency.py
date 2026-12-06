"""在 DUTS-TE 上评测显著性模型（走与 App 完全相同的 SaliencyModel.predict 路径）。

用法（在项目根目录）::

    .venv/bin/python train/eval_saliency.py --limit 0 --compare-refine

输出 train/results/eval_metrics.json 与 train/results/saliency_samples.png。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from papercut.config import RESULTS_DIR, SALIENCY_WEIGHTS  # noqa: E402
from papercut.models.saliency import SaliencyModel  # noqa: E402
from train.dataset import read_pair, verify_dataset  # noqa: E402


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def mae_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """平均绝对误差 MAE。"""
    return float(np.abs(pred - gt).mean())


def f_measure_max(pred: np.ndarray, gt: np.ndarray, beta2: float = 0.3) -> float:
    """最大 F 值：在 256 个阈值上扫描，取 F = (1+β²)PR/(β²P+R) 的最大值（β²=0.3）。"""
    gt_bin = (gt > 0.5).ravel()
    total_pos = float(gt_bin.sum())
    if total_pos == 0:
        return 0.0
    bins = np.minimum((np.clip(pred, 0, 1).ravel() * 255).astype(np.int32), 255)
    count = np.bincount(bins, minlength=256).astype(np.float64)          # 每个灰度级的像素数
    hit = np.bincount(bins, weights=gt_bin, minlength=256)               # 每个灰度级里的前景像素数
    # 阈值 t 表示"预测值 >= t/255 记为前景"，用后缀和一次算出所有阈值的 TP / 预测前景数
    tp = np.cumsum(hit[::-1])[::-1]
    pred_pos = np.cumsum(count[::-1])[::-1]
    precision = tp / np.maximum(pred_pos, 1e-9)
    recall = tp / total_pos
    f_score = (1 + beta2) * precision * recall / np.maximum(beta2 * precision + recall, 1e-9)
    return float(f_score.max())


def _ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    """S-measure 使用的简化 SSIM（Fan et al. 2017）。"""
    n = pred.size
    if n <= 1:
        return 1.0
    x, y = float(pred.mean()), float(gt.mean())
    sigma_x = float(((pred - x) ** 2).sum()) / (n - 1)
    sigma_y = float(((gt - y) ** 2).sum()) / (n - 1)
    sigma_xy = float(((pred - x) * (gt - y)).sum()) / (n - 1)
    alpha = 4 * x * y * sigma_xy
    beta = (x * x + y * y) * (sigma_x + sigma_y)
    if alpha != 0:
        return alpha / beta
    return 1.0 if beta == 0 else 0.0


def _object_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """S-measure 的目标级得分：按前景/背景面积加权两个 SSIM。"""
    u = float(gt.mean())
    return u * _ssim(pred * gt, gt) + (1 - u) * _ssim((1 - pred) * (1 - gt), 1 - gt)


def _region_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """S-measure 的区域级得分：以真值质心为界把图像分成四块，按面积加权 SSIM。"""
    h, w = gt.shape
    if gt.sum() == 0:
        cy, cx = h // 2, w // 2
    else:
        ys, xs = np.nonzero(gt)
        cy, cx = int(ys.mean() + 0.5), int(xs.mean() + 0.5)
    cy = min(max(cy, 1), h - 1)
    cx = min(max(cx, 1), w - 1)
    quads = [
        (slice(0, cy), slice(0, cx)),
        (slice(0, cy), slice(cx, w)),
        (slice(cy, h), slice(0, cx)),
        (slice(cy, h), slice(cx, w)),
    ]
    score = 0.0
    for rows, cols in quads:
        area = (rows.stop - rows.start) * (cols.stop - cols.start)
        score += area / (h * w) * _ssim(pred[rows, cols], gt[rows, cols])
    return score


def s_measure(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.5) -> float:
    """S-measure：目标级与区域级得分的加权和。"""
    gt_bin = (gt > 0.5).astype(np.float32)
    y = float(gt_bin.mean())
    if y == 0:
        return float(1 - pred.mean())
    if y == 1:
        return float(pred.mean())
    return alpha * _object_score(pred, gt_bin) + (1 - alpha) * _region_score(pred, gt_bin)


# --------------------------------------------------------------------------- #
# 评测主流程
# --------------------------------------------------------------------------- #
def save_samples(samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], out_path: Path) -> None:
    """把 (原图, 真值, 未精修预测, 精修预测) 拼成定性对比图。"""
    cell, pad, title_h = 220, 6, 24
    titles = ["image", "GT", "pred", "pred + guided filter"]
    cols = len(samples)
    canvas = np.full((title_h + 4 * (cell + pad), cols * (cell + pad) + pad, 3), 255, dtype=np.uint8)
    for c, (img, gt, raw, refined) in enumerate(samples):
        x0 = pad + c * (cell + pad)
        cells = [
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            cv2.cvtColor((gt * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
            cv2.cvtColor((raw * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
            cv2.cvtColor((refined * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
        ]
        for r, cell_img in enumerate(cells):
            y0 = title_h + r * (cell + pad)
            canvas[y0 : y0 + cell, x0 : x0 + cell] = cv2.resize(cell_img, (cell, cell), interpolation=cv2.INTER_AREA)
            cv2.putText(
                canvas, titles[r], (x0 + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1, cv2.LINE_AA
            )
    cv2.imwrite(str(out_path), canvas)


def _rel(path: str) -> str:
    """把路径写成相对项目根目录的形式，避免日志里出现本机绝对路径。"""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return path


def main() -> None:
    parser = argparse.ArgumentParser(description="DUTS-TE 显著性评测")
    parser.add_argument("--data-root", default=str(ROOT / "data" / "DUTS" / "DUTS-TE"))
    parser.add_argument("--weights", default=str(SALIENCY_WEIGHTS))
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 张（0 表示全部）")
    parser.add_argument("--samples", type=int, default=8, help="定性样例数量")
    parser.add_argument("--compare-refine", action="store_true", help="同时评测不做引导滤波的结果")
    args = parser.parse_args()

    model = SaliencyModel(weights_path=args.weights)
    if not model.available:
        raise SystemExit(f"权重不可用：{args.weights}")

    pairs = verify_dataset(args.data_root, expected=5019)
    if args.limit:
        pairs = pairs[: args.limit]

    metrics = {"refine": [], "raw": []}
    samples: list[tuple] = []
    sample_step = max(len(pairs) // args.samples, 1)
    elapsed = 0.0
    for i, (img_path, mask_path) in enumerate(pairs):
        img, gt = read_pair(img_path, mask_path)
        t0 = time.time()
        pred = model.predict(img, refine=True)
        elapsed += time.time() - t0
        row = [mae_score(pred, gt), f_measure_max(pred, gt), s_measure(pred, gt)]
        metrics["refine"].append(row)
        raw = model.predict(img, refine=False)
        if args.compare_refine:
            metrics["raw"].append([mae_score(raw, gt), f_measure_max(raw, gt), s_measure(raw, gt)])
        if i % sample_step == 0 and len(samples) < args.samples:
            samples.append((img, gt, raw, pred))
        if (i + 1) % 500 == 0:
            print(f"[eval] {i + 1}/{len(pairs)} 已完成", flush=True)

    def summarise(rows: list[list[float]]) -> dict:
        arr = np.array(rows)
        return {"MAE": round(float(arr[:, 0].mean()), 4), "maxF": round(float(arr[:, 1].mean()), 4),
                "Sm": round(float(arr[:, 2].mean()), 4)}

    report = {
        "dataset": "DUTS-TE",
        "num_images": len(pairs),
        "weights": _rel(args.weights),
        "device": model.device,
        "metrics": {"with_guided_filter": summarise(metrics["refine"])},
        "ms_per_image": round(1000 * elapsed / len(pairs), 2),
    }
    if args.compare_refine:
        report["metrics"]["without_guided_filter"] = summarise(metrics["raw"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "eval_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_samples(samples, RESULTS_DIR / "saliency_samples.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
