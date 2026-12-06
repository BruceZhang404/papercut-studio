"""训练显著性分割网络（DUTS-TR），并把最佳权重写到 papercut/models/weights/。

用法（在项目根目录）::

    .venv/bin/python train/train_saliency.py --epochs 12 --batch-size 24 --size 256

损失 = 边界加权 BCE + 软 Dice（深监督分支权重 0.4），优化器 AdamW + 预热余弦退火。
按验证集 MAE 选最佳 checkpoint；每轮结果写入 train/results/train_log.txt 与 metrics.json。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from eval_saliency import f_measure_max  # noqa: E402  指标函数复用评测脚本里的实现
from papercut.config import RESULTS_DIR, SALIENCY_WEIGHTS  # noqa: E402
from papercut.models.unet import build_model  # noqa: E402
from train.dataset import build_dataloaders  # noqa: E402


def set_seed(seed: int) -> None:
    """固定 random / numpy / torch 的随机种子，保证训练可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> str:
    """优先使用 Apple MPS，不可用时退回 CPU。"""
    return "mps" if torch.backends.mps.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# 损失
# --------------------------------------------------------------------------- #
def boundary_weight(target: torch.Tensor, radius: int = 4, strength: float = 3.0) -> torch.Tensor:
    """用最大池化近似形态学膨胀/腐蚀，得到"越靠近轮廓权重越大"的逐像素权重图。"""
    kernel = 2 * radius + 1
    dilated = F.max_pool2d(target, kernel, stride=1, padding=radius)
    eroded = -F.max_pool2d(-target, kernel, stride=1, padding=radius)
    return 1.0 + strength * (dilated - eroded)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """软 Dice 损失（对前景/背景面积不平衡更稳健）。"""
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def compute_loss(outputs, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """主分支 BCE(边界加权) + Dice，深监督分支按 0.4 加权；返回 (总损失, 明细)。"""
    if isinstance(outputs, tuple):
        main, aux_list = outputs
    else:
        main, aux_list = outputs, []

    weight = boundary_weight(target)
    bce = (F.binary_cross_entropy_with_logits(main, target, reduction="none") * weight).mean()
    dice = dice_loss(main, target)
    loss = bce + dice
    parts = {"bce": float(bce.detach()), "dice": float(dice.detach())}
    for aux in aux_list:
        aux_loss = F.binary_cross_entropy_with_logits(aux, target) + dice_loss(aux, target)
        loss = loss + 0.4 * aux_loss
    return loss, parts


# --------------------------------------------------------------------------- #
# 学习率
# --------------------------------------------------------------------------- #
class WarmupCosine:
    """手写的"线性预热 + 余弦退火"学习率调度，按 step 逐步设置各参数组的学习率。"""

    def __init__(self, base_lrs: list[float], total_steps: int, warmup_steps: int = 200, min_ratio: float = 0.02):
        self.base_lrs = base_lrs
        self.total_steps = max(total_steps, warmup_steps + 1)
        self.warmup_steps = warmup_steps
        self.min_ratio = min_ratio

    def factor(self, step: int) -> float:
        """返回第 step 步的学习率系数。"""
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return self.min_ratio + (1 - self.min_ratio) * 0.5 * (1 + np.cos(np.pi * progress))

    def apply(self, optimizer: torch.optim.Optimizer, step: int) -> float:
        """把当前步的学习率写进优化器，返回主参数组的学习率。"""
        factor = self.factor(step)
        for group, base_lr in zip(optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor
        return self.base_lrs[0] * factor


# --------------------------------------------------------------------------- #
# 训练 / 验证
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, optimizer, scheduler, step: int, device: str, grad_clip: float = 5.0):
    """训练一轮，返回 (平均损失, 全局步数, 跳过的 NaN 步数)。"""
    model.train()
    total, count, skipped = 0.0, 0, 0
    for images, masks, _ in loader:
        images, masks = images.to(device), masks.to(device)
        lr = scheduler.apply(optimizer, step)
        loss, _ = compute_loss(model(images), masks)
        if not torch.isfinite(loss):
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            step += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += float(loss.detach())
        count += 1
        step += 1
    return total / max(count, 1), step, skipped


@torch.no_grad()
def validate(model, loader, device: str) -> dict:
    """在验证集上算 MAE 与最大 F 值（按每张图的有效区域裁剪掉补边部分）。"""
    model.eval()
    mae_sum, f_sum, n = 0.0, 0.0, 0
    for images, masks, sizes in loader:
        logits = model(images.to(device))
        probs = torch.sigmoid(logits).float().cpu().numpy()[:, 0]
        masks_np = masks.numpy()[:, 0]
        for prob, gt, (h, w) in zip(probs, masks_np, sizes.numpy()):
            prob, gt = prob[:h, :w], gt[:h, :w]
            mae_sum += float(np.abs(prob - gt).mean())
            f_sum += f_measure_max(prob, gt)
            n += 1
    return {"mae": mae_sum / max(n, 1), "fmax": f_sum / max(n, 1)}


def plot_curve(history: list[dict], out_path: Path) -> None:
    """把训练损失、验证 MAE、验证最大 F 值画成三联图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(epochs, [h["train_loss"] for h in history], "o-", color="#c0392b")
    axes[0].set_title("train loss")
    axes[1].plot(epochs, [h["val_mae"] for h in history], "o-", color="#2980b9")
    axes[1].set_title("val MAE (lower better)")
    axes[2].plot(epochs, [h["val_fmax"] for h in history], "o-", color="#27ae60")
    axes[2].set_title("val max F-measure")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _rel(path: str) -> str:
    """把路径写成相对项目根目录的形式，避免日志里出现本机绝对路径。"""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return path


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 DUTS 显著性分割网络")
    parser.add_argument("--data-root", default=str(ROOT / "data" / "DUTS" / "DUTS-TR"))
    parser.add_argument("--epochs", type=int, default=12, help="计划训练轮数（实际受时间预算限制）")
    parser.add_argument("--time-budget-min", type=float, default=50.0, help="训练时间预算（分钟）")
    parser.add_argument("--size", type=int, default=256, help="训练裁剪尺寸")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3, help="解码器学习率；编码器取其 0.3 倍")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", default="", help="从已有 checkpoint 继续训练")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SALIENCY_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "train_log.txt"
    metrics_path = RESULTS_DIR / "metrics.json"

    train_loader, val_loader, n_train, n_val = build_dataloaders(
        args.data_root,
        size=args.size,
        val_size=320,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    steps_per_epoch = len(train_loader)
    print(f"[train] device={device} 训练样本={n_train} 验证样本={n_val} 每轮步数={steps_per_epoch}")

    model = build_model(pretrained=True).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        print(f"[train] 从 {args.resume} 继续训练")
    # 预训练编码器用更小的学习率，避免一开始就破坏 ImageNet 特征
    encoder_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    decoder_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": args.lr * 0.3},
            {"params": decoder_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = WarmupCosine([args.lr * 0.3, args.lr], total_steps=args.epochs * steps_per_epoch)

    history: list[dict] = []
    best_mae = float("inf")
    log_mode = "w"
    if args.resume and metrics_path.exists():
        # 续训时沿用已有的日志与曲线，历史指标不清空、轮次接着编号
        history = json.loads(metrics_path.read_text(encoding="utf-8")).get("history", [])
        best_mae = min([h["val_mae"] for h in history], default=float("inf"))
        log_mode = "a"
    start_epoch = len(history) + 1
    start = time.time()
    budget = args.time_budget_min * 60
    step, planned_epochs = 0, args.epochs

    with open(log_path, log_mode, encoding="utf-8") as log_file:
        log_file.write(
            f"# device={device} size={args.size} batch={args.batch_size} lr={args.lr} seed={args.seed} "
            f"epochs={args.epochs} budget={args.time_budget_min}min resume={_rel(args.resume) if args.resume else '-'}\n"
        )
        for epoch in range(start_epoch, start_epoch + planned_epochs):
            t0 = time.time()
            train_loss, step, skipped = train_one_epoch(model, train_loader, optimizer, scheduler, step, device)
            if device == "mps":
                torch.mps.synchronize()
            val = validate(model, val_loader, device)
            epoch_time = time.time() - t0
            elapsed = time.time() - start

            # 首轮后按实际速度估算预算内能完成的轮数，并据此重设余弦退火总步数
            if epoch == start_epoch:
                remaining_epochs = int((budget - elapsed) // epoch_time)
                planned_epochs = max(6, min(args.epochs, remaining_epochs + 1))
                scheduler = WarmupCosine(
                    [args.lr * 0.3, args.lr], total_steps=planned_epochs * steps_per_epoch
                )
                print(f"[train] 预计可完成 {planned_epochs} 轮（每轮约 {epoch_time:.0f}s）")

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_mae": round(val["mae"], 5),
                "val_fmax": round(val["fmax"], 5),
                "lr": round(optimizer.param_groups[1]["lr"], 7),
                "epoch_time_s": round(epoch_time, 1),
                "elapsed_min": round(elapsed / 60, 2),
                "nan_steps": skipped,
            }
            history.append(record)
            best = val["mae"] < best_mae
            if best:
                best_mae = val["mae"]
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "config": {
                            "arch": "SaliencyResUNet",
                            "deep_supervision": model.deep_supervision,
                            "input_long_side": 320,
                            "imagenet_mean": [0.485, 0.456, 0.406],
                            "imagenet_std": [0.229, 0.224, 0.225],
                            "epoch": epoch,
                            "val_mae": record["val_mae"],
                            "val_fmax": record["val_fmax"],
                        },
                    },
                    SALIENCY_WEIGHTS,
                )
            line = (
                f"epoch {epoch:02d}/{start_epoch + planned_epochs - 1} loss={record['train_loss']:.4f} "
                f"val_mae={record['val_mae']:.4f} val_fmax={record['val_fmax']:.4f} "
                f"lr={record['lr']:.2e} time={record['epoch_time_s']:.0f}s "
                f"elapsed={record['elapsed_min']:.1f}min{'  *best*' if best else ''}"
            )
            print(f"[train] {line}", flush=True)
            log_file.write(line + "\n")
            log_file.flush()

            metrics_path.write_text(
                json.dumps(
                    {
                        "config": {k: _rel(v) if k in ("data_root", "resume") else v for k, v in vars(args).items()}
                        | {"device": device, "planned_epochs": planned_epochs},
                        "history": history,
                        "best_val_mae": best_mae,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            plot_curve(history, RESULTS_DIR / "train_curve.png")

            if elapsed + epoch_time > budget:
                print("[train] 接近时间预算，提前结束")
                break

    print(f"[train] 训练结束，最佳验证 MAE={best_mae:.4f}，权重已保存到 {SALIENCY_WEIGHTS}")


if __name__ == "__main__":
    main()
