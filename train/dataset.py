"""DUTS 数据集读取、校验与数据增强。"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# 与 papercut/models/unet.py 保持一致的 ImageNet 归一化常数
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    """列出 (图像路径, 掩膜路径) 对，按文件名排序。"""
    root = Path(root)
    img_dir, mask_dir = root / "Image", root / "Mask"
    pairs = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        mask_path = mask_dir / (img_path.stem + ".png")
        pairs.append((img_path, mask_path))
    return pairs


def verify_dataset(root: str | Path, expected: int | None = None) -> list[tuple[Path, Path]]:
    """校验图像/掩膜是否一一对应且尺寸一致，返回配对列表。"""
    pairs = list_pairs(root)
    missing = [str(m) for _, m in pairs if not m.exists()]
    if missing:
        raise FileNotFoundError(f"{root}: 有 {len(missing)} 张掩膜缺失，例如 {missing[:3]}")
    if expected is not None and len(pairs) != expected:
        raise RuntimeError(f"{root}: 期望 {expected} 对，实际 {len(pairs)} 对")
    # 抽查 20 对，确认图像与掩膜尺寸相同、掩膜是单通道二值图
    for img_path, mask_path in pairs[:: max(len(pairs) // 20, 1)][:20]:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise RuntimeError(f"无法读取 {img_path} 或 {mask_path}")
        if img.shape[:2] != mask.shape[:2]:
            raise RuntimeError(f"尺寸不一致：{img_path} {img.shape[:2]} vs {mask.shape[:2]}")
    print(f"[dataset] {root}: {len(pairs)} 对图像/掩膜，校验通过")
    return pairs


def read_pair(img_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取一对样本，返回 (RGB uint8 图像, float32 [0,1] 掩膜)。"""
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img, mask.astype(np.float32) / 255.0


def normalize(img_rgb: np.ndarray) -> np.ndarray:
    """把 uint8 RGB 图像转成 float32 CHW 并做 ImageNet 归一化。"""
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def color_jitter(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """随机调整亮度/对比度/饱和度/色相（手写实现，不依赖 torchvision transforms）。"""
    x = img.astype(np.float32)
    brightness = 1.0 + rng.uniform(-0.2, 0.2)
    contrast = 1.0 + rng.uniform(-0.2, 0.2)
    saturation = 1.0 + rng.uniform(-0.2, 0.2)
    hue_shift = rng.uniform(-0.03, 0.03) * 180.0  # OpenCV 的 H 取值范围是 [0,180)

    x *= brightness
    mean_gray = x.mean()
    x = (x - mean_gray) * contrast + mean_gray
    gray = x.mean(axis=2, keepdims=True)
    x = gray + (x - gray) * saturation
    x = np.clip(x, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(np.int16) + int(hue_shift)) % 180
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def random_scale_crop(
    img: np.ndarray, mask: np.ndarray, size: int, rng: random.Random
) -> tuple[np.ndarray, np.ndarray]:
    """随机缩放（短边 = size*[0.7,1.4]）后随机裁剪 size×size，不足则先补边。"""
    h, w = img.shape[:2]
    scale = size * rng.uniform(0.7, 1.4) / min(h, w)
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 短边不足 size 时用 0 补齐（掩膜补 0，即"背景"）
    pad_h, pad_w = max(0, size - new_h), max(0, size - new_w)
    if pad_h or pad_w:
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
    top = rng.randint(0, img.shape[0] - size)
    left = rng.randint(0, img.shape[1] - size)
    return img[top : top + size, left : left + size], mask[top : top + size, left : left + size]


def resize_pad(img: np.ndarray, mask: np.ndarray | None, long_side: int = 320):
    """验证/推理用的预处理：保持长宽比把长边缩到 long_side，再右侧/下侧补零到 32 的倍数。"""
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    new_h, new_w = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    img_r = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_h = (32 - new_h % 32) % 32
    pad_w = (32 - new_w % 32) % 32
    img_p = cv2.copyMakeBorder(img_r, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    if mask is None:
        return img_p, (new_h, new_w)
    mask_r = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask_p = cv2.copyMakeBorder(mask_r, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
    return img_p, (new_h, new_w), mask_p


class DUTSDataset(Dataset):
    """DUTS 数据集；train=True 时做随机缩放/裁剪/翻转/色彩抖动，否则做等比缩放补边。"""

    def __init__(self, root: str | Path, size: int = 288, train: bool = True, pairs=None) -> None:
        self.pairs = list(pairs) if pairs is not None else list_pairs(root)
        self.size = size
        self.train = train

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        img, mask = read_pair(*self.pairs[index])
        if self.train:
            # 直接用全局 random：每个 worker 在 _worker_init 里播了固定种子，
            # 序列随轮次推进而变化，既可复现又每轮增强不同
            rng = random
            img, mask = random_scale_crop(img, mask, self.size, rng)
            if rng.random() < 0.5:
                img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
            img = color_jitter(img, rng)
            valid = (self.size, self.size)
        else:
            img, valid, mask = resize_pad(img, mask, self.size)
        img_t = torch.from_numpy(normalize(np.ascontiguousarray(img)))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask))[None]
        return img_t, mask_t, torch.tensor(valid)


def pad_collate(batch):
    """把尺寸不同的样本补零到同一尺寸，返回 (图像, 掩膜, 各自的有效尺寸)。"""
    imgs, masks, sizes = zip(*batch)
    max_h = max(i.shape[1] for i in imgs)
    max_w = max(i.shape[2] for i in imgs)
    out_i, out_m = [], []
    for img, mask in zip(imgs, masks):
        pad = (0, max_w - img.shape[2], 0, max_h - img.shape[1])
        out_i.append(torch.nn.functional.pad(img, pad))
        out_m.append(torch.nn.functional.pad(mask, pad))
    return torch.stack(out_i), torch.stack(out_m), torch.stack(sizes)


def _worker_init(worker_id: int) -> None:
    """让每个 DataLoader 进程使用独立且可复现的随机种子，并关闭 OpenCV 内部多线程。"""
    seed = torch.initial_seed() % (2**31)
    random.seed(seed + worker_id)
    np.random.seed((seed + worker_id) % (2**31))
    cv2.setNumThreads(0)


def build_dataloaders(
    root: str | Path,
    size: int = 288,
    val_size: int = 320,
    batch_size: int = 24,
    val_count: int = 400,
    seed: int = 42,
    num_workers: int = 4,
):
    """从 DUTS-TR 划分训练/验证集（固定随机种子），返回 (train_loader, val_loader, 样本数)。"""
    pairs = verify_dataset(root)
    rng = random.Random(seed)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    val_pairs, train_pairs = shuffled[:val_count], shuffled[val_count:]

    train_set = DUTSDataset(root, size=size, train=True, pairs=train_pairs)
    val_set = DUTSDataset(root, size=val_size, train=False, pairs=val_pairs)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        collate_fn=pad_collate,
        worker_init_fn=_worker_init,
        generator=generator,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=8,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=pad_collate,
        worker_init_fn=_worker_init,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, len(train_pairs), len(val_pairs)
