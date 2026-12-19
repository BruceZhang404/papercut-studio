"""Optional deep-learning subject segmentation (torchvision DeepLabV3, COCO/VOC).

The model weights are NOT shipped with the repository.  `download-ai-assets.py`
fetches the ~42 MB MobileNetV3 checkpoint into `run/models/torch_cache/`.
When the weights or torchvision are unavailable the caller falls back to the
original image and records a user-facing warning.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MODEL_FILENAME = "deeplabv3_mobilenet_v3_large-fc3c493d.pth"
MODEL_URL = "https://download.pytorch.org/models/deeplabv3_mobilenet_v3_large-fc3c493d.pth"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_SESSION = {}


class SegmentationUnavailable(RuntimeError):
    pass


def model_path(run_dir: str) -> str | None:
    env = os.environ.get("PAPERCUT_SEG_MODEL", "").strip()
    cands = []
    if env:
        cands.append(Path(env))
    cands.append(Path(run_dir) / "models" / "torch_cache" / MODEL_FILENAME)
    for p in cands:
        if p.is_file() and p.stat().st_size > 40_000_000:
            return str(p)
    return None


def _load_model(run_dir: str):
    path = model_path(run_dir)
    if path is None:
        raise SegmentationUnavailable(
            "未找到主体分割模型，请运行 python3 download-ai-assets.py 下载（约 42 MB）"
        )
    if path in _SESSION:
        return _SESSION[path]
    try:
        import torch
        from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
    except Exception as exc:  # pragma: no cover - environment dependent
        raise SegmentationUnavailable("torchvision 不可用: %s" % exc) from exc
    model = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=21, aux_loss=True)
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    _SESSION[path] = (torch, model)
    return _SESSION[path]


def foreground_alpha(rgb: np.ndarray, run_dir: str) -> np.ndarray:
    """Return float32 alpha (H, W) in [0, 1] for the photo's salient foreground.

    DeepLabV3 predicts 21 VOC/COCO classes; alpha = 1 - P(background), so every
    recognised class (person, dog, plant, building, ...) is foreground.
    """
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover
        raise SegmentationUnavailable(str(exc)) from exc
    torch, model = _load_model(run_dir)
    h, w = rgb.shape[:2]
    # Keep aspect ratio; long side 640 is a good accuracy/CPU trade-off.
    scale = 640.0 / max(h, w)
    nw, nh = max(64, int(round(w * scale / 32)) * 32), max(64, int(round(h * scale / 32)) * 32)
    pil = Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR)
    x = np.asarray(pil, dtype=np.float32) / 255.0
    x = (x - _MEAN) / _STD
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    with torch.no_grad():
        logits = model(torch.from_numpy(x))["out"]
        probs = torch.softmax(logits, dim=1)[0, 0].cpu().numpy()
    fg = 1.0 - probs
    alpha = np.asarray(Image.fromarray(fg.astype(np.float32), mode="F").resize((w, h), Image.BILINEAR), dtype=np.float32)
    return np.clip(alpha, 0.0, 1.0)


def clean_alpha(alpha: np.ndarray, keep_ratio: float = 0.0) -> np.ndarray:
    """Suppress weak activations; keep all but (optionally) tiny stray blobs."""
    a = alpha.astype(np.float32).copy()
    # soft threshold: remove low-confidence haze
    a = np.clip((a - 0.12) / 0.72, 0.0, 1.0)
    try:
        import cv2
        hard = (a > 0.35).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(hard, 8)
        if n > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            total = float(hard.sum())
            for i, area in enumerate(areas, start=1):
                if area < max(24, total * 0.0025):
                    a[labels == i] = 0.0
        if keep_ratio > 0:
            border = np.concatenate([hard[0], hard[-1], hard[:, 0], hard[:, -1]])
            if border.mean() > 0.45:
                # Foreground hugging most of the border usually means the model
                # treated a texture/landscape as "stuff": callers decide fallback.
                pass
    except Exception:
        pass
    return a
