"""全局路径与常量。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WEIGHTS_DIR = ROOT / "papercut" / "models" / "weights"
SALIENCY_WEIGHTS = WEIGHTS_DIR / "saliency_resunet.pt"
SD_TURBO_DIR = DATA_DIR / "models" / "sd-turbo"
FONT_DIR = ROOT / "assets" / "fonts"
RESULTS_DIR = ROOT / "train" / "results"
WEB_DIR = ROOT / "web"
