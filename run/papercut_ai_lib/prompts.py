"""Prompt construction and small shared constants for the AI image-to-papercut pipeline."""
from __future__ import annotations

MODE_LABELS = {
    "smart": "智能选择",
    "yang": "阳刻",
    "yin": "阴刻",
    "yinyang": "阴阳结合",
}

PAPER_COLORS = {
    "china-red": ("#c9271c", "中国红"),
    "cinnabar": ("#942034", "朱砂红"),
    "ink": ("#262321", "墨黑"),
    "gold": ("#b8862b", "泥金"),
}

BG_COLORS = {
    "rice": ("#fffdf7", "米白宣纸"),
    "white": ("#ffffff", "纯白"),
    "slate": ("#20242b", "墨蓝展板"),
    "linen": ("#efe7d8", "暖麻"),
}

# Phrases are deliberately concrete about traditional motifs / carving method:
# Z-Image-Turbo (cfg=1, 8 steps) responds strongly to the visual vocabulary.
_MODE_PHRASES = {
    "yang": (
        "以阳刻为主：保留的红色纸面构成流畅相连的线条与轮廓，线条粗细均匀、彼此连接，"
        "背景大面积镂空留白，月牙纹与锯齿纹点缀轮廓边缘"
    ),
    "yin": (
        "以阴刻为主：红色纸面饱满厚重，外轮廓完整有力，主体内部以镂空刀纹刻出"
        "月牙纹、锯齿纹、水滴纹与云纹细节，块面简洁有力"
    ),
    "yinyang": (
        "阴阳刻结合：主体外轮廓与主要块面用红色纸面表现，内部以镂空月牙纹、锯齿纹、"
        "柳叶纹、云纹与水滴纹精细刻画，线条相连、块面与镂空均衡，四周留白，独立团花纹样"
    ),
}

_DECOR_PHRASES = {
    "low": "造型简洁概括，大面积留白，仅以少量月牙纹与锯齿纹点缀",
    "mid": "适度点缀月牙纹、锯齿纹、云纹与柳叶纹，细节丰富而不繁琐",
    "high": "繁复精致，密集的月牙纹、锯齿纹、鱼鳞纹、卷草纹与水滴纹，传统剪纸刀工细腻",
}

_STYLE_TAIL = (
    "平面剪影，锐利清晰，无渐变无阴影无立体感，无多余文字，"
    "红纸与背景只有纯红和纯白两种颜色"
)


def resolve_mode(mode: str, auto: str = "yinyang") -> str:
    """Return concrete carving mode. `auto` is the heuristic suggestion for smart mode."""
    mode = (mode or "smart").strip().lower()
    if mode not in MODE_LABELS:
        mode = "smart"
    if mode == "smart":
        mode = auto if auto in ("yang", "yin", "yinyang") else "yinyang"
    return mode


def decoration_bucket(level: float) -> str:
    level = float(level)
    if level < 0.34:
        return "low"
    if level > 0.72:
        return "high"
    return "mid"


def build_prompt(mode: str, decoration: float = 0.62, extra: str = "",
                 has_subject: bool = False, auto: str = "yinyang") -> dict:
    """Build the img2img prompt.

    Returns dict(prompt, mode, mode_label, decoration).
    `extra` is the optional user description inserted before generic wording.
    """
    concrete = resolve_mode(mode, auto)
    deco = decoration_bucket(decoration)
    extra = " ".join((extra or "").split())[:260]
    subject = extra if extra else "完整呈现照片中的主体与场景，忠实保留主体的姿态、轮廓与主要特征"
    subject_clause = subject + "。"
    if has_subject:
        subject_clause += "只表现照片中的主体，主体之外的背景完全留白，不添加额外场景或元素。"
    else:
        subject_clause += "忠实保留照片主体的姿态、动作、轮廓与构图，把背景概括为与主体相呼应的剪纸纹样，不改变主体数量与位置。"
    prompt = (
        "中国传统单色剪纸艺术，纯白背景，纯红色剪纸。"
        + subject_clause
        + _MODE_PHRASES[concrete] + "。"
        + _DECOR_PHRASES[deco] + "。"
        + _STYLE_TAIL + "。"
    )
    return {
        "prompt": prompt,
        "mode": concrete,
        "mode_label": MODE_LABELS[concrete],
        "decoration": deco,
    }


def normalize_hex(value: str, fallback: str) -> str:
    v = (value or "").strip()
    if len(v) == 7 and v[0] == "#":
        try:
            int(v[1:], 16)
            return v.lower()
        except ValueError:
            pass
    return fallback


def hex_to_rgb(value: str):
    v = value.lstrip("#")
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)
