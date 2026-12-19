#!/usr/bin/env python3
"""Idempotently embed the AI image-to-papercut UI (ai.css / ai.html / ai.js) into ../studio.html.

Usage: python3 ai-ui/apply_ui.py
The main product stays a single self-contained studio.html; this folder keeps the
new UI source readable and makes re-application safe.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parent / "studio.html"


def strip_between(s: str, start: str, end: str) -> str:
    out = s
    while True:
        i = out.find(start)
        if i < 0:
            return out
        j = out.find(end, i)
        if j < 0:
            return out
        out = out[:i] + out[j + len(end):]


def main() -> int:
    css = (HERE / "ai.css").read_text(encoding="utf-8").strip("\n")
    html = (HERE / "ai.html").read_text(encoding="utf-8").strip("\n")
    js = (HERE / "ai.js").read_text(encoding="utf-8").strip("\n")
    s = STUDIO.read_text(encoding="utf-8")
    original_len = len(s)

    # ---- strip previously embedded blocks (idempotent re-apply)
    s = strip_between(s, "/*AI-PAPERCUT-CSS-START*/", "/*AI-PAPERCUT-CSS-END*/")
    s = strip_between(s, "<!--AI-PAPERCUT-ENTRY-START-->", "<!--AI-PAPERCUT-ENTRY-END-->")
    s = strip_between(s, "<!--AI-PAPERCUT-ASIDE-START-->", "<!--AI-PAPERCUT-ASIDE-END-->")
    s = strip_between(s, "<!--AI-PAPERCUT-DIALOG-START-->", "<!--AI-PAPERCUT-DIALOG-END-->")
    s = strip_between(s, '<script id="aiPapercutScript">', "</script>") if '<script id="aiPapercutScript">' in s else s
    s = s.replace("</script>\n</html>", "</script></html>")  # normalise after stripping the injected script

    # ---- 1. CSS before </style>
    assert s.count("</style>") == 1, "expected exactly one </style>"
    s = s.replace("</style>", "\n/*AI-PAPERCUT-CSS-START*/\n" + css + "\n/*AI-PAPERCUT-CSS-END*/\n</style>", 1)

    # ---- 2. header entry button after the grow spacer
    anchor = "<span class=grow></span>"
    assert s.count(anchor) == 1, "header anchor not found"
    entry = ('<!--AI-PAPERCUT-ENTRY-START-->'
             '<button id="aiEntry" class="ai-headbtn" type="button" title="用深度学习把照片变成可剪的传统剪纸">'
             '<i>🧠</i> AI 图生剪纸 · 深度学习</button>'
             '<!--AI-PAPERCUT-ENTRY-END-->')
    s = s.replace(anchor, anchor + entry, 1)

    # ---- 3. left-aside card above "从照片制作"
    anchor = "<hr><h3>从照片制作</h3>"
    assert s.count(anchor) == 1, "aside anchor not found"
    aside = ('<!--AI-PAPERCUT-ASIDE-START--><div class="aiAsideCard">'
             '<h3>🧠 AI 图生剪纸 · 深度学习</h3>'
             '<p>上传人物 / 动物 / 花卉 / 建筑照片，由本地扩散模型重绘为传统剪纸，再自动完成连通搭桥、最小线宽与镂空修复、SVG 矢量化。</p>'
             '<button type="button" class="aiOpen">打开 AI 图生剪纸 →</button>'
             '</div><!--AI-PAPERCUT-ASIDE-END-->')
    s = s.replace(anchor, aside + anchor, 1)

    # ---- 4. dialog + lightbox before the toast
    anchor = "<div id=notice hidden></div>"
    assert s.count(anchor) == 1, "notice anchor not found"
    s = s.replace(anchor, "<!--AI-PAPERCUT-DIALOG-START-->\n" + html + "\n<!--AI-PAPERCUT-DIALOG-END-->\n" + anchor, 1)

    # ---- 5. allow loadPic(src, ..., callback) for "载入画布精修" (backwards compatible)
    # The integrated feature branch already uses the unified signature
    # loadPic(src, cfg, cb) (finishing config + completion callback), so only
    # the original single-argument baseline needs the small compatibility patch.
    if ("function loadPic(src,cfg,cb){" not in s) and ("function loadPic(src,cb){" not in s):
        old_sig = "function loadPic(src){"
        assert s.count(old_sig) == 1, "loadPic signature not found"
        s = s.replace(old_sig, "function loadPic(src,cb){", 1)
        old_tail = "buttons();if(src.startsWith('blob'))URL.revokeObjectURL(src)};pic.onerror="
        assert s.count(old_tail) == 1, "loadPic tail not found"
        s = s.replace(old_tail, "buttons();cb&&cb();if(src.startsWith('blob'))URL.revokeObjectURL(src)};pic.onerror=", 1)

    # ---- 6. new classic script appended after the existing one
    end = "</script></html>"
    assert s.count(end) == 1, "script end anchor not found"
    block = ('</script>\n<script id="aiPapercutScript">\n/*AI-PAPERCUT-JS-START*/\n' + js +
             '\n/*AI-PAPERCUT-JS-END*/\n</script></html>')
    s = s.replace(end, block, 1)

    STUDIO.write_text(s, encoding="utf-8")
    print("studio.html updated: %d -> %d chars (+%d)" % (original_len, len(s), len(s) - original_len))
    return 0


if __name__ == "__main__":
    sys.exit(main())
