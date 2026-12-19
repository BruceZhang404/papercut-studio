#!/usr/bin/env python3
"""Render the title / chapter / comparison / summary motion cards (round 2)."""
from __future__ import annotations
import asyncio, json, sys
from pathlib import Path
from playwright.async_api import async_playwright
from recorder import Recorder
from showcase_plan import CLIPS, CARD_KIND

VIDEO = Path(__file__).resolve().parent
WORK = VIDEO / ".work"
CAP = WORK / "capture"
CARDS = VIDEO / "cards_showcase.html"
COMPARE = VIDEO / "compare_card.html"
EXTRA = 0.65

async def main():
    only = set(sys.argv[1:])
    CAP.mkdir(parents=True, exist_ok=True)
    mpath = CAP / "card_manifest.json"
    metas = json.loads(mpath.read_text(encoding="utf-8")) if (only and mpath.exists()) else {}
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=["--no-sandbox", "--font-render-hinting=none", "--force-color-profile=srgb", "--disable-dev-shm-usage"])
        ctx = await browser.new_context(viewport={"width": 1920, "height": 1080}, locale="zh-CN", device_scale_factor=1)
        page = await ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        rec = Recorder(ctx, page, CAP)
        for name, dur, _fade in CLIPS:
            kind = CARD_KIND.get(name)
            if not kind:
                continue
            if only and kind not in only:
                continue
            target = dur + EXTRA
            if kind == "compare":
                url = COMPARE.as_uri()
            else:
                url = CARDS.as_uri() + "?card=" + kind
            await page.goto(url, wait_until="load")
            try:
                await page.evaluate("""async () => {
                  const fams = ['400 100px "Ma Shan Zheng"','600 40px "Noto Serif SC"','700 40px "Noto Serif SC"','900 40px "Noto Serif SC"','400 24px "Noto Sans SC"','500 24px "Noto Sans SC"','700 24px "Noto Sans SC"'];
                  for (const f of fams) { try { await document.fonts.load(f, '纸上生花图像处理大作业展示主题交互式剪纸设计成员张嘉诚郝大超胡吉祥孙泽华成形效果对比') } catch(e){} }
                  await document.fonts.ready;
                  await Promise.all([...document.querySelectorAll('img')].map(img => img.complete ? Promise.resolve() : new Promise(r => { img.onload = r; img.onerror = r; })));
                }""")
            except Exception as e:
                print("font wait warning:", e, flush=True)
            await asyncio.sleep(0.3)
            await rec.start(name)
            await asyncio.sleep(0.12)
            await page.evaluate("startCard()")
            await asyncio.sleep(target)
            meta = await rec.stop()
            meta["name"] = name
            slim = {k: v for k, v in meta.items() if k != "frames"}
            metas[kind] = slim
            mpath.write_text(json.dumps(metas, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"card {kind}: {len(meta['frames'])} frames, {meta['duration']:.2f}s raw (target {dur:.2f}s)", flush=True)
        if errors:
            print("CARD ERRORS:", errors)
        await browser.close()

if __name__ == "__main__":
    asyncio.run(main())
