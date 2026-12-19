#!/usr/bin/env python3
"""Record the real integrated app for the revised 4-minute 纸上生花 showcase.

Round-2 flow:
  * blank initial canvas, no built-in demo; all edits are on real generations
  * text-to-papercut first: rich complex prompt with all finishing OFF + four
    seeds -> jump-cut to results; seed pick; style switch; then step-by-step
    composition / border / symmetry / fold controls on the same artwork, with
    zoom-ins and saved snapshots for an animated comparison page
  * image-to-papercut: black dog + canal with the exact board_before_after
    configurations; real upload / description / seed input; jump-cut to final
  * one real, simple generated papercut for all editing demos: magic wand,
    pattern replace, undo/redo, pull, local transform, paper colour, layers,
    auto-bridging, yin-yang conversion, backdrop preview, PNG/SVG/JC export
"""
from __future__ import annotations
import argparse, asyncio, base64, json, os, re, sys, time
from pathlib import Path
from playwright.async_api import async_playwright
from recorder import Recorder
from showcase_plan import CLIP_DURATION, CLIPS, TITLES

VIDEO = Path(__file__).resolve().parent
WORK = VIDEO / ".work"
CAP = WORK / "capture"
SHOTS = WORK / "shots_round3"
EXPORTS = WORK / "exports_showcase"
SNAPS = WORK / "snapshots"
IMGS = Path("/root/shared-nvme/PaperCutStudio/.agents/review/ai-img2papercut/sources")
ASSETS = VIDEO / "assets"

PROMPT_PEACOCK = "一只拖着华丽长尾的孔雀站在假山上，周围绕着盛开的牡丹花枝，远处一座飞檐亭子掩映在祥云之间"
PROMPT_CAT = "一只圆胖的大花猫侧身端坐，翘起的尾巴卷成一朵云，头顶飞着一只大蝴蝶，脚边开着一朵大菊花"
DOG_DESC = "一只黑色小狗，双耳下垂，眼睛明亮，神情憨厚可爱，趴在干净的地面上，身体、四肢和爪子完整清晰，背景完全留白，不要木地板纹理、围栏或其它杂物"
DOG_SEED = 878699554
CANAL_DESC = "水城运河边一排彩色尖顶老建筑，河面上停泊着几艘轮廓清晰完整的小船，白色船身与船舱清楚可见，倒影简洁成组，水面只有少量简洁波纹，减少密集水纹与垂叶装饰"
CANAL_SEED = 2017210064

class Showcase:
    def __init__(self, url, dry=False, only=None):
        self.url = url; self.dry = dry; self.only = only
        self.logs = []; self.downloads = []; self.clips = []; self.errors = []
        self.pos = (960.0, 560.0); self.rec = None; self.clip_start = 0.0
        self.rates = []; self.fast = None; self.pw = self.browser = self.ctx = self.page = None

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); self.logs.append(line)
        (WORK / "record_showcase.log").write_text("\n".join(self.logs) + "\n", encoding="utf-8")

    async def sleep(self, s): await asyncio.sleep(max(0.16, float(s) * 0.80))
    async def ev(self, js, arg=None): return await self.page.evaluate(js, arg)

    async def caption(self, text):
        await self.ev("(t)=>window.__demo&&window.__demo.caption(t)", text)

    async def toast(self, text, ms=1700):
        await self.ev("([t,m])=>window.__demo&&window.__demo.toast(t,m)", [text, ms])

    async def lift(self, sel):
        await self.ev("(s)=>window.__demo&&window.__demo.lift(s||null)", sel or "")

    async def zoom(self, scale=1, ox="50%", oy="50%"):
        await self.ev("([s,x,y])=>window.__demo&&window.__demo.zoom(s,x,y)", [scale, ox, oy])

    async def shot(self, name):
        if self.dry:
            SHOTS.mkdir(parents=True, exist_ok=True)
            await self.page.screenshot(path=str(SHOTS / f"{name}.png"))

    async def box(self, sel):
        bb = await self.page.locator(sel).first.bounding_box()
        if not bb: raise RuntimeError(f"No bounding box for {sel}")
        return bb

    async def loc_box(self, loc):
        bb = await loc.bounding_box()
        if not bb: raise RuntimeError("No bounding box for locator")
        return bb

    @staticmethod
    def center(bb): return (bb["x"] + bb["width"] / 2.0, bb["y"] + bb["height"] / 2.0)

    async def canvas_box(self): return await self.box("#paper")

    @staticmethod
    def cv(cx, cy, bb): return (bb["x"] + cx * bb["width"] / 1024.0, bb["y"] + cy * bb["height"] / 1024.0)

    async def glide(self, x, y, duration=0.55):
        duration = max(0.22, float(duration) * 0.78)
        sx, sy = self.pos; steps = max(5, int(duration * 60))
        for i in range(1, steps + 1):
            t = i / steps; e = t * t * (3 - 2 * t)
            await self.page.mouse.move(sx + (x - sx) * e, sy + (y - sy) * e)
            await asyncio.sleep(duration / steps)
        self.pos = (float(x), float(y))

    async def click_at(self, x, y, hold=0.07, after=0.22):
        await self.page.mouse.move(x, y); self.pos = (float(x), float(y)); await asyncio.sleep(0.05)
        await self.page.mouse.down(); await asyncio.sleep(hold); await self.page.mouse.up(); await asyncio.sleep(after)

    async def glide_click(self, sel, duration=0.55, after=0.25, nth=0):
        loc = self.page.locator(sel).nth(nth)
        try: await loc.scroll_into_view_if_needed(timeout=2500)
        except Exception: pass
        bb = await self.loc_box(loc); x, y = self.center(bb)
        await self.glide(x, y, duration); await self.click_at(x, y, after=after)

    async def click_loc(self, loc, duration=0.55, after=0.25):
        try: await loc.scroll_into_view_if_needed(timeout=2500)
        except Exception: pass
        bb = await self.loc_box(loc); x, y = self.center(bb)
        await self.glide(x, y, duration); await self.click_at(x, y, after=after)

    async def glide_loc(self, loc, duration=0.55, after=0.25):
        try: await loc.scroll_into_view_if_needed(timeout=2500)
        except Exception: pass
        bb = await self.loc_box(loc); x, y = self.center(bb)
        await self.glide(x, y, duration); await self.sleep(after)

    async def select_opt(self, sel, label=None, value=None, click=True, after=0.3):
        if click: await self.glide_click(sel, duration=0.45, after=0.06)
        if label is not None: await self.page.select_option(sel, label=label)
        else: await self.page.select_option(sel, value=value)
        await asyncio.sleep(after)

    async def type_into(self, sel, text, delay=20):
        await self.glide_click(sel, duration=0.45, after=0.08)
        await self.page.keyboard.press("Control+A"); await asyncio.sleep(0.08)
        await self.page.keyboard.type(text, delay=delay); await asyncio.sleep(0.2)

    async def drag(self, points, duration=0.65, hold=0.09, after=0.25, end_dwell=0.05):
        p0 = points[0]; await self.page.mouse.move(*p0); self.pos = (float(p0[0]), float(p0[1])); await asyncio.sleep(0.08)
        await self.page.mouse.down(); await asyncio.sleep(hold)
        total = max(4, int(duration * 60))
        if len(points) == 2:
            a, b = points
            for i in range(1, total + 1):
                t = i / total; await self.page.mouse.move(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                await asyncio.sleep(duration / total)
        else:
            nseg = len(points) - 1; steps_each = max(2, total // nseg)
            for j in range(nseg):
                a, b = points[j], points[j + 1]
                for i in range(1, steps_each + 1):
                    t = i / steps_each; await self.page.mouse.move(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                    await asyncio.sleep(duration / max(1, steps_each * nseg))
        self.pos = (float(points[-1][0]), float(points[-1][1])); await asyncio.sleep(end_dwell)
        await self.page.mouse.up(); await asyncio.sleep(after)

    async def wheel_at(self, x, y, dy, duration=0.4, glide_first=True):
        if glide_first: await self.glide(x, y, duration=0.4)
        steps = max(4, int(duration * 60))
        for _ in range(steps): await self.page.mouse.wheel(0, dy / steps); await asyncio.sleep(duration / steps)
        await asyncio.sleep(0.25)

    async def download_via_click(self, sel, filename, after=0.1):
        dest = EXPORTS / filename; dest.parent.mkdir(parents=True, exist_ok=True)
        async with self.page.expect_download(timeout=30000) as info:
            await self.glide_click(sel, duration=0.5, after=after)
        dl = await info.value; await dl.save_as(str(dest))
        rec = {"selector": sel, "saved_as": filename, "suggested": dl.suggested_filename, "bytes": dest.stat().st_size}
        self.downloads.append(rec); self.log(f"download: {rec}")

    async def save_snapshot(self, name):
        data = await self.ev("renderArt().toDataURL('image/png')")
        SNAPS.mkdir(parents=True, exist_ok=True)
        (SNAPS / name).write_bytes(base64.b64decode(data.split(",", 1)[1]))
        self.log(f"snapshot {name}")

    def _on_console(self, msg):
        if msg.type == "error": self.errors.append(f"console: {msg.text[:300]}")
    def _on_pageerror(self, exc): self.errors.append(f"pageerror: {exc}")

    async def prepare(self):
        for d in (WORK, CAP, SHOTS, EXPORTS, SNAPS): d.mkdir(parents=True, exist_ok=True)
        (WORK / "record_showcase.log").write_text("", encoding="utf-8")
        self.pw = await async_playwright().start()
        self.browser = await self.pw.chromium.launch(headless=True, args=["--no-sandbox", "--font-render-hinting=none", "--force-color-profile=srgb", "--disable-dev-shm-usage"])
        self.ctx = await self.browser.new_context(viewport={"width": 1920, "height": 1080}, locale="zh-CN", device_scale_factor=1, accept_downloads=True)
        await self.ctx.add_init_script(path=str(VIDEO / "presentation_showcase.js"))
        self.page = await self.ctx.new_page()
        self.page.on("console", self._on_console); self.page.on("pageerror", self._on_pageerror)
        await self.page.goto(self.url, wait_until="load"); await asyncio.sleep(1.2)
        self.rec = Recorder(self.ctx, self.page, CAP)

    async def reset_blank_page(self):
        await self.page.goto(self.url, wait_until="load"); await asyncio.sleep(1.25)
        await self.page.mouse.move(960, 560); self.pos = (960.0, 560.0); await self.sleep(0.2)
        ink = await self.ev("mask.reduce((a,b)=>a+b,0)")
        self.log(f"page ready (blank ink={ink}): {await self.page.title()}")
        if ink != 0: raise RuntimeError(f"Initial canvas is not blank (ink={ink})")

    def out_elapsed(self):
        now = time.monotonic(); saved = 0.0
        for a, b, speed in self.rates: saved += (b - a) * (1.0 - 1.0 / speed)
        if self.fast:
            a, speed = self.fast; saved += (now - a) * (1.0 - 1.0 / speed)
        return (now - self.clip_start) - saved

    async def start_clip(self, name):
        self.rates = []; self.fast = None; self.clip_start = time.monotonic()
        if not self.dry:
            await self.rec.start(name); await self.sleep(0.25)

    async def end_clip(self, name, pad=True):
        target = CLIP_DURATION[name]; elapsed = self.out_elapsed()
        if self.dry:
            self.log(f"[dry] {name}: predicted output {elapsed:.2f}s (plan {target:.2f}s)")
            return
        if pad:
            remain = target - elapsed - 0.08
            if remain > 0: await asyncio.sleep(remain)
            elif remain < -0.8: self.log(f"WARNING: {name} actions exceeded plan by {-remain:.2f}s")
        meta = await self.rec.stop(); actual = float(meta["duration"])
        # compute output duration honouring fast segments
        dur = float(actual); pts = sorted({0.0, dur} | {max(0.0, min(dur, r["start"])) for r in meta.get("rates", [])} | {max(0.0, min(dur, r["end"])) for r in meta.get("rates", [])})
        out_dur = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            if b - a <= 1e-9: continue
            mid = (a + b) / 2; sp = 1.0
            for r in meta.get("rates", []):
                if r["start"] <= mid < r["end"]: sp = float(r["speed"]); break
            out_dur += (b - a) / sp
        meta["name"] = name; self.clips.append({k: v for k, v in meta.items() if k != "frames"})
        self.log(f"{name}: NO-PAD recorded raw {actual:.2f}s -> output {out_dur:.2f}s" if not pad else f"{name}: recorded raw {actual:.2f}s -> output {out_dur:.2f}s (plan {target:.2f}s)")
        manifest = {"clips": self.clips, "downloads": self.downloads, "errors": self.errors, "url": self.url}
        (CAP / "app_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def enabled(self, key): return (not self.only) or (key in self.only)

    async def nearest_paper(self, cx, cy, rad=160):
        pt = await self.ev("""([cx,cy,rad])=>{let best=null,bd=1e18;for(let y=Math.max(0,cy-rad);y<=Math.min(N-1,cy+rad);y++)for(let x=Math.max(0,cx-rad);x<=Math.min(N-1,cx+rad);x++)if(mask[y*N+x]){let d=(x-cx)**2+(y-cy)**2;if(d<bd){bd=d;best=[x,y];}}return best||[536,783];}""", [cx, cy, rad])
        return pt

    async def pick_component(self, min_size=3000, max_size=400000):
        return await self.ev("""([mn,mx])=>{let [a,list]=components(mask),best=null;for(let [id,sz] of list){if(sz<mn||sz>mx)continue;let sx=0,sy=0,n=0;for(let i=0;i<L;i++)if(a[i]===id){sx+=i%N;sy+=i>>10;n++;}let cx=sx/n,cy=sy/n,pt=[Math.round(cx),Math.round(cy)],bd=1e18;for(let j=Math.max(0,(cy|0)-120);j<Math.min(N,(cy|0)+120);j+=2)for(let i=Math.max(0,(cx|0)-120);i<Math.min(N,(cx|0)+120);i+=2)if(a[j*N+i]===id){let d=(i-cx)**2+(j-cy)**2;if(d<bd){bd=d;pt=[i,j];}}if(!best||sz>best.size)best={pt,size:sz};}return best||{pt:[512,512],size:0};}""", [min_size, max_size])

    async def wait_generation(self, kind="text", src0=None):
        p = self.page
        t0 = time.monotonic()
        if kind == "text4":
            await p.wait_for_function("() => document.querySelectorAll('#variants button').length>=4 && !/停止|正在生成/.test(document.getElementById('create').textContent)", timeout=180000)
        elif kind == "text1":
            await p.wait_for_function("() => document.querySelectorAll('#variants button').length>=1 && !/停止|正在生成/.test(document.getElementById('create').textContent)", timeout=180000)
            await asyncio.sleep(1.6)  # allow auto pick -> loadPic -> finish
        elif kind == "native2":
            await p.wait_for_function("()=>{let bs=document.querySelectorAll('#variants button');return bs.length>=2 && [...bs].every(b=>b.querySelector('small')&&!/分析中/.test(b.querySelector('small').textContent)) && !/停止|正在生成/.test(document.getElementById('create').textContent) && /★|估算推荐/.test(document.getElementById('msg').textContent)}", timeout=180000)
            await asyncio.sleep(0.4)
        elif kind == "real":
            await p.wait_for_function("()=>{let b=document.getElementById('realGenerate');let rr=document.getElementById('realResult');return b&&!b.disabled&&rr&&!rr.hidden}", timeout=180000)
            if src0:
                await p.wait_for_function("(s)=>{let i=document.getElementById('realImg');return i&&i.src&&i.src!==s}", arg=src0, timeout=180000)
            await asyncio.sleep(0.7)
        elif kind == "ai":
            await p.wait_for_selector("#aiResult:not([hidden])", timeout=180000)
            await asyncio.sleep(0.8)
        self.log(f"{kind} generation wall time {time.monotonic()-t0:.1f}s")

    # ============================================================ CH1-A prompt
    async def shot1_prompt(self):
        await self.reset_blank_page()
        await self.start_clip("app1_prompt")
        await self.caption("先写下想剪的画面：一只长尾孔雀站在假山上，身边开着牡丹，远处还有座小亭子。")
        await self.sleep(0.55)
        await self.type_into("#idea", PROMPT_PEACOCK, delay=12)
        await self.select_opt("#resolution", label="512", click=True, after=0.18)
        await self.select_opt("#steps", value="8", click=True, after=0.18)
        await self.type_into("#seed", "1101", delay=26)
        await self.caption("先不勾外轮廓和对称，让它自由发挥；一次生成四张，等会儿挑一张顺眼的。")
        await self.select_opt("#batch", value="4", click=True, after=0.22)
        await self.sleep(0.48)
        await self.shot("r4_prompt_ready")
        await self.glide_click("#create", duration=0.45, after=0.12)
        await self.end_clip("app1_prompt", pad=False)
        await self.wait_generation("text4")

    # ============================================================ CH1-B variants
    async def shot1_variants(self):
        p = self.page
        await self.start_clip("app1_variants")
        await self.ev("()=>{let a=document.querySelector('main aside');let v=document.getElementById('variants');a.scrollTop=Math.max(0,v.offsetTop-250);}")
        await self.sleep(0.25)
        await self.caption("四张都出来了。同一个描述，每张的构图和细节都不太一样。")
        await self.sleep(0.40)
        await self.shot("r4_four_variants")
        vs = p.locator("#variants button")
        await self.glide_loc(vs.nth(0), duration=0.42, after=0.15)
        await self.click_loc(vs.nth(0), duration=0.12, after=0.18)
        await self.sleep(0.86)
        await self.caption("先看种子 1101：孔雀、牡丹、飞檐亭子、祥云和假山都在，长尾上的眼斑也很清楚。")
        await self.sleep(0.48)
        await self.shot("r4_picked")
        await self.zoom(1.20, "50%", "48%")
        await self.sleep(1.7)
        await self.caption("凑近看，羽毛、花瓣和亭檐的线条，已经很有传统剪纸的味道。")
        await self.sleep(1.3)
        await self.zoom(1)
        await self.sleep(0.55)
        await self.end_clip("app1_variants", pad=True)

    # ============================================================ CH1-C controls (peacock)
    async def shot1_controls(self):
        await self.start_clip("app1_controls")
        await self.caption("这张还没加外轮廓和对称。接下来的变化，都从它开始。")
        await self.sleep(0.95)
        await self.shot("r4_controls_start")
        await self.save_snapshot("compare_0_raw.png")
        # A: circle + outer border only
        await self.caption("先把构图换成圆形团花，只勾上外轮廓。")
        await self.sleep(0.42)
        await self.select_opt("#shape", label="圆形团花", click=True, after=0.25)
        await self.glide_click("#finishBorder", duration=0.36, after=0.2)
        await self.glide_click("#finishApply", duration=0.4, after=0.2)
        await self.sleep(0.92)
        await self.save_snapshot("compare_1_border.png")
        await self.shot("r4_step_border")
        await self.caption("圆框套好了，孔雀和亭台没动，外圈多了莲瓣和连珠。")
        await self.zoom(1.14, "50%", "50%")
        await self.sleep(1.35)
        await self.zoom(1); await self.sleep(0.25)
        # B: sym + 6
        await self.caption("再打开对称折叠，折数选六折。")
        await self.sleep(0.4)
        await self.glide_click("#finishSym", duration=0.34, after=0.18)
        await self.select_opt("#finishFold", value="6", click=True, after=0.22)
        await self.glide_click("#finishApply", duration=0.4, after=0.2)
        await self.sleep(0.92)
        await self.save_snapshot("compare_2_fold6.png")
        await self.shot("r4_step_fold6")
        await self.caption("六折之后，外圈成了六角星，辐条和莲瓣也排成六组。")
        await self.zoom(1.15, "50%", "50%")
        await self.sleep(1.3)
        await self.zoom(1); await self.sleep(0.25)
        # C: 8 fold
        await self.caption("改八折，边饰跟着变密一点。")
        await self.sleep(0.38)
        await self.select_opt("#finishFold", value="8", click=True, after=0.22)
        await self.glide_click("#finishApply", duration=0.4, after=0.2)
        await self.sleep(0.9)
        await self.save_snapshot("compare_3_fold8.png")
        await self.shot("r4_step_fold8")
        await self.caption("八折的星角和莲瓣都是八组，中央还是那只孔雀。")
        await self.zoom(1.14, "50%", "50%")
        await self.sleep(1.15)
        await self.zoom(1); await self.sleep(0.24)
        # D: 12 fold
        await self.caption("再试试十二折。")
        await self.sleep(0.36)
        await self.select_opt("#finishFold", value="12", click=True, after=0.22)
        await self.glide_click("#finishApply", duration=0.4, after=0.2)
        await self.sleep(0.9)
        await self.save_snapshot("compare_4_fold12.png")
        await self.shot("r4_step_fold12")
        await self.caption("十二折的边饰最密，外环有二十四枚莲瓣，主景依然清楚。")
        await self.sleep(1.25)
        # E: square window
        await self.caption("换成方形窗花，看看方形的效果。")
        await self.sleep(0.38)
        await self.select_opt("#shape", label="方形窗花", click=True, after=0.22)
        await self.glide_click("#finishApply", duration=0.4, after=0.2)
        await self.sleep(0.92)
        await self.save_snapshot("compare_5_square.png")
        await self.shot("r4_step_square")
        await self.caption("方形窗花留下主景，外圈折成四角星，四周换成回纹和角花。")
        await self.zoom(1.14, "50%", "50%")
        await self.sleep(1.3)
        await self.zoom(1); await self.sleep(0.25)
        # F: circle 8-fold no border
        await self.caption("回到圆形八折，把外轮廓去掉。")
        await self.sleep(0.38)
        await self.select_opt("#shape", label="圆形团花", click=True, after=0.18)
        await self.select_opt("#finishFold", value="8", click=True, after=0.18)
        await self.glide_click("#finishBorder", duration=0.36, after=0.18)
        await self.glide_click("#finishApply", duration=0.4, after=0.2)
        await self.sleep(0.92)
        await self.save_snapshot("compare_6_noborder.png")
        await self.shot("r4_step_noborder")
        await self.caption("去掉外框，只剩主景和一圈八折星形边饰，看起来更轻巧。")
        await self.zoom(1.14, "50%", "50%")
        await self.sleep(1.25)
        await self.zoom(1); await self.sleep(0.25)
        # G: mirror composition, border restored
        await self.caption("最后试一下左右对称，把外轮廓开回来。")
        await self.sleep(0.38)
        await self.select_opt("#shape", label="左右对称", click=True, after=0.18)
        await self.glide_click("#finishBorder", duration=0.36, after=0.18)
        await self.glide_click("#finishApply", duration=0.4, after=0.2)
        await self.sleep(0.92)
        await self.save_snapshot("compare_7_mirror.png")
        await self.shot("r4_step_mirror")
        await self.caption("镜像后，孔雀长尾和亭子成对出现，外圈配的是椭圆花边。")
        await self.zoom(1.12, "50%", "50%")
        await self.sleep(1.3)
        await self.zoom(1); await self.sleep(0.25)
        await self.caption("外轮廓、折数和构图可以随手换，主景一直都在。")
        await self.sleep(0.75)
        await self.end_clip("app1_controls", pad=True)

    async def shot1_style_input(self):
        await self.start_clip("app1_style_input")
        await self.caption("同一段描述、同一个种子，把风格换成“现代极简”，再生成一张看看。")
        await self.select_opt("#styleChoice", label="现代极简 · 大块留白", click=True, after=0.3)
        await self.select_opt("#batch", value="1", click=True, after=0.22)
        await self.sleep(0.44)
        await self.shot("r4_style_ready")
        await self.glide_click("#create", duration=0.45, after=0.12)
        await self.end_clip("app1_style_input", pad=False)
        await self.wait_generation("text1")

    async def shot1_style_result(self):
        await self.start_clip("app1_style_result")
        await self.caption("留白明显多了，花枝也精简下来；孔雀、牡丹、亭台和祥云还认得出来。")
        await self.sleep(1.35)
        await self.shot("r4_style_result")
        await self.zoom(1.14, "50%", "50%")
        await self.sleep(1.55)
        await self.zoom(1); await self.sleep(0.45)
        await self.end_clip("app1_style_result", pad=True)

    # ============================================================ CH2 native medallion
    async def shot2_native_input(self):
        p = self.page
        await self.reset_blank_page()
        await self.start_clip("app2_native_input")
        await self.caption("这次换到“原生团花”模式，让模型自己画出外圈的花边。")
        await self.sleep(0.4)
        await self.select_opt("#t2iMode", value="native", click=True, after=0.32)
        await self.sleep(0.20)
        await self.select_opt("#t2iTheme", label="喜鹊登梅 · 已验证", click=True, after=0.24)
        await self.sleep(0.22)
        await self.caption("选个“喜鹊登梅”，描述、对称方式和外圈纹样都会自动配好。")
        await self.sleep(0.75)
        await self.shot("r4_native_theme")
        # open prompt preview
        await self.glide_click("#t2iPromptBox summary", duration=0.3, after=0.24)
        await self.sleep(0.22)
        await self.caption("展开提示词预览，可以看看发给模型的整段要求。")
        await self.sleep(0.95)
        await self.shot("r4_native_prompt")
        await self.select_opt("#batch", value="2", click=True, after=0.15)
        await self.type_into("#seed", "2024", delay=10)
        await self.caption("生成两张对比一下，稍后还会给出每张的估算标签。")
        await self.sleep(0.48)
        await self.glide_click("#create", duration=0.45, after=0.12)
        await self.end_clip("app2_native_input", pad=False)
        await self.wait_generation("native2")

    async def shot2_native_result(self):
        p = self.page
        await self.start_clip("app2_native_result")
        await self.ev("()=>{let a=document.querySelector('main aside');let v=document.getElementById('variants');a.scrollTop=Math.max(0,v.offsetTop-330);}")
        await self.sleep(0.3)
        await self.caption("两张团花都出来了，缩略图下面有简短标签，带星号的是估算推荐。")
        await self.sleep(1.25)
        await self.shot("r4_native_results")
        rec = p.locator("#variants button.rec").first
        await self.glide_loc(rec, duration=0.45, after=0.2)
        await self.click_loc(rec, duration=0.12, after=0.25)
        await self.sleep(1.15)
        await self.caption("点开推荐方案载入画布，再看看它的检测报告。")
        await self.sleep(0.5)
        try:
            await p.locator("#t2iCheck").scroll_into_view_if_needed(timeout=2500)
        except Exception:
            pass
        await self.sleep(1.1)
        await self.shot("r4_native_report")
        await self.caption("这些数字只是估算；元素数量它看不出来，叙事画面还是用默认模式更稳。")
        await self.zoom(1.12, "50%", "50%")
        await self.sleep(1.5)
        await self.zoom(1); await self.sleep(0.45)
        await self.shot("r4_native_report_after")
        await self.end_clip("app2_native_result", pad=True)

    # ============================================================ CH3 realistic FLUX.2 klein
    async def shot3_real_input(self):
        p = self.page
        await self.reset_blank_page()
        await self.start_clip("app3_real_input")
        await self.caption("新功能是写实图生剪纸，用的是 FLUX.2 klein。它能把照片里的姿态保留下来，再画成红纸的样子。")
        await self.sleep(0.30)
        await self.glide_click("#realEntry", duration=0.45, after=0.18)
        await self.lift("realDialog")
        await self.sleep(0.15)
        await p.set_input_files("#realFile", str(ASSETS / "sample-koi.jpg"))
        await p.wait_for_selector("#realUpPrev:not([hidden])", timeout=10000)
        await self.sleep(0.28)
        await self.caption("上传一张锦鲤照片，先按默认设置：12 步，重绘强度 100%。")
        await self.sleep(0.32)
        try:
            await self.glide_click("#realDialog .ai-adv summary", duration=0.3, after=0.16)
            await self.sleep(0.12)
        except Exception as e:
            self.log("real adv summary warn: " + str(e)[:100])
        try:
            await self.type_into("#realSeed", "12345", delay=8)
        except Exception as e:
            self.log("real seed warn: " + str(e)[:100])
        await self.sleep(0.25)
        await self.shot("r4_real_ready")
        await self.caption("这个档位风格化最强，直接生成看看。")
        await self.sleep(0.42)
        src0 = await self.ev("document.getElementById('realImg').getAttribute('src') || ''")
        await self.glide_click("#realGenerate", duration=0.38, after=0.12)
        await self.end_clip("app3_real_input", pad=False)
        await self.wait_generation("real", src0)

    async def shot3_real_result1(self):
        await self.start_clip("app3_real_result1")
        await self.lift("realDialog")
        await self.caption("100% 的结果更像完整的平面剪纸，花团和石桥的层次都很足，纸色也统一成了朱红。")
        await self.sleep(1.45)
        await self.shot("r4_real_result1")
        await self.ev("window.__demo&&window.__demo.imageZoom(1.36,'50%','42%')")
        await self.sleep(1.75)
        await self.ev("window.__demo&&window.__demo.imageZoom(1)")
        await self.sleep(0.55)
        await self.caption("喜欢这种平面剪纸的感觉，可以导出 PNG，也能载入画布接着精修。")
        await self.sleep(1.75)
        await self.shot("r4_real_result1_end")
        await self.end_clip("app3_real_result1", pad=True)

    async def shot3_real_adjust(self):
        p = self.page
        await self.start_clip("app3_real_adjust")
        await self.lift("realDialog")
        await self.caption("把重绘强度往左拉到 60%，让它更贴近照片本身。")
        await self.sleep(0.40)
        loc = p.locator("#realPower")
        await loc.fill("60"); await loc.dispatch_event("input")
        await self.sleep(0.48)
        await self.caption("现在有效去噪是 8 步（总共 12 步），再生成一次，对比一下。")
        await self.sleep(1.45)
        await self.shot("r4_real_adjusted")
        src0 = await self.ev("document.getElementById('realImg').getAttribute('src') || ''")
        await self.glide_click("#realGenerate", duration=0.42, after=0.12)
        await self.end_clip("app3_real_adjust", pad=False)
        await self.wait_generation("real", src0)

    async def shot3_real_result2(self):
        await self.start_clip("app3_real_result2")
        await self.lift("realDialog")
        await self.caption("60% 的结果更接近照片：红白渐变、鳍条的透明感，还有柔和的纸纹都出来了。")
        await self.sleep(0.85)
        await self.shot("r4_real_result2")
        await self.ev("window.__demo&&window.__demo.imageZoom(1.38,'50%','42%')")
        await self.sleep(1.35)
        await self.caption("纸色会自动对齐默认的朱红。喜欢这张，可以导出 PNG，也能载入画布接着修。")
        await self.sleep(0.9)
        await self.ev("window.__demo&&window.__demo.imageZoom(1)")
        await self.sleep(0.45)
        await self.end_clip("app3_real_result2", pad=True)

    # ============================================================ CH4 traditional AI img2papercut (compressed)
    async def shot4_ai_input(self, clip_name, img_name, desc, seed, kind_label, caption, decoration=62):
        p = self.page
        await self.reset_blank_page()
        await self.start_clip(clip_name)
        await self.caption(caption)
        await self.glide_click("#aiEntry", duration=0.36, after=0.16)
        await self.lift("aiDialog")
        await self.sleep(0.10)
        await p.set_input_files("#aiFile", str(IMGS / img_name))
        await p.wait_for_selector("#aiUpPrev:not([hidden])", timeout=10000)
        await self.sleep(0.14)
        await self.type_into("#aiDesc", desc, delay=0)
        if decoration != 62:
            try:
                loc = p.locator("#aiDeco")
                await loc.fill(str(decoration)); await loc.dispatch_event("input"); await self.sleep(0.2)
            except Exception as e:
                self.log("deco fill warn: " + str(e)[:100])
        try:
            await self.glide_click(".ai-adv summary", duration=0.28, after=0.15)
            await self.sleep(0.10)
        except Exception as e:
            self.log("advanced open warn: " + str(e)[:100])
        try:
            await self.type_into("#aiSeed", str(seed), delay=1)
        except Exception as e:
            self.log("seed fill warn: " + str(e)[:100])
        await self.sleep(0.18)
        await self.shot(f"{clip_name}_ready")
        await self.caption(kind_label)
        await self.sleep(0.18)
        await self.glide_click("#aiGenerate", duration=0.34, after=0.12)
        await self.end_clip(clip_name, pad=False)
        await self.wait_generation("ai")

    async def shot4_ai_result(self, clip_name, caption, caption2):
        await self.start_clip(clip_name)
        await self.lift("aiDialog")
        await self.caption(caption)
        await self.sleep(0.64)
        await self.shot(f"{clip_name}_result")
        await self.ev("window.__demo&&window.__demo.imageZoom(1.4,'50%','42%')")
        await self.sleep(0.75)
        await self.caption(caption2)
        await self.sleep(1.0)
        await self.ev("window.__demo&&window.__demo.imageZoom(1)")
        await self.sleep(0.35)
        await self.end_clip(clip_name, pad=True)

    # ============================================================ CH5 simple cat real generation
    async def shot5_gen_input(self):
        p = self.page
        await self.reset_blank_page()
        await self.start_clip("app5_gen_input")
        await self.caption("最后来修一张简单的花猫：用现代极简风生成，先把自动连通关掉，方便后面单独处理纸片。")
        await self.sleep(0.28)
        await self.select_opt("#styleChoice", label="现代极简 · 大块留白", click=True, after=0.16)
        await self.glide_click("#tabs button:nth-child(4)", duration=0.28, after=0.14)
        await self.sleep(0.12)
        await self.glide_click("#autobridge", duration=0.28, after=0.12)
        await self.glide_click("#tabs button:nth-child(1)", duration=0.28, after=0.12)
        await self.type_into("#idea", PROMPT_CAT, delay=1)
        await self.select_opt("#resolution", label="512", click=True, after=0.12)
        await self.select_opt("#steps", value="8", click=True, after=0.12)
        await self.type_into("#seed", "1101", delay=8)
        await self.sleep(0.18)
        await self.shot("r5_ready")
        await self.glide_click("#create", duration=0.34, after=0.12)
        await self.end_clip("app5_gen_input", pad=False)
        await self.wait_generation("text1")

    # ============================================================ CH5 interactions
    async def shot5_interact(self):
        p = self.page
        await self.start_clip("app5_interact")
        comps = await self.ev("components(mask)[1].map(([id,sz])=>sz)")
        self.log("cat raw components: " + str(comps))
        await self.caption("这张花猫是刚才真实生成的。关掉自动连通后，每一片纸都可以单独处理。")
        await self.sleep(0.75)
        await self.shot("r5_cat_start")
        # 1 magic wand on cat body
        await self.caption("先用魔棒点一下猫身，整块花猫就被选中了。")
        await self.glide_click("#wand", duration=0.34, after=0.16)
        catpt = await self.nearest_paper(500, 600, 170)
        bb = await self.canvas_box(); m = self.cv(catpt[0], catpt[1], bb)
        await self.glide(*m, duration=0.40); await self.click_at(*m, after=0.18); await self.sleep(0.40)
        self.log("wand cat area=" + str(await self.ev("area?area.reduce((a,b)=>a+b,0):-1")) + " pt=" + str(catpt))
        await self.zoom(1.22, "50%", "55%")
        await self.sleep(0.90)
        await self.zoom(1); await self.sleep(0.24)
        # 2 pattern replacement: 梅花
        await self.caption("切到纹样面板，给它换一套梅花纹样，看看效果。")
        await self.sleep(0.24)
        await self.glide_click("#tabs button:nth-child(2)", duration=0.34, after=0.18)
        pat = p.locator("#patterns button").filter(has_text="梅花").first
        await self.click_loc(pat, duration=0.40, after=0.18)
        await self.sleep(0.42)
        await self.shot("r5_pattern")
        await self.zoom(1.30, "58%", "62%")
        await self.caption("梅花纹样一铺上去，纸面上就是五瓣小花。放大看，猫的轮廓还很清楚。")
        await self.sleep(1.00)
        await self.zoom(1); await self.sleep(0.24)
        # 3 undo -> redo -> undo: show the swap, then restore clean original for all later steps
        await self.caption("先撤销，把梅花纹样收回去。")
        await self.glide_click("#undo", duration=0.28, after=0.14); await self.sleep(0.34)
        await self.caption("退回原图了。重做又能把刚才的梅花找回来。")
        await self.glide_click("#redo", duration=0.28, after=0.14); await self.sleep(0.40)
        await self.caption("再撤销一次。后面的操作，就用这只干净的花猫继续。")
        await self.glide_click("#undo", duration=0.28, after=0.14); await self.sleep(0.45)
        self.log("pattern removed comps=" + str(await self.ev("components(mask)[1].map(x=>x[1]).slice(0,8)")))
        # 4 pull deform on tail (clean cat, no pattern)
        await self.caption("纸面的边缘也能随手改。按住尾巴往外拉一点，线条会顺着过去。")
        await self.glide_click("#pull", duration=0.34, after=0.20)
        tailpt = await self.nearest_paper(835, 470, 110)
        bb = await self.canvas_box(); p0 = self.cv(tailpt[0], tailpt[1], bb); p1 = (p0[0] + 42, p0[1] - 18)
        await self.glide(*p0, duration=0.40); await self.sleep(0.22)
        await self.drag([p0, p1], duration=0.68, hold=0.1, after=0.24); await self.sleep(0.32)
        self.log("pull past=" + str(await self.ev("past.length")))
        await self.shot("r5_pull")
        await self.sleep(0.45)
        # 5 local transform butterfly
        await self.caption("蝴蝶的位置和角度也能单独调。选中它，挪一挪、转一点，再点应用。")
        await self.glide_click("#tools button:nth-child(1)", duration=0.30, after=0.16)
        bpt = await self.pick_component(8000, 60000)
        bb = await self.canvas_box(); a = self.cv(bpt["pt"][0], bpt["pt"][1], bb)
        await self.glide(*a, duration=0.36); await self.click_at(*a, after=0.18); await self.sleep(0.22)
        await self.glide_click("#move", duration=0.36, after=0.22); await self.sleep(0.22)
        bb = await self.canvas_box(); a = self.cv(bpt["pt"][0], bpt["pt"][1], bb)
        await self.drag([a, (a[0] - 58, a[1] + 42)], duration=0.60, hold=0.08, after=0.24)
        bb = await self.box("#deg"); yy = bb["y"] + bb["height"] / 2; dx = bb["x"] + bb["width"] * (18 + 180) / 360.0
        await self.glide(dx, yy, duration=0.30); await self.click_at(dx, yy, after=0.24); await self.sleep(0.30)
        self.log(f"move labels {await p.inner_text('#degV')} / {await p.inner_text('#scaleV')} pt={bpt}")
        await self.shot("r5_move")
        await self.sleep(0.55)
        await self.glide_click("#accept", duration=0.30, after=0.20); await self.sleep(0.30)
        # 6 paper colours
        await self.caption("纸色也能换：靛蓝、橘橙、朱红，点一下就变。")
        await self.glide_click("#tools button:nth-child(1)", duration=0.26, after=0.16)
        tone = p.locator("#tone button")
        await self.click_loc(tone.nth(4), duration=0.30, after=0.14); await self.sleep(0.46)
        await self.shot("r5_indigo")
        await self.click_loc(tone.nth(2), duration=0.26, after=0.16); await self.sleep(0.30)
        await self.click_loc(tone.nth(0), duration=0.26, after=0.14); await self.sleep(0.32)
        # 7 multi-layer: copy butterfly to new layer, move the copy so two butterflies are visible
        await self.caption("再来试试多图层。先用魔棒点中蝴蝶，把它复制到一个新层。")
        await self.glide_click("#wand", duration=0.30, after=0.16)
        bpt = await self.pick_component(8000, 60000)
        bb = await self.canvas_box(); m = self.cv(bpt["pt"][0], bpt["pt"][1], bb)
        await self.glide(*m, duration=0.36); await self.click_at(*m, after=0.18); await self.sleep(0.26)
        await self.glide_click("#copy", duration=0.36, after=0.24); await self.sleep(0.42)
        self.log("layers after copy: " + str(await self.ev("layers.map(z=>[z.name,z.on,z.m.reduce((a,b)=>a+b,0)])")) + " pt=" + str(bpt))
        # copied butterfly is active on new layer: switch to move tool and drag it upper-left
        await self.caption("复制好了，把新的这只蝴蝶往左上方挪一点，让两只错开。")
        await self.glide_click("#tools button:nth-child(1)", duration=0.30, after=0.16)
        await self.glide_click("#move", duration=0.34, after=0.20); await self.sleep(0.22)
        bb = await self.canvas_box(); a = self.cv(bpt["pt"][0], bpt["pt"][1], bb)
        tgt = (a[0] - 430.0 * bb["width"] / 1024.0, a[1] - 95.0 * bb["height"] / 1024.0)
        await self.glide(*a, duration=0.38); await self.sleep(0.20)
        await self.drag([a, tgt], duration=0.68, hold=0.08, after=0.24); await self.sleep(0.32)
        await self.shot("r5_layers_moved")
        await self.glide_click("#accept", duration=0.32, after=0.20); await self.sleep(0.38)
        self.log("layers after move: " + str(await self.ev("layers.map(z=>[z.name,z.on,z.m.reduce((a,b)=>a+b,0)])")) + " comps=" + str(await self.ev("components(mask)[1].map(x=>x[1]).slice(0,8)")))
        await self.caption("新的蝴蝶挪到了左上方，底图上的那只还在，两只错开了。")
        await self.sleep(0.75)
        await self.shot("r5_two_butterflies")
        # show layer isolation: hide base -> only new butterfly remains
        await self.glide_click("#tabs button:nth-child(3)", duration=0.30, after=0.16)
        await self.sleep(0.20)
        await self.caption("把底图先藏起来，就只剩刚复制出来的这只蝴蝶。")
        await self.sleep(0.24)
        base_row = p.locator("#layers .row").filter(has_text="底图")
        await self.click_loc(base_row.get_by_role("button", name="隐藏", exact=True), duration=0.34, after=0.18)
        await self.sleep(0.55)
        await self.shot("r5_layers")
        await self.caption("再把底图显示回来，两只蝴蝶都在。合并图层，它们就留在同一张纸上了。")
        await self.click_loc(base_row.get_by_role("button", name="显示", exact=True), duration=0.28, after=0.16)
        await self.sleep(0.30)
        await self.glide_click("#merge", duration=0.34, after=0.20); await self.sleep(0.32)
        self.log("layers after merge: " + str(await self.ev("layers.map(z=>[z.name,z.on,z.m.reduce((a,b)=>a+b,0)])")) + " comps=" + str(await self.ev("components(mask)[1].map(x=>x[1]).slice(0,8)")))
        await self.zoom(1.14, "50%", "42%"); await self.sleep(0.95)
        await self.caption("看，合并以后两只蝴蝶都保留了，位置一左一右。")
        await self.sleep(0.75)
        await self.zoom(1); await self.sleep(0.25)
        # 8 auto bridging (clean cat: 4 pieces -> 1 piece)
        await self.caption("接下来检查一下纸片的连接情况。")
        await self.glide_click("#tabs button:nth-child(4)", duration=0.32, after=0.18)
        await self.sleep(0.18)
        await self.glide_click("#check", duration=0.32, after=0.20); await self.sleep(0.36)
        self.log("check: " + str(await p.inner_text("#result")))
        await self.shot("r5_check")
        await self.caption("看，主片之外还有几片小纸片没连上。点一下自动补桥。")
        await self.sleep(0.50)
        await self.glide_click("#bridge", duration=0.34, after=0.20); await self.sleep(0.66)
        self.log("bridge: " + str(await p.inner_text("#result")))
        await self.shot("r5_bridged")
        await self.zoom(1.22, "50%", "55%")
        await self.caption("补桥会沿着断口画出自然的小曲线，现在整张已经连成一片了。")
        await self.sleep(0.82)
        await self.zoom(1); await self.sleep(0.28)
        # 9 yin-yang: simple whole-canvas complement
        await self.glide_click("#tabs button:nth-child(1)", duration=0.32, after=0.18)
        await self.caption("最后看看阴阳刻。其实很简单，就是把整幅画面反过来。")
        await self.sleep(0.40)
        await self.glide_click("#yinyang", duration=0.40, after=0.22); await self.sleep(1.05)
        self.log("yinyang comps=" + str(await self.ev("components(mask)[1].length")) + " ink=" + str(await self.ev("mask.reduce((a,b)=>a+b,0)")))
        await self.shot("r5_yinyang")
        await self.caption("原来白色的背景变成红纸，原来有红纸的地方变成镂空，这就是阴刻。")
        await self.sleep(1.62)
        await self.glide_click("#yinyang", duration=0.32, after=0.10)
        await self.caption("再点一下，就回到阳刻。它像个开关，随时能来回切。")
        await self.sleep(0.95)
        self.log("yinyang back ink=" + str(await self.ev("mask.reduce((a,b)=>a+b,0)")))
        await self.shot("r5_yinyang_back")
        await self.sleep(0.15)
        # 10 our square outer outline (our method: 方形窗花 + 外轮廓, no symmetry folding)
        await self.caption("预览之前，再给它加上我们的方形外轮廓。")
        await self.ev("()=>{let a=document.querySelector('main aside');a.scrollTop=0}")
        await self.sleep(0.38)
        await self.select_opt("#shape", label="方形窗花", click=True, after=0.28)
        br = await self.ev("document.getElementById('finishBorder').checked")
        if not br: await self.glide_click("#finishBorder", duration=0.36, after=0.18)
        await self.sleep(0.25)
        await self.glide_click("#finishApply", duration=0.40, after=0.20); await self.sleep(0.95)
        self.log("square outline: " + str(await p.inner_text("#finishInfo")) + " comps=" + str(await self.ev("components(mask)[1].length")))
        await self.shot("r5_square")
        await self.caption("选方形窗花、勾上外轮廓，回纹角花和方框就加好了，中间的花猫还是原样。")
        await self.zoom(1.14, "50%", "50%"); await self.sleep(1.25)
        await self.caption("方框把画面收得整整齐齐，还留了回纹角花。")
        await self.sleep(0.90)
        await self.zoom(1); await self.sleep(0.28)
        # 11 backdrop preview on square-framed final artwork
        await self.caption("装进布景里看看：宣纸、木框、暖光窗格、深色展板，气质各不相同。")
        await self.glide_click("#preview", duration=0.40, after=0.26)
        await self.lift("showcase"); await self.sleep(0.24)
        bd = p.locator("#backdrop")
        for i, label in enumerate(["宣纸", "木框", "暖光窗格", "深色展板"]):
            await bd.select_option(label=label); await self.sleep(0.68)
            await self.shot(f"r5_backdrop_{i+1}")
        await self.sleep(0.35)
        await self.glide_click("#closeScene", duration=0.36, after=0.20)
        await self.lift(""); await self.sleep(0.20)
        # 12 export square-framed final artwork
        await self.caption("最后导出。PNG 方便直接看，SVG 能继续改矢量，JC 工程下次还能打开接着编辑。")
        await self.sleep(0.35)
        await self.download_via_click("#png", "纸上生花.png")
        await self.sleep(0.32)
        await self.caption("PNG 好了，再导出 SVG。")
        await self.download_via_click("#svg", "纸上生花.svg")
        await self.sleep(0.32)
        await self.caption("最后保存 JC 工程。")
        await self.download_via_click("#saveProject", "纸上生花.jc")
        await self.sleep(0.55)
        await self.caption("三种格式都存好了，想直接看、继续修，还是留到下次打开，都可以。")
        await self.sleep(0.90)
        await self.shot("r5_exported")
        await self.end_clip("app5_interact", pad=True)

    async def run(self):
        await self.prepare()
        steps = [
            ("ch1", self.shot1_prompt), ("ch1", self.shot1_variants), ("ch1", self.shot1_controls),
            ("ch1", self.shot1_style_input), ("ch1", self.shot1_style_result),
            ("ch2", self.shot2_native_input), ("ch2", self.shot2_native_result),
            ("ch3", self.shot3_real_input), ("ch3", self.shot3_real_result1),
            ("ch4", lambda: self.shot4_ai_input("app4_dog_input", "dog.jpg", DOG_DESC, DOG_SEED, "小狗这种毛茸茸的题材，智能刻法会选阴刻，背景先去干净，再交给模型重画。", "再看传统的 AI 图生剪纸。先传一张小狗照片，写清楚特征，种子固定一下，方便复现。")),
            ("ch4", lambda: self.shot4_ai_result("app4_dog_result", "黑色小狗出来了，垂耳朵、亮眼睛和前爪都保住了。", "阴刻的块面配上月牙纹，远远看也像一只憨憨的小狗。")),
            ("ch4", lambda: self.shot4_ai_input("app4_canal_input", "arch2.jpg", CANAL_DESC, CANAL_SEED, "这次画面里有建筑、船和水面，智能刻法改用阴阳结合，纹样轻一点，让层次清楚些。", "再换一张水城运河的照片。", 55)),
            ("ch4", lambda: self.shot4_ai_result("app4_canal_result", "运河的结果，尖顶房子和一排小船都很好认。", "水纹收得很整齐，云头和花纹也用了传统剪纸常见的月牙和柳叶。")),
            ("ch5", self.shot5_gen_input), ("ch5", self.shot5_interact),
        ]
        try:
            for key, fn in steps:
                if not self.enabled(key): continue
                self.log(f"===== {key}: {fn.__name__ if hasattr(fn,'__name__') else 'lambda'} =====")
                await fn()
                if self.errors: self.log("ERRORS so far: " + json.dumps(self.errors[-3:], ensure_ascii=False))
        finally:
            try: await self.browser.close()
            except Exception: pass
            try: await self.pw.stop()
            except Exception: pass
            self.log(f"ALL DONE downloads={len(self.downloads)} errors={len(self.errors)}")
            if self.errors: print("PAGE ERRORS:", self.errors, flush=True)

async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", required=True); ap.add_argument("--dry", action="store_true"); ap.add_argument("--only", default="")
    args = ap.parse_args(); only = set(args.only.split(",")) if args.only else None
    await Showcase(args.url, dry=args.dry, only=only).run()

if __name__ == "__main__":
    asyncio.run(main())
