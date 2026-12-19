"""CDP screencast recorder used by the 纸上生花 demo-video pipeline.

Captures every changed frame (JPEG, 1920x1080) together with a monotonic
timestamp. `assemble.py` later resamples the variable-rate frames to 30 fps.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import time
from pathlib import Path


class Recorder:
    def __init__(self, context, page, out_root: str | os.PathLike):
        self.context = context
        self.page = page
        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.cdp = None
        self._registered = False
        self.active = False
        self.frames = []
        self.tasks = set()
        self.dir = None
        self.rates = []
        self._fast_start = None
        self.name = None
        self.events = []

    async def _ensure(self):
        if self.cdp is None:
            self.cdp = await self.context.new_cdp_session(self.page)
        if not self._registered:
            self.cdp.on("Page.screencastFrame", self._on_frame)
            self._registered = True

    def _on_frame(self, ev):
        if not self.active:
            return
        t = time.monotonic()
        idx = len(self.frames)
        fn = f"f{idx:06d}.jpg"
        try:
            data = base64.b64decode(ev["data"])
            with open(self.dir / fn, "wb") as f:
                f.write(data)
        except Exception as exc:  # pragma: no cover - disk errors only
            print("[recorder] frame write failed:", exc)
            return
        self.frames.append((t, fn))
        task = asyncio.create_task(self._ack(ev["sessionId"]))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _ack(self, session_id):
        try:
            await self.cdp.send("Page.screencastFrameAck", {"sessionId": session_id})
        except Exception:
            pass

    def mark(self, label):
        self.events.append({"label": label, "t": time.monotonic()})

    def begin_fast(self, speed: float):
        self._fast_start = (time.monotonic(), float(speed))

    def end_fast(self):
        if self._fast_start is not None:
            start, speed = self._fast_start
            self.rates.append((start, time.monotonic(), speed))
            self._fast_start = None

    async def start(self, name: str):
        await self._ensure()
        self.name = name
        self.dir = self.out_root / name
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        self.frames = []
        self.rates = []
        self.events = []
        self._fast_start = None
        self.active = True
        self.wall_start = time.monotonic()
        self._ack_send = await self.cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 93, "maxWidth": 1920, "maxHeight": 1080, "everyNthFrame": 1},
        )
        print(f"[recorder] started {name}")

    async def stop(self) -> dict:
        if self._fast_start is not None:
            self.end_fast()
        await asyncio.sleep(0.15)
        try:
            await self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        await asyncio.sleep(0.10)
        stop = time.monotonic()
        self.active = False
        if self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)
        if not self.frames:
            raise RuntimeError(f"No frames captured for {self.name}")
        t0 = self.frames[0][0]
        duration = round(stop - t0, 4)
        rows = [{"t": round(t - t0, 4), "file": fn} for t, fn in self.frames]
        rates = [
            {
                "start": round(max(0.0, s - t0), 4),
                "end": round(min(duration, e - t0), 4),
                "speed": speed,
            }
            for s, e, speed in self.rates
            if e > t0
        ]
        events = [{"label": label, "t": round(t - t0, 4)} for label, t in self.events if t >= t0]
        meta = {
            "name": self.name,
            "duration": duration,
            "frames": rows,
            "rates": rates,
            "events": events,
        }
        with open(self.dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        print(f"[recorder] stopped {self.name}: {len(rows)} frames, {duration:.2f}s raw")
        return meta
