#!/usr/bin/env python3
"""Assemble the 4-minute 纸上生花 showcase film (1920x1080@30, H.264+AAC).

Resamples each real CDP screencast to constant 30fps (honouring accelerated
waiting intervals recorded in meta.json), trims each clip to the exact target
duration in showcase_plan.py, cross-dissolves the 14 clips, muxes the Chinese
soothing Chinese-style soundtrack (Ripples by Kevin MacLeod, CC BY 4.0)
and writes the final 240.0 s master + cover.
"""
from __future__ import annotations
import argparse, json, math, subprocess, sys, time
from pathlib import Path
import numpy as np
from showcase_plan import CLIPS, CLIP_DURATION, CLIP_FADE, TITLES, FPS, TOTAL_TARGET, expected_total

VIDEO = Path(__file__).resolve().parent
WORK = VIDEO / ".work"
CAP = WORK / "capture"
ASM = WORK / "assembled_showcase"
CLIPS_DIR = ASM / "clips"
DEFAULT_OUT = VIDEO / "纸上生花-交互式剪纸设计演示.mp4"

def load_meta(name):
    p = CAP / name / "meta.json"
    if not p.exists():
        raise FileNotFoundError(f"missing capture metadata: {p}")
    return json.loads(p.read_text(encoding="utf-8"))

def speed_segments(meta):
    dur = float(meta["duration"])
    rates = sorted([r for r in meta.get("rates", []) if r["end"] > r["start"]], key=lambda r: r["start"])
    pts = {0.0, dur}
    for r in rates:
        pts.add(max(0.0, min(dur, float(r["start"]))))
        pts.add(max(0.0, min(dur, float(r["end"]))))
    pts = sorted(pts)
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a <= 1e-7:
            continue
        mid = (a + b) / 2.0
        sp = 1.0
        for r in rates:
            if float(r["start"]) <= mid < float(r["end"]):
                sp = float(r["speed"]); break
        segs.append((a, b, sp))
    out_dur = sum((b - a) / sp for a, b, sp in segs)
    return segs, out_dur

def out_to_raw(o, segs, dur):
    acc = 0.0
    for a, b, sp in segs:
        od = (b - a) / sp
        if o <= acc + od:
            return a + (o - acc) * sp
        acc += od
    return dur

def render_clip(name, force=False):
    meta = load_meta(name)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    target = float(CLIP_DURATION[name])
    nframes_target = int(round(target * FPS))
    target = nframes_target / FPS
    segs, out_dur = speed_segments(meta)
    if out_dur + 0.05 < target:
        print(f"[warn] {name}: captured output {out_dur:.2f}s < target {target:.2f}s; holding last frame", flush=True)
    nframes = nframes_target
    out = CLIPS_DIR / f"{name}.mp4"
    stamp = CLIPS_DIR / f"{name}.stamp"
    if out.exists() and stamp.exists() and not force:
        try:
            st = json.loads(stamp.read_text())
            if st.get("nframes") == nframes and st.get("raw_duration") == meta["duration"] and st.get("source_mtime") == Path(CAP / name / "meta.json").stat().st_mtime:
                print(f"[skip] {name}: cached ({nframes} frames, {target:.2f}s)", flush=True)
                return {"name": name, "duration": target, "nframes": nframes, "cached": True}
        except Exception:
            pass
    frames = meta["frames"]
    times = np.array([f["t"] for f in frames], dtype=np.float64)
    folder = CAP / name
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(FPS), "-i", "-",
        "-vf", "scale=1920:1080:flags=lanczos,format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-profile:v", "high", "-level", "4.2",
        "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", "90000",
        "-g", "60", "-threads", "16", "-movflags", "+faststart", str(out),
    ]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    cache_idx = -1
    cache_bytes = b""
    written = 0
    try:
        for k in range(nframes):
            o = k / FPS
            raw_t = out_to_raw(min(o, out_dur - 1e-4), segs, meta["duration"])
            idx = int(np.searchsorted(times, raw_t + 1e-9, side="right") - 1)
            if idx < 0: idx = 0
            if idx >= len(frames): idx = len(frames) - 1
            if idx != cache_idx:
                cache_idx = idx
                cache_bytes = (folder / frames[idx]["file"]).read_bytes()
            proc.stdin.write(cache_bytes)
            written += 1
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        rc = proc.wait()
    except Exception:
        try: proc.kill()
        except Exception: pass
        raise
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed for {name}: {err[-2000:]}")
    st = {"nframes": nframes, "raw_duration": meta["duration"], "out_duration": target, "speed": segs,
          "source_mtime": Path(CAP / name / "meta.json").stat().st_mtime}
    stamp.write_text(json.dumps(st, ensure_ascii=False, indent=2))
    print(f"[ok] {name}: {nframes} frames = {target:.2f}s (raw {meta['duration']:.2f}s, captured out {out_dur:.2f}s), {time.time()-t0:.1f}s encode", flush=True)
    return {"name": name, "duration": target, "nframes": nframes, "cached": False}

def run_ffmpeg(cmd, what=""):
    print(f"[ffmpeg] {what}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        print(p.stderr.decode("utf-8", "replace")[-4000:])
        raise RuntimeError(f"ffmpeg {what} failed with {p.returncode}")
    print(f"[ffmpeg] {what} done in {time.time()-t0:.1f}s", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only-render", action="store_true")
    ap.add_argument("--skip-audio", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    ASM.mkdir(parents=True, exist_ok=True)
    clips = []
    for name, dur, fade in CLIPS:
        c = render_clip(name, force=args.force)
        c["fade"] = fade
        clips.append(c)
    if args.only_render:
        return
    inputs = []
    for c in clips:
        inputs += ["-i", str(CLIPS_DIR / f"{c['name']}.mp4")]
    filters = []
    prev = "[0:v]"
    cum = clips[0]["duration"]
    transitions = []
    for i in range(1, len(clips)):
        D = float(clips[i]["fade"])
        lab = f"[vx{i}]"
        if D > 0:
            off = cum - D
            filters.append(f"{prev}[{i}:v]xfade=transition=fade:duration={D}:offset={off:.4f},fps={FPS},settb=1/90000,setpts=PTS-STARTPTS{lab}")
            transitions.append({"from": clips[i-1]["name"], "to": clips[i]["name"], "type": "fade", "start": round(off, 4), "duration": D})
            cum = cum + clips[i]["duration"] - D
        else:
            filters.append(f"{prev}[{i}:v]concat=n=2:v=1:a=0,fps={FPS},settb=1/90000,setpts=PTS-STARTPTS{lab}")
            transitions.append({"from": clips[i-1]["name"], "to": clips[i]["name"], "type": "cut", "start": round(cum, 4), "duration": 0})
            cum = cum + clips[i]["duration"]
        prev = lab
    total = float(TOTAL_TARGET)
    filters.append(f"{prev}trim=start=0:duration={total:.3f},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=0.6,trim=start=0:duration={total:.3f},setpts=PTS-STARTPTS,fade=t=in:st=0:d=0.55:color=0xf7efe1,fade=t=out:st={total-1.35:.3f}:d=1.35:color=0xf7efe1,format=yuv420p[vout]")
    silent = ASM / "silent.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + inputs + [
        "-filter_complex", ";".join(filters), "-map", "[vout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-profile:v", "high", "-level", "4.2",
        "-pix_fmt", "yuv420p", "-r", str(FPS), "-g", "60", "-threads", "24",
        "-t", f"{total:.3f}", "-movflags", "+faststart", str(silent),
    ]
    run_ffmpeg(cmd, f"assemble {len(clips)} clips (fade/cut) → silent master ({total:.2f}s)")
    timeline = []
    cursor = 0.0
    for i, c in enumerate(clips):
        start = 0.0 if i == 0 else cursor - c["fade"]
        if start < 0: start = 0.0
        timeline.append({"name": c["name"], "title": TITLES.get(c["name"], c["name"]), "start": round(start, 3),
                         "end": round(min(total, start + c["duration"]), 3), "duration": round(c["duration"], 3), "fade_before": c["fade"]})
        cursor = start + c["duration"] if i > 0 else c["duration"]
    info = {"fps": FPS, "duration": total, "natural_total": round(cum, 4),
            "clips": timeline, "transitions": transitions}
    (ASM / "timeline.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.skip_audio:
        print("skipped audio mux"); return
    bgm = WORK / "audio" / "bgm_showcase.wav"
    if not bgm.exists():
        raise FileNotFoundError(f"soundtrack missing: {bgm}; run the music mastering step first")
    out = Path(args.out)
    af = f"volume=-2.0dB,afade=t=in:st=0:d=1.0,afade=t=out:st={total-3.0:.3f}:d=3.0,atrim=0:{total:.3f},asetpts=PTS-STARTPTS"
    cmd2 = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(silent), "-i", str(bgm),
        "-filter_complex", f"[1:a]{af}[a]",
        "-map", "0:v:0", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{total:.3f}",
        "-metadata", "title=纸上生花 · 交互式剪纸设计",
        "-metadata", "artist=PaperCutStudio",
        "-metadata", "comment=All application footage captured from the real local 纸上生花 web app. Music: Ripples by Kevin MacLeod (incompetech.com), licensed CC BY 4.0.",
        "-movflags", "+faststart", str(out),
    ]
    run_ffmpeg(cmd2, f"mux soundtrack → {out.name}")
    cover = VIDEO / "封面.jpg"
    run_ffmpeg(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "4.2", "-i", str(out), "-frames:v", "1", "-q:v", "2", str(cover)], "cover frame")
    print(f"[done] {out} ({out.stat().st_size/1e6:.1f} MB), duration {total:.2f}s")
    for t in timeline:
        print(f"  {t['start']:7.2f} – {t['end']:7.2f}  {t['name']:16s} {t['title']}")

if __name__ == "__main__":
    main()
