#!/usr/bin/env bash
# Rebuild the 4-minute 纸上生花 showcase film from source.
# Prerequisites: integrated app server running (see README), Python 3 with
# playwright (Chromium), ffmpeg with libx264 + aac, numpy/Pillow, network access
# to Google Fonts for rendering the title/chapter/summary cards.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
URL="${JIANCHUN_URL:-http://127.0.0.1:42113/}"
PY="${PYTHON:-python3}"

echo "[1/4] Mastering single Chinese-style soundtrack (Ripples, Kevin MacLeod, CC BY 4.0) ..."
mkdir -p video/.work/audio
ffmpeg -y -hide_banner -loglevel error \
  -i "video/assets/music/Ripples-Kevin_MacLeod.mp3" \
  -filter_complex "[0:a]atrim=0:200.40,asetpts=PTS-STARTPTS,atempo=0.8350,apad,atrim=0:240,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=1.5,afade=t=out:st=235.5:d=4.5,loudnorm=I=-17:TP=-1.5:LRA=11,aresample=44100[a]" \
  -map "[a]" -c:a pcm_s16le -ar 44100 -ac 2 video/.work/audio/bgm_showcase.wav

echo "[2/4] Recording real app interactions from $URL (≈3.5 minutes real GPU generation + editing) ..."
"$PY" video/record_showcase.py --url "$URL"

echo "[3/4] Rendering title / chapter / comparison / summary motion cards ..."
"$PY" video/render_cards_showcase.py

echo "[4/4] Assembling 17 clips → 04:00 master + cover ..."
"$PY" video/assemble_showcase.py
echo "Done: video/纸上生花-交互式剪纸设计演示.mp4"
