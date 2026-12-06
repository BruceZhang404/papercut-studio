// 预览效果：窗花、走马灯、光影、装裱，以及折叠展开动画。
// 所有绘制都在视口坐标系（CSS 像素）里完成。

import { SIZE } from './doc.js';

function shadow(ctx, blur, ox, oy, color = 'rgba(0,0,0,0.45)') {
  ctx.shadowColor = color;
  ctx.shadowBlur = blur;
  ctx.shadowOffsetX = ox;
  ctx.shadowOffsetY = oy;
}

function rnd(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function drawWindow(ctx, flat, t, vw, vh) {
  const g = ctx.createLinearGradient(0, 0, 0, vh);
  g.addColorStop(0, '#86b2e4');
  g.addColorStop(0.55, '#cfe2f1');
  g.addColorStop(1, '#f1dfbd');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, vw, vh);
  const sx = vw * 0.3, sy = vh * 0.24;
  const rg = ctx.createRadialGradient(sx, sy, 0, sx, sy, Math.max(vw, vh) * 0.6);
  rg.addColorStop(0, 'rgba(255,246,220,0.95)');
  rg.addColorStop(0.22, 'rgba(255,238,196,0.55)');
  rg.addColorStop(1, 'rgba(255,238,196,0)');
  ctx.fillStyle = rg;
  ctx.fillRect(0, 0, vw, vh);
  const r = rnd(7);
  for (let i = 0; i < 22; i++) {
    ctx.fillStyle = `rgba(255,255,255,${0.08 + r() * 0.16})`;
    ctx.beginPath();
    ctx.arc(r() * vw, vh * (0.35 + r() * 0.65), 14 + r() * 60, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.strokeStyle = 'rgba(60,40,30,0.35)';
  ctx.lineCap = 'round';
  for (let i = 0; i < 5; i++) {
    ctx.lineWidth = 3 + r() * 7;
    ctx.beginPath();
    const x = vw * (0.02 + r() * 0.2), y = vh * r();
    ctx.moveTo(x, y);
    ctx.bezierCurveTo(x + vw * 0.12, y - vh * 0.1, x + vw * 0.2, y + vh * 0.12, x + vw * (0.28 + r() * 0.15), y - vh * 0.05);
    ctx.stroke();
  }
  ctx.fillStyle = 'rgba(255,250,238,0.7)';
  ctx.fillRect(0, 0, vw, vh);

  const pane = Math.min(vw, vh) * 0.84;
  const cx = vw / 2, cy = vh / 2;
  ctx.strokeStyle = '#4a2f1f';
  ctx.lineWidth = Math.max(10, pane * 0.03);
  ctx.beginPath();
  for (let k = -4; k <= 4; k++) {
    const off = (k + 0.5) * pane;
    if (Math.abs(off) < Math.max(vw, vh)) {
      ctx.moveTo(cx + off, 0);
      ctx.lineTo(cx + off, vh);
      ctx.moveTo(0, cy + off);
      ctx.lineTo(vw, cy + off);
    }
  }
  ctx.stroke();
  ctx.strokeStyle = 'rgba(255,255,255,0.12)';
  ctx.lineWidth = 2;
  ctx.strokeRect(cx - pane / 2 + 6, cy - pane / 2 + 6, pane - 12, pane - 12);

  const s = pane * 0.88;
  ctx.save();
  shadow(ctx, 16, 5, 8, 'rgba(60,30,10,0.35)');
  ctx.drawImage(flat, cx - s / 2, cy - s / 2, s, s);
  ctx.restore();
}

function drawLantern(ctx, flat, t, vw, vh) {
  ctx.fillStyle = '#17110f';
  ctx.fillRect(0, 0, vw, vh);
  const cx = vw / 2, cy = vh * 0.5;
  const R = Math.min(vw, vh) * 0.25;
  const H = R * 2.25;
  const glow = ctx.createRadialGradient(cx, cy, R * 0.3, cx, cy, Math.max(vw, vh) * 0.62);
  glow.addColorStop(0, 'rgba(255,190,90,0.5)');
  glow.addColorStop(0.45, 'rgba(255,140,50,0.16)');
  glow.addColorStop(1, 'rgba(255,140,50,0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, vw, vh);

  const body = ctx.createLinearGradient(0, cy - H / 2, 0, cy + H / 2);
  body.addColorStop(0, '#ffc56a');
  body.addColorStop(0.5, '#fff3cf');
  body.addColorStop(1, '#ffb454');
  ctx.fillStyle = body;
  ctx.fillRect(cx - R, cy - H / 2, 2 * R, H);

  // 逐列贴图：把平面图案卷到圆柱面上，并随时间转动
  const offset = (t * 0.11) % 2;
  for (let x = -R; x < R; x++) {
    const th = Math.asin(x / R);
    let u = (th / Math.PI + 0.5 + offset) % 2;
    if (u < 0) u += 2;
    const sx = Math.floor((0.08 + (u / 2) * 0.84) * SIZE);
    ctx.drawImage(flat, sx, 0, 1, SIZE, cx + x, cy - H / 2, 1, H);
  }
  const shade = ctx.createLinearGradient(cx - R, 0, cx + R, 0);
  shade.addColorStop(0, 'rgba(0,0,0,0.66)');
  shade.addColorStop(0.28, 'rgba(0,0,0,0.12)');
  shade.addColorStop(0.5, 'rgba(0,0,0,0)');
  shade.addColorStop(0.72, 'rgba(0,0,0,0.12)');
  shade.addColorStop(1, 'rgba(0,0,0,0.66)');
  ctx.fillStyle = shade;
  ctx.fillRect(cx - R, cy - H / 2, 2 * R, H);

  const capH = H * 0.07;
  for (const y of [cy - H / 2 - capH, cy + H / 2]) {
    const cg = ctx.createLinearGradient(cx - R * 0.7, 0, cx + R * 0.7, 0);
    cg.addColorStop(0, '#5a0c14');
    cg.addColorStop(0.5, '#c8102e');
    cg.addColorStop(1, '#5a0c14');
    ctx.fillStyle = cg;
    ctx.fillRect(cx - R * 0.72, y, R * 1.44, capH);
    ctx.fillStyle = '#c9a227';
    ctx.fillRect(cx - R * 0.72, y + (y < cy ? capH - 3 : 0), R * 1.44, 3);
  }
  ctx.strokeStyle = '#c9a227';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx, cy - H / 2 - capH);
  ctx.lineTo(cx, cy - H / 2 - capH - H * 0.12);
  ctx.moveTo(cx, cy + H / 2 + capH);
  ctx.lineTo(cx, cy + H / 2 + capH + H * 0.1);
  ctx.stroke();
  const ty = cy + H / 2 + capH + H * 0.1;
  const sway = Math.sin(t * 1.6) * R * 0.05;
  ctx.strokeStyle = '#d9382e';
  ctx.lineWidth = 2;
  for (let i = -4; i <= 4; i++) {
    ctx.beginPath();
    ctx.moveTo(cx + i * 2, ty);
    ctx.lineTo(cx + i * 3.5 + sway, ty + H * 0.2);
    ctx.stroke();
  }
}

function drawLight(ctx, flat, holesTint, t, vw, vh) {
  const g = ctx.createLinearGradient(0, 0, vw, vh);
  g.addColorStop(0, '#2a1f18');
  g.addColorStop(1, '#120d0a');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, vw, vh);
  const s = Math.min(vw, vh) * 0.74;
  const cx = vw / 2 + Math.sin(t * 0.5) * 7, cy = vh / 2 + Math.cos(t * 0.37) * 5;
  const flick = 0.86 + 0.09 * Math.sin(t * 9.0) + 0.05 * Math.sin(t * 23.0 + 1.3);
  const canFilter = 'filter' in ctx;
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  if (canFilter) ctx.filter = 'blur(6px)';
  ctx.globalAlpha = flick;
  ctx.drawImage(holesTint, cx - s / 2, cy - s / 2, s, s);
  if (canFilter) ctx.filter = 'blur(26px)';
  ctx.globalAlpha = 0.55 * flick;
  ctx.drawImage(holesTint, cx - s / 2, cy - s / 2, s, s);
  ctx.restore();
  ctx.save();
  ctx.globalAlpha = 0.94;
  if (canFilter) ctx.filter = 'blur(1.2px)';
  ctx.drawImage(flat, cx - s / 2, cy - s / 2, s, s);
  ctx.restore();
  const v = ctx.createRadialGradient(vw / 2, vh / 2, Math.min(vw, vh) * 0.3, vw / 2, vh / 2, Math.max(vw, vh) * 0.75);
  v.addColorStop(0, 'rgba(0,0,0,0)');
  v.addColorStop(1, 'rgba(0,0,0,0.6)');
  ctx.fillStyle = v;
  ctx.fillRect(0, 0, vw, vh);
}

function drawFrame(ctx, flat, t, vw, vh) {
  const g = ctx.createRadialGradient(vw / 2, vh * 0.42, 10, vw / 2, vh / 2, Math.max(vw, vh) * 0.75);
  g.addColorStop(0, '#f1ebde');
  g.addColorStop(1, '#cfc4b0');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, vw, vh);
  const s = Math.min(vw, vh) * 0.6;
  const m = s * 0.15, f = s * 0.055;
  const cx = vw / 2, cy = vh / 2;
  const x0 = cx - s / 2 - m - f, y0 = cy - s / 2 - m - f;
  const w = s + 2 * m + 2 * f;
  ctx.save();
  shadow(ctx, 34, 0, 18, 'rgba(40,25,10,0.45)');
  ctx.fillStyle = '#3a271c';
  ctx.fillRect(x0, y0, w, w);
  ctx.restore();
  ctx.strokeStyle = 'rgba(255,255,255,0.12)';
  ctx.lineWidth = 2;
  ctx.strokeRect(x0 + 3, y0 + 3, w - 6, w - 6);
  ctx.fillStyle = '#fbf7ee';
  ctx.fillRect(cx - s / 2 - m, cy - s / 2 - m, s + 2 * m, s + 2 * m);
  ctx.strokeStyle = '#c9a227';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(cx - s / 2 - m * 0.55, cy - s / 2 - m * 0.55, s + m * 1.1, s + m * 1.1);
  ctx.save();
  shadow(ctx, 12, 3, 6, 'rgba(40,20,10,0.4)');
  ctx.drawImage(flat, cx - s / 2, cy - s / 2, s, s);
  ctx.restore();
  ctx.fillStyle = '#c8102e';
  ctx.fillRect(cx + s / 2 + m * 0.18, cy + s / 2 + m * 0.18, m * 0.2, m * 0.2);
}

export function drawEffect(ctx, mode, { flat, holesTint, innerTint, t, vw, vh }) {
  if (mode === 'window') drawWindow(ctx, flat, t, vw, vh);
  else if (mode === 'lantern') drawLantern(ctx, flat, t, vw, vh);
  else if (mode === 'light') drawLight(ctx, flat, innerTint, t, vw, vh);
  else if (mode === 'frame') drawFrame(ctx, flat, t, vw, vh);
}

const ease = (x) => (x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2);
const seg = (t, a, b) => ease(Math.max(0, Math.min(1, (t - a) / (b - a))));

/** 折叠展开动画：t 从 0 到 1，图案从折叠状态逐步展开成完整的对称图案。 */
export function drawUnfold(ctx, flat, kind, folds, t, vw, vh) {
  const s = Math.min(vw, vh) * 0.8;
  const half = SIZE / 2;
  ctx.save();
  ctx.fillStyle = `rgba(30,24,20,${0.86 * Math.min(1, (1 - t) * 5)})`;
  ctx.fillRect(0, 0, vw, vh);
  ctx.translate(vw / 2 - s / 2, vh / 2 - s / 2);
  ctx.scale(s / SIZE, s / SIZE);

  const part = (clip, sx, sy, shade) => {
    ctx.save();
    ctx.beginPath();
    clip(ctx);
    ctx.clip();
    ctx.translate(half, half);
    ctx.scale(Math.max(sx, 0.0001), Math.max(sy, 0.0001));
    ctx.translate(-half, -half);
    ctx.drawImage(flat, 0, 0);
    if (shade > 0) {
      ctx.fillStyle = `rgba(0,0,0,${shade})`;
      ctx.fillRect(0, 0, SIZE, SIZE);
    }
    ctx.restore();
  };
  const left = (c) => c.rect(0, 0, half, SIZE);
  const right = (c) => c.rect(half, 0, half, SIZE);
  const top = (c) => c.rect(0, 0, SIZE, half);
  const bottom = (c) => c.rect(0, half, SIZE, half);
  const tl = (c) => c.rect(0, 0, half, half);
  const tr = (c) => c.rect(half, 0, half, half);
  const bl = (c) => c.rect(0, half, half, half);
  const br = (c) => c.rect(half, half, half, half);

  if (kind === 'radial' || kind === 'dihedral') {
    const ang = ease(t) * Math.PI * 2;
    part((c) => {
      c.moveTo(half, half);
      c.arc(half, half, SIZE * 0.75, -Math.PI / 2, -Math.PI / 2 + ang);
      c.closePath();
    }, 1, 1, 0);
  } else if (kind === 'mirror_x') {
    part(right, 1, 1, 0);
    part(left, seg(t, 0.1, 1), 1, 0.45 * (1 - t));
  } else if (kind === 'mirror_y') {
    part(top, 1, 1, 0);
    part(bottom, 1, seg(t, 0.1, 1), 0.45 * (1 - t));
  } else {
    part(tr, 1, 1, 0);
    part(tl, seg(t, 0.0, 0.4), 1, 0.45 * (1 - t));
    part(br, 1, seg(t, 0.3, 0.7), 0.45 * (1 - t));
    part(bl, seg(t, 0.6, 1), seg(t, 0.6, 1), 0.45 * (1 - t));
  }
  ctx.restore();
}
