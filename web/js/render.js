// 画布渲染：视口缩放、图层合成（纸张质感 + 投影）、叠加层。

import { createCanvas, clamp } from './util.js';
import { doc, SIZE } from './doc.js';
import { drawEffect, drawUnfold } from './effects.js';

export const view = { zoom: 1, x: 0, y: 0, w: 0, h: 0, dpr: 1 };
export const pointer = { x: 0.5, y: 0.5 };
/** 工具的即时预览（连接桥的连线、套索的轨迹），在文档坐标系里绘制。 */
export const overlayDraw = { fn: null };

let canvas = null;
let ctx = null;
let texture = null;
let rimA = null;
let rimB = null;
let flat = null;
let paperMask = null;
let holes = null;
let holesTint = null;
let innerTint = null;
let maskVersion = -1;
let innerVersion = -1;
let raf = 0;
let clock = 0;

function makeTexture() {
  // 纸纤维纹理：透明底上叠加黑白噪点与短纤维
  const n = 256;
  const t = createCanvas(n);
  const c = t.getContext('2d');
  const img = c.createImageData(n, n);
  for (let i = 0; i < img.data.length; i += 4) {
    const v = Math.random();
    const dark = v < 0.5;
    img.data[i] = img.data[i + 1] = img.data[i + 2] = dark ? 0 : 255;
    img.data[i + 3] = Math.abs(v - 0.5) * 2 * 46;
  }
  c.putImageData(img, 0, 0);
  for (let k = 0; k < 520; k++) {
    c.globalAlpha = 0.05 + Math.random() * 0.12;
    c.strokeStyle = Math.random() < 0.5 ? '#fff' : '#000';
    c.lineWidth = 0.4 + Math.random() * 0.9;
    const x = Math.random() * n, y = Math.random() * n, a = Math.random() * Math.PI, l = 5 + Math.random() * 20;
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l);
    c.stroke();
  }
  return t;
}

export function initRender(canvasEl) {
  canvas = canvasEl;
  ctx = canvas.getContext('2d');
  texture = makeTexture();
  rimA = createCanvas(SIZE);
  rimB = createCanvas(SIZE);
  flat = createCanvas(SIZE);
  paperMask = createCanvas(SIZE);
  holes = createCanvas(SIZE);
  holesTint = createCanvas(SIZE);
  innerTint = createCanvas(SIZE);
  resize();
  window.addEventListener('resize', () => {
    resize();
    fit();
  });
}

export function resize() {
  const rect = canvas.parentElement.getBoundingClientRect();
  view.dpr = window.devicePixelRatio || 1;
  view.w = rect.width;
  view.h = rect.height;
  canvas.width = Math.max(1, Math.round(rect.width * view.dpr));
  canvas.height = Math.max(1, Math.round(rect.height * view.dpr));
  requestRender();
}

export function fit() {
  const pad = 56;
  const z = Math.min((view.w - pad * 2) / SIZE, (view.h - pad * 2) / SIZE);
  view.zoom = Math.max(0.05, z);
  view.x = (view.w - SIZE * view.zoom) / 2;
  view.y = (view.h - SIZE * view.zoom) / 2;
  requestRender();
}

export function zoomAt(factor, cx, cy) {
  const nz = clamp(view.zoom * factor, 0.08, 12);
  const k = nz / view.zoom;
  view.x = cx - (cx - view.x) * k;
  view.y = cy - (cy - view.y) * k;
  view.zoom = nz;
  requestRender();
}

export function panBy(dx, dy) {
  view.x += dx;
  view.y += dy;
  requestRender();
}

export function screenToDoc(clientX, clientY) {
  const r = canvas.getBoundingClientRect();
  return { x: (clientX - r.left - view.x) / view.zoom, y: (clientY - r.top - view.y) / view.zoom };
}

export function setPointer(clientX, clientY) {
  const r = canvas.getBoundingClientRect();
  pointer.x = clamp((clientX - r.left) / Math.max(r.width, 1), 0, 1);
  pointer.y = clamp((clientY - r.top) / Math.max(r.height, 1), 0, 1);
}

/** 把一层的蒙版染成纸色，并加上纤维纹理与边缘的受光 / 背光。 */
function composeLayer(layer) {
  if (!layer.cache) layer.cache = createCanvas(SIZE);
  if (!layer.dirty) return layer.cache;
  const c = layer.cache.getContext('2d');
  c.globalCompositeOperation = 'source-over';
  c.globalAlpha = 1;
  c.clearRect(0, 0, SIZE, SIZE);
  c.drawImage(layer.mask, 0, 0);
  c.globalCompositeOperation = 'source-in';
  c.fillStyle = layer.color;
  c.fillRect(0, 0, SIZE, SIZE);
  c.globalCompositeOperation = 'source-atop';
  c.globalAlpha = 0.6;
  c.fillStyle = c.createPattern(texture, 'repeat');
  c.fillRect(0, 0, SIZE, SIZE);
  for (const [rim, dx, dy, color, alpha] of [[rimA, 1.4, 1.4, '#fff', 0.5], [rimB, -1.4, -1.4, '#000', 0.28]]) {
    const r = rim.getContext('2d');
    r.globalCompositeOperation = 'source-over';
    r.clearRect(0, 0, SIZE, SIZE);
    r.drawImage(layer.cache, 0, 0);
    r.globalCompositeOperation = 'destination-out';
    r.drawImage(layer.cache, dx, dy);
    r.globalCompositeOperation = 'source-in';
    r.fillStyle = color;
    r.fillRect(0, 0, SIZE, SIZE);
    c.globalAlpha = alpha;
    c.drawImage(rim, 0, 0);
  }
  c.globalAlpha = 1;
  c.globalCompositeOperation = 'source-over';
  layer.dirty = false;
  return layer.cache;
}

/** 所有可见图层压平后的画布（不带投影）。 */
export function flatCanvas() {
  const f = flat.getContext('2d');
  f.clearRect(0, 0, SIZE, SIZE);
  for (const layer of doc.layers) {
    if (!layer.visible) continue;
    f.globalAlpha = layer.opacity;
    f.drawImage(composeLayer(layer), 0, 0);
  }
  f.globalAlpha = 1;
  return flat;
}

/** 纸内部的镂空（不透光的外轮廓之外不算）：从边界泛洪填充"纸外"，剩下的空白就是内部孔洞。 */
function innerHolesCanvas() {
  if (innerVersion === doc.version) return innerTint;
  innerVersion = doc.version;
  const d = paperMask.getContext('2d').getImageData(0, 0, SIZE, SIZE).data;
  const outside = new Uint8Array(SIZE * SIZE);
  const stack = new Int32Array(SIZE * SIZE);
  let sp = 0;
  const push = (i) => {
    if (!outside[i] && d[i * 4 + 3] < 128) {
      outside[i] = 1;
      stack[sp++] = i;
    }
  };
  for (let x = 0; x < SIZE; x++) {
    push(x);
    push((SIZE - 1) * SIZE + x);
  }
  for (let y = 0; y < SIZE; y++) {
    push(y * SIZE);
    push(y * SIZE + SIZE - 1);
  }
  while (sp) {
    const i = stack[--sp];
    const x = i % SIZE;
    if (x > 0) push(i - 1);
    if (x < SIZE - 1) push(i + 1);
    if (i >= SIZE) push(i - SIZE);
    if (i < SIZE * (SIZE - 1)) push(i + SIZE);
  }
  const c = innerTint.getContext('2d');
  const img = c.createImageData(SIZE, SIZE);
  for (let i = 0, j = 0; i < outside.length; i++, j += 4) {
    img.data[j] = 255;
    img.data[j + 1] = 208;
    img.data[j + 2] = 138;
    img.data[j + 3] = d[j + 3] < 128 && !outside[i] ? 255 : 0;
  }
  c.putImageData(img, 0, 0);
  return innerTint;
}

function buildMasks() {
  if (maskVersion === doc.version) return;
  maskVersion = doc.version;
  const p = paperMask.getContext('2d');
  p.clearRect(0, 0, SIZE, SIZE);
  for (const layer of doc.layers) {
    if (!layer.visible) continue;
    p.drawImage(layer.mask, 0, 0);
  }
  const hc = holes.getContext('2d');
  hc.globalCompositeOperation = 'source-over';
  hc.clearRect(0, 0, SIZE, SIZE);
  hc.fillStyle = '#fff';
  hc.fillRect(0, 0, SIZE, SIZE);
  hc.globalCompositeOperation = 'destination-out';
  hc.drawImage(paperMask, 0, 0);
  const t = holesTint.getContext('2d');
  t.globalCompositeOperation = 'source-over';
  t.clearRect(0, 0, SIZE, SIZE);
  t.drawImage(holes, 0, 0);
  t.globalCompositeOperation = 'source-in';
  t.fillStyle = '#ffd08a';
  t.fillRect(0, 0, SIZE, SIZE);
}

export function requestRender() {
  if (!raf) {
    raf = requestAnimationFrame(() => {
      raf = 0;
      render();
    });
  }
}

export function startClock() {
  if (clock) return;
  const loop = (ms) => {
    clock = ms;
    if (doc.preview.mode !== 'paper' || doc.preview.parallax || doc.preview.unfold) render();
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

export function render() {
  if (!ctx) return;
  const dpr = view.dpr;
  const now = performance.now() / 1000;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, view.w, view.h);

  const mode = doc.preview.mode;
  if (mode !== 'paper') {
    buildMasks();
    drawEffect(ctx, mode, {
      flat: flatCanvas(), holesTint, t: now, vw: view.w, vh: view.h,
      innerTint: mode === 'light' ? innerHolesCanvas() : null,
    });
    return;
  }

  ctx.save();
  ctx.translate(view.x, view.y);
  ctx.scale(view.zoom, view.zoom);

  // 画板
  ctx.fillStyle = 'rgba(255,250,240,0.05)';
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.strokeStyle = 'rgba(255,250,240,0.22)';
  ctx.lineWidth = 1 / view.zoom;
  ctx.strokeRect(0, 0, SIZE, SIZE);

  if (doc.showSource && doc.source) {
    const img = doc.source.previewImg;
    if (img) {
      ctx.globalAlpha = 0.9;
      ctx.drawImage(img, 0, 0, SIZE, SIZE);
      ctx.globalAlpha = 1;
    }
  }

  const px = 1 / view.zoom;
  const par = doc.preview.parallax ? { x: pointer.x - 0.5, y: pointer.y - 0.5 } : { x: 0, y: 0 };
  const n = doc.layers.length;
  doc.layers.forEach((layer, i) => {
    if (!layer.visible) return;
    const depth = n > 1 ? i / (n - 1) : 0;
    const ox = par.x * depth * 26;
    const oy = par.y * depth * 26;
    const comp = composeLayer(layer);
    ctx.save();
    ctx.globalAlpha = layer.opacity;
    ctx.shadowColor = 'rgba(20,8,4,0.5)';
    ctx.shadowBlur = (5 + depth * 9) * view.zoom * dpr;
    ctx.shadowOffsetX = (2 + depth * 6 + par.x * 10) * view.zoom * dpr;
    ctx.shadowOffsetY = (3 + depth * 9 + par.y * 10) * view.zoom * dpr;
    ctx.drawImage(comp, ox, oy);
    ctx.restore();
  });

  if (doc.showOverlay && doc.overlay) {
    ctx.drawImage(doc.overlay, 0, 0, SIZE, SIZE);
  }

  if (doc.foldOverlay && doc.symmetry.kind !== 'none') {
    ctx.save();
    ctx.setLineDash([10 * px, 7 * px]);
    ctx.lineWidth = 1.6 * px;
    ctx.strokeStyle = 'rgba(120,200,255,0.9)';
    ctx.beginPath();
    ctx.rect(0, 0, SIZE, SIZE);
    ctx.clip();
    const cx = SIZE / 2, cy = SIZE / 2, r = SIZE * 0.72;
    const kind = doc.symmetry.kind, f = doc.symmetry.folds;
    const line = (x0, y0, x1, y1) => {
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    };
    if (kind === 'mirror_x' || kind === 'quad') line(cx, 0, cx, SIZE);
    if (kind === 'mirror_y' || kind === 'quad') line(0, cy, SIZE, cy);
    if (kind === 'radial' || kind === 'dihedral') {
      const count = kind === 'radial' ? f : f * 2;
      for (let k = 0; k < count; k++) {
        const a = (2 * Math.PI * k) / count;
        line(cx - Math.sin(a) * r, cy + Math.cos(a) * r, cx + Math.sin(a) * r, cy - Math.cos(a) * r);
      }
    }
    ctx.restore();
  }

  if (doc.selection) {
    ctx.save();
    ctx.globalAlpha = 0.18;
    ctx.fillStyle = '#3b82f6';
    ctx.drawImage(doc.selection, 0, 0);
    ctx.restore();
  }
  if (doc.selectionPath && doc.selectionPath.length > 2) {
    ctx.save();
    ctx.beginPath();
    doc.selectionPath.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.closePath();
    ctx.lineWidth = 2.2 * px;
    ctx.strokeStyle = 'rgba(255,255,255,0.95)';
    ctx.stroke();
    ctx.setLineDash([7 * px, 6 * px]);
    ctx.lineWidth = 1.4 * px;
    ctx.strokeStyle = '#1d4ed8';
    ctx.stroke();
    ctx.restore();
  }
  if (overlayDraw.fn) overlayDraw.fn(ctx, px);

  ctx.restore();

  if (doc.preview.unfold) {
    const u = doc.preview.unfold;
    u.t = Math.min(1, (now - u.start) / u.duration);
    drawUnfold(ctx, flatCanvas(), doc.symmetry.kind, doc.symmetry.folds, u.t, view.w, view.h);
    if (u.t >= 1) doc.preview.unfold = null;
  }
}

export { composeLayer };
