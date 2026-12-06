// 通用小工具：DOM 构造、蒙版与 data URL 的转换、下载、提示。

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k === 'html') el.innerHTML = v;
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function createCanvas(w, h = w) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

export function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('图像加载失败'));
    img.src = src;
  });
}

/** 蒙版画布（alpha = 纸）→ 灰度 PNG data URL（255 = 纸）。 */
export function maskToDataURL(mask) {
  const w = mask.width, hh = mask.height;
  const src = mask.getContext('2d').getImageData(0, 0, w, hh).data;
  const tmp = createCanvas(w, hh);
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  const out = ctx.createImageData(w, hh);
  const d = out.data;
  for (let i = 0; i < src.length; i += 4) {
    const a = src[i + 3];
    d[i] = d[i + 1] = d[i + 2] = a;
    d[i + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
  return tmp.toDataURL('image/png');
}

/** 灰度 PNG data URL → 蒙版画布（alpha = 纸）。 */
export async function dataURLToMaskCanvas(url, size) {
  const img = await loadImage(url);
  const c = createCanvas(size, size);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, size, size);
  const d = ctx.getImageData(0, 0, size, size);
  const px = d.data;
  for (let i = 0; i < px.length; i += 4) {
    const a = px[i];
    px[i] = px[i + 1] = px[i + 2] = 255;
    px[i + 3] = a;
  }
  ctx.putImageData(d, 0, 0);
  return c;
}

export function canvasToDataURL(canvas) {
  return canvas.toDataURL('image/png');
}

export function download(content, filename, mime = 'image/png') {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function dataURLToBlob(dataURL) {
  const [head, b64] = dataURL.split(',');
  const mime = (head.match(/data:(.*?);/) || [])[1] || 'image/png';
  const bin = atob(b64);
  const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return new Blob([buf], { type: mime });
}

export function toast(msg, type = 'info', ms = 2600) {
  const box = document.getElementById('toasts');
  const el = h('div', { class: `toast ${type}` }, msg);
  box.append(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transition = 'opacity .3s';
    setTimeout(() => el.remove(), 320);
  }, ms);
}

export function setBusy(text) {
  const el = document.getElementById('busy');
  document.getElementById('busy-text').textContent = text || '处理中…';
  el.hidden = !text;
}

export async function withBusy(text, fn) {
  setBusy(text);
  try {
    return await fn();
  } finally {
    setBusy(null);
  }
}

export function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function hexToRgb(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex);
  if (!m) return [200, 16, 46];
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function uid() {
  return Math.random().toString(36).slice(2, 9);
}

export function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error('文件读取失败'));
    r.readAsDataURL(file);
  });
}
