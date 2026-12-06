// 面板共用状态、表单控件与核心操作（把后端返回的蒙版写回图层、刷新体检等）。

import { api } from './api.js';
import { doc, SIZE, newLayer, activeLayer, pushHistory, markDirty, emit } from './doc.js';
import { h, toast, withBusy, dataURLToMaskCanvas, maskToDataURL, loadImage, createCanvas } from './util.js';
import { requestRender } from './render.js';

export const app = {
  status: null,
  step: 'input',
  candidates: [],
  selected: -1,
  busyDepth: 0,
  params: {
    stylize: {
      mode: 'positive', frame: 'circle', smooth: 3, detail: 0.6, keep_thin: 1.5, line_width: 2.5, line_detail: 0.7, margin: 6,
      cell: 14, angle: 45, hole_shape: 'circle', contrast: 1.2, gamma: 1, invert: false, region: 'subject',
      n_layers: 4, palette: 'photo',
    },
    hollow: {
      type: 'sawtooth', spacing: 0, size: 0, margin: 8, thickness_ratio: 0.6, angle_mode: 'gradient',
      jitter: 0, seed: 0, keep_connected: true, scope: 'all',
    },
    connect: { width: 6, max_len: 200, min_island_area: 40, strengthen: 0, fillet: true, weak_width: 3 },
    symmetry: { kind: 'none', folds: 8, mode: 'union' },
    textcut: {
      text: '囍', font_key: 'mashanzheng', layout: 'auto', frame: 'circle', style: 'positive',
      ornament: 'sawtooth', border: 0.16, folds: 8,
    },
    rosette: { preset: 'classic', folds: 8, seed: 0, center_text: '', center_style: 'negative' },
    snow: { seed: 0, arms: 6, levels: 2, density: 1 },
    text2img: { prompt: '', steps: 1, n: 4, plain_background: true },
    export: { size_mm: 150, fold_kind: 'none', fold_folds: 8, png_scale: 2, title: '剪纸作品' },
  },
};

// ---------- 表单控件 ----------
export function slider(label, { min, max, step, value, unit = '', fmt = (v) => String(v), onChange }) {
  const val = h('span', { class: 'val' }, fmt(value) + unit);
  const input = h('input', {
    type: 'range', min, max, step, value,
    oninput: (e) => {
      const v = Number(e.target.value);
      val.textContent = fmt(v) + unit;
      onChange && onChange(v);
    },
  });
  return {
    el: h('div', { class: 'field' }, h('label', {}, label), input, val),
    set(v) {
      input.value = v;
      val.textContent = fmt(v) + unit;
    },
    get() {
      return Number(input.value);
    },
  };
}

export function selectField(label, options, value, onChange) {
  const sel = h('select', { onchange: (e) => onChange && onChange(e.target.value) },
    options.map(([v, l]) => h('option', { value: v, selected: String(v) === String(value) }, l)));
  return h('div', { class: 'field wide' }, h('label', {}, label), sel);
}

export function textField(label, value, onChange, placeholder = '') {
  const input = h('input', { type: 'text', value, placeholder, oninput: (e) => onChange && onChange(e.target.value) });
  return h('div', { class: 'field wide' }, h('label', {}, label), input);
}

export function checkField(label, checked, onChange) {
  return h('label', { class: 'check' },
    h('input', { type: 'checkbox', checked, onchange: (e) => onChange && onChange(e.target.checked) }), label);
}

export function chips(options, value, onChange) {
  const box = h('div', { class: 'chips' });
  const render = (v) => {
    box.replaceChildren(...options.map(([key, label]) =>
      h('button', {
        class: `chip${String(key) === String(v) ? ' on' : ''}`,
        onclick: () => {
          render(key);
          onChange && onChange(key);
        },
      }, label)));
  };
  render(value);
  return box;
}

export function section(title, ...children) {
  return h('div', {}, h('h3', {}, title), ...children);
}

// ---------- 核心操作 ----------
export async function setActiveMask(dataURL, { history = true } = {}) {
  const layer = activeLayer();
  if (!layer) return;
  const mask = await dataURLToMaskCanvas(dataURL, SIZE);
  if (history) pushHistory();
  const ctx = layer.mask.getContext('2d');
  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.drawImage(mask, 0, 0);
  markDirty(layer);
  emit('edit');
}

/** 用后端返回的一组图层替换全部图层（套色分层）。 */
export async function replaceLayers(list, { history = true } = {}) {
  const layers = [];
  for (const l of list) {
    const layer = newLayer(l.name, l.color);
    layer.mask.getContext('2d').drawImage(await dataURLToMaskCanvas(l.mask, SIZE), 0, 0);
    layers.push(layer);
  }
  if (history) pushHistory();
  doc.layers = layers;
  doc.active = Math.max(0, layers.length - 1);
  emit('layers');
}

export async function refreshStats() {
  const layer = activeLayer();
  if (!layer) return;
  try {
    const res = await api.analyze(maskToDataURL(layer.mask), app.params.connect.weak_width, true);
    doc.stats = res.stats;
    doc.overlay = res.overlay ? await loadImage(res.overlay) : null;
    emit('stats');
  } catch (e) {
    console.warn('体检失败', e);
  }
}

export async function prepareSource(url) {
  const res = await withBusy('正在抠出主体…', () => api.prepare(url, SIZE, true));
  const img = await loadImage(res.image);
  const maskImg = await loadImage(res.saliency);
  // 主体蒙版预览：原图上叠一层半透明红色
  const vis = createCanvas(SIZE);
  const c = vis.getContext('2d');
  c.drawImage(img, 0, 0, SIZE, SIZE);
  const red = createCanvas(SIZE);
  const rc = red.getContext('2d');
  rc.drawImage(maskImg, 0, 0, SIZE, SIZE);
  rc.globalCompositeOperation = 'source-in';
  rc.fillStyle = '#c8102e';
  rc.fillRect(0, 0, SIZE, SIZE);
  c.globalAlpha = 0.5;
  c.drawImage(red, 0, 0);
  doc.source = { image: res.image, saliency: res.saliency, img, vis, previewImg: img };
  // 照片生成的图案没有对称性，关掉之前留下的折痕
  doc.symmetry.kind = 'none';
  doc.foldOverlay = false;
  app.params.symmetry.kind = 'none';
  emit('symmetry');
  emit('source');
  await runStylize();
}

export async function runStylize() {
  if (!doc.source) {
    toast('请先在「输入」里上传照片或生成图像', 'error');
    return;
  }
  const res = await withBusy('正在生成剪纸图案…', () => api.stylize(doc.source.image, doc.source.saliency, app.params.stylize));
  if (res.layers) {
    await replaceLayers(res.layers);
  } else {
    // 单一图案的结果会覆盖整幅画面：之前若叠了多层，只保留当前这一层
    const keep = activeLayer();
    pushHistory();
    doc.layers = [keep];
    doc.active = 0;
    await setActiveMask(res.mask, { history: false });
    emit('layers');
  }
  requestRender();
  toast(`剪纸图案已生成（${res.time_ms} ms）`, 'success');
}

// ---------- 纹样小图标 ----------
const ICONS = {
  sawtooth: '<path d="M2 19 L6 6 L10 19 L14 6 L18 19 L22 19 L22 21 L2 21 Z"/>',
  crescent: '<path d="M16 3 A9 9 0 1 0 16 21 A7.5 7.5 0 1 1 16 3 Z"/>',
  dot: '<circle cx="12" cy="12" r="5.5"/>',
  drop: '<path d="M12 3 C17 10 19 13 19 15 A7 7 0 0 1 5 15 C5 13 7 10 12 3 Z"/>',
  diamond: '<path d="M12 3 L19 12 L12 21 L5 12 Z"/>',
  star: '<path d="M12 2.5 L14.9 9.2 L22 9.6 L16.6 14.3 L18.4 21.3 L12 17.4 L5.6 21.3 L7.4 14.3 L2 9.6 L9.1 9.2 Z"/>',
  petal: '<path d="M12 2 Q19 12 12 22 Q5 12 12 2 Z"/>',
  slit: '<rect x="10.4" y="3" width="3.2" height="18" rx="1.6"/>',
  swirl: '<path d="M12 12 a2 2 0 1 1 2 2 a4 4 0 1 1 -4 -4 a6 6 0 1 1 6 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
  wave: '<path d="M2 9 Q5.5 4 9 9 T16 9 T22 9 M2 16 Q5.5 11 9 16 T16 16 T22 16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/>',
  stripe: '<path d="M4 20 L10 4 M9 20 L15 4 M14 20 L20 4" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/>',
  lattice: '<path d="M3 9 L9 3 M3 16 L16 3 M5 21 L21 5 M12 21 L21 12 M6 12 L12 18 L18 12 L12 6 Z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>',
  crackle: '<path d="M3 7 L10 4 L15 9 L21 6 M10 4 L11 12 L4 14 L3 7 M15 9 L13 15 L20 17 L21 6 M11 12 L13 15 M4 14 L7 20 L13 15 M13 15 L16 21 L20 17" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>',
};

export function motifIcon(key) {
  const span = h('span', { html: `<svg viewBox="0 0 24 24" fill="currentColor">${ICONS[key] || ICONS.dot}</svg>` });
  return span.firstChild;
}
