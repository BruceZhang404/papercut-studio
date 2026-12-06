// 文档模型：图层、选区、对称设置，以及撤销 / 重做历史。

import { createCanvas, uid } from './util.js';

export const SIZE = 1024;

export const doc = {
  size: SIZE,
  layers: [],            // 自下而上
  active: 0,
  source: null,          // { image: dataURL, saliency: dataURL | null }
  symmetry: { kind: 'none', folds: 8, live: false },
  foldOverlay: false,
  overlay: null,         // 体检叠加图（HTMLImageElement）
  showOverlay: false,
  showSource: false,
  selection: null,       // 选区画布（alpha = 选中）
  preview: { mode: 'paper', parallax: false },
  title: '剪纸作品',
  stats: null,
  version: 0,            // 图层内容每变一次就加一，供渲染层缓存派生蒙版
};

const listeners = new Set();
export function onChange(fn) { listeners.add(fn); }
export function emit(type = 'change') {
  if (type === 'layers' || type === 'edit' || type === 'source') doc.version++;
  listeners.forEach((fn) => fn(type));
}

export function newLayer(name = '图层', color = '#C8102E') {
  const mask = createCanvas(SIZE);
  mask.getContext('2d', { willReadFrequently: true });
  return { id: uid(), name, color, visible: true, opacity: 1, mask, dirty: true, cache: null };
}

export function activeLayer() {
  return doc.layers[doc.active] || null;
}

export function markDirty(layer = activeLayer()) {
  if (layer) layer.dirty = true;
  doc.version++;
}

export function addLayer(layer, { activate = true, index = null } = {}) {
  if (index == null) doc.layers.push(layer);
  else doc.layers.splice(index, 0, layer);
  if (activate) doc.active = doc.layers.indexOf(layer);
  emit('layers');
  return layer;
}

export function removeLayer(i) {
  if (doc.layers.length <= 1) return false;
  pushHistory();
  doc.layers.splice(i, 1);
  doc.active = Math.min(doc.active, doc.layers.length - 1);
  emit('layers');
  return true;
}

export function moveLayer(i, dir) {
  const j = i + dir;
  if (j < 0 || j >= doc.layers.length) return;
  pushHistory();
  const [l] = doc.layers.splice(i, 1);
  doc.layers.splice(j, 0, l);
  doc.active = j;
  emit('layers');
}

/** 把第 i 层合并到它下面一层（按颜色混合后取并集）。 */
export function mergeDown(i) {
  if (i <= 0) return false;
  pushHistory();
  const top = doc.layers[i], bottom = doc.layers[i - 1];
  const ctx = bottom.mask.getContext('2d');
  ctx.drawImage(top.mask, 0, 0);
  bottom.dirty = true;
  doc.layers.splice(i, 1);
  doc.active = i - 1;
  emit('layers');
  return true;
}

export function duplicateLayer(i) {
  const src = doc.layers[i];
  const copy = newLayer(src.name + ' 副本', src.color);
  copy.opacity = src.opacity;
  copy.visible = src.visible;
  copy.mask.getContext('2d').drawImage(src.mask, 0, 0);
  pushHistory();
  addLayer(copy, { index: i + 1 });
  return copy;
}

export function setSelection(canvas) {
  doc.selection = canvas;
  emit('selection');
}

// ---------- 历史 ----------
export const history = { undo: [], redo: [], limit: 30 };

function alphaOf(mask) {
  const d = mask.getContext('2d').getImageData(0, 0, SIZE, SIZE).data;
  const out = new Uint8Array(SIZE * SIZE);
  for (let i = 0, j = 3; i < out.length; i++, j += 4) out[i] = d[j];
  return out;
}

function snapshot() {
  return {
    active: doc.active,
    layers: doc.layers.map((l) => ({
      id: l.id, name: l.name, color: l.color, visible: l.visible, opacity: l.opacity, alpha: alphaOf(l.mask),
    })),
  };
}

function restore(snap) {
  doc.layers = snap.layers.map((s) => {
    const layer = newLayer(s.name, s.color);
    layer.id = s.id;
    layer.visible = s.visible;
    layer.opacity = s.opacity;
    const ctx = layer.mask.getContext('2d');
    const img = ctx.createImageData(SIZE, SIZE);
    const d = img.data;
    for (let i = 0, j = 3; i < s.alpha.length; i++, j += 4) {
      d[j - 3] = d[j - 2] = d[j - 1] = 255;
      d[j] = s.alpha[i];
    }
    ctx.putImageData(img, 0, 0);
    return layer;
  });
  doc.active = Math.min(snap.active, doc.layers.length - 1);
  emit('layers');
}

/** 在做一次修改之前调用：记录当前状态。 */
export function pushHistory() {
  history.undo.push(snapshot());
  if (history.undo.length > history.limit) history.undo.shift();
  history.redo.length = 0;
  emit('history');
}

export function undo() {
  if (!history.undo.length) return false;
  history.redo.push(snapshot());
  restore(history.undo.pop());
  emit('history');
  return true;
}

export function redo() {
  if (!history.redo.length) return false;
  history.undo.push(snapshot());
  restore(history.redo.pop());
  emit('history');
  return true;
}

export function resetHistory() {
  history.undo.length = 0;
  history.redo.length = 0;
  emit('history');
}

export function canUndo() { return history.undo.length > 0; }
export function canRedo() { return history.redo.length > 0; }
