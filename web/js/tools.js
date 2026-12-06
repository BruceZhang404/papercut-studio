// 交互工具：剪刀笔、补纸笔、镂空笔、连接桥、套索、平滑笔、抓手。
// 所有笔触都作用在当前图层的蒙版画布上（alpha = 纸），并支持对称绘制。

import { doc, activeLayer, pushHistory, markDirty, SIZE, setSelection, emit, onChange } from './doc.js';
import { requestRender, screenToDoc, zoomAt, panBy, setPointer, overlayDraw } from './render.js';
import { createCanvas, h, toast } from './util.js';

export const toolState = {
  tool: 'cut',
  size: 14,
  punchShape: 'crescent',
  punchSize: 40,
  punchSpacing: 1.5,
  punchAngle: 'follow',
  bridgeWidth: 8,
  smooth: 3,
};

export const TOOL_LIST = [
  { key: 'cut', glyph: '剪', name: '剪刀笔', hint: '擦掉纸 = 剪掉' },
  { key: 'add', glyph: '补', name: '补纸笔', hint: '补上纸' },
  { key: 'punch', glyph: '镂', name: '镂空笔', hint: '沿拖动轨迹连续打出镂空形状' },
  { key: 'bridge', glyph: '桥', name: '连接桥', hint: '从一处拖到另一处，补一条纸带把两块连起来' },
  { key: 'lasso', glyph: '套', name: '套索', hint: '圈选一块区域后做整体操作' },
  { key: 'smooth', glyph: '润', name: '平滑笔', hint: '把边缘的毛刺磨圆' },
  { key: 'pan', glyph: '挪', name: '抓手', hint: '拖动画布；滚轮缩放' },
];

// ---------- 对称 ----------
function identity(dx, dy) {
  return [dx, dy];
}

export function symPoints(p) {
  const { kind, folds, live } = doc.symmetry;
  if (!live || kind === 'none') return [{ x: p.x, y: p.y, tf: identity }];
  const c = SIZE / 2;
  const out = [];
  if (kind === 'mirror_x') {
    out.push({ x: p.x, y: p.y, tf: identity }, { x: SIZE - p.x, y: p.y, tf: (dx, dy) => [-dx, dy] });
  } else if (kind === 'mirror_y') {
    out.push({ x: p.x, y: p.y, tf: identity }, { x: p.x, y: SIZE - p.y, tf: (dx, dy) => [dx, -dy] });
  } else if (kind === 'quad') {
    out.push(
      { x: p.x, y: p.y, tf: identity },
      { x: SIZE - p.x, y: p.y, tf: (dx, dy) => [-dx, dy] },
      { x: p.x, y: SIZE - p.y, tf: (dx, dy) => [dx, -dy] },
      { x: SIZE - p.x, y: SIZE - p.y, tf: (dx, dy) => [-dx, -dy] },
    );
  } else {
    const dx = p.x - c, dy = p.y - c;
    const rot = (a) => (ux, uy) => [ux * Math.cos(a) - uy * Math.sin(a), ux * Math.sin(a) + uy * Math.cos(a)];
    for (let k = 0; k < folds; k++) {
      const a = (2 * Math.PI * k) / folds;
      const ca = Math.cos(a), sa = Math.sin(a);
      const r = rot(a);
      out.push({ x: c + dx * ca - dy * sa, y: c + dx * sa + dy * ca, tf: r });
      if (kind === 'dihedral') {
        out.push({ x: c - dx * ca - dy * sa, y: c - dx * sa + dy * ca, tf: (ux, uy) => r(-ux, uy) });
      }
    }
  }
  return out;
}

// ---------- 镂空形状 ----------
function crescentPath() {
  const r1 = 0.5, r2 = 0.4, d = 0.22;
  const x = (d * d + r1 * r1 - r2 * r2) / (2 * d);
  const y = Math.sqrt(r1 * r1 - x * x);
  const p1 = Math.atan2(y, x);
  const p2 = Math.atan2(y, x - d);
  const p = new Path2D();
  p.arc(0, 0, r1, 2 * Math.PI - p1, p1, false);
  p.arc(d, 0, r2, p2, 2 * Math.PI - p2, false);
  p.closePath();
  return p;
}

function polyPath(pts) {
  const p = new Path2D();
  pts.forEach(([x, y], i) => (i ? p.lineTo(x, y) : p.moveTo(x, y)));
  p.closePath();
  return p;
}

function starPath(n = 5, inner = 0.2) {
  const pts = [];
  for (let i = 0; i < n * 2; i++) {
    const r = i % 2 ? inner : 0.5;
    const a = (Math.PI * i) / n - Math.PI / 2;
    pts.push([Math.cos(a) * r, Math.sin(a) * r]);
  }
  return polyPath(pts);
}

function swirlPath() {
  const p = new Path2D();
  const turns = 1.6;
  for (let i = 0; i <= 60; i++) {
    const t = i / 60;
    const a = t * turns * Math.PI * 2;
    const r = 0.06 + t * 0.42;
    const x = Math.cos(a) * r, y = Math.sin(a) * r;
    if (i) p.lineTo(x, y);
    else p.moveTo(x, y);
  }
  return p;
}

export const PUNCH_SHAPES = {
  circle: { label: '圆点', path: () => { const p = new Path2D(); p.arc(0, 0, 0.5, 0, Math.PI * 2); return p; } },
  crescent: { label: '月牙', path: crescentPath },
  sawtooth: { label: '锯齿', path: () => polyPath([[0, -0.5], [0.32, 0.5], [-0.32, 0.5]]) },
  drop: { label: '水滴', path: () => {
    const p = new Path2D();
    p.moveTo(0, -0.5);
    p.bezierCurveTo(0.46, -0.05, 0.5, 0.5, 0, 0.5);
    p.bezierCurveTo(-0.5, 0.5, -0.46, -0.05, 0, -0.5);
    return p;
  } },
  diamond: { label: '菱形', path: () => polyPath([[0, -0.5], [0.32, 0], [0, 0.5], [-0.32, 0]]) },
  star: { label: '星形', path: () => starPath(5, 0.2) },
  petal: { label: '柳叶', path: () => {
    const p = new Path2D();
    p.moveTo(0, -0.5);
    p.quadraticCurveTo(0.44, 0, 0, 0.5);
    p.quadraticCurveTo(-0.44, 0, 0, -0.5);
    return p;
  } },
  heart: { label: '心形', path: () => {
    const p = new Path2D();
    p.moveTo(0, 0.46);
    p.bezierCurveTo(-0.78, -0.08, -0.36, -0.62, 0, -0.2);
    p.bezierCurveTo(0.36, -0.62, 0.78, -0.08, 0, 0.46);
    return p;
  } },
  square: { label: '方孔', path: () => { const p = new Path2D(); p.rect(-0.4, -0.4, 0.8, 0.8); return p; } },
  swirl: { label: '涡旋', path: swirlPath, stroke: 0.09 },
  slit: { label: '细缝', path: () => { const p = new Path2D(); p.moveTo(0, -0.42); p.lineTo(0, 0.42); return p; }, stroke: 0.14 },
};
const pathCache = {};

function stamp(ctx, shape, x, y, size, angle, mode) {
  const def = PUNCH_SHAPES[shape] || PUNCH_SHAPES.circle;
  if (!pathCache[shape]) pathCache[shape] = def.path();
  ctx.save();
  ctx.globalCompositeOperation = mode === 'cut' ? 'destination-out' : 'source-over';
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.scale(size, size);
  ctx.fillStyle = '#fff';
  ctx.strokeStyle = '#fff';
  if (def.stroke) {
    ctx.lineWidth = def.stroke;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.stroke(pathCache[shape]);
  } else {
    ctx.fill(pathCache[shape]);
  }
  ctx.restore();
}

function strokeSegment(ctx, p0, p1, size, mode) {
  ctx.save();
  ctx.globalCompositeOperation = mode === 'cut' ? 'destination-out' : 'source-over';
  ctx.strokeStyle = '#fff';
  ctx.fillStyle = '#fff';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = size;
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.lineTo(p1.x, p1.y);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(p1.x, p1.y, size / 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function smoothAt(layer, x, y, r, strength) {
  const x0 = Math.max(0, Math.floor(x - r)), y0 = Math.max(0, Math.floor(y - r));
  const x1 = Math.min(SIZE, Math.ceil(x + r)), y1 = Math.min(SIZE, Math.ceil(y + r));
  const w = x1 - x0, hh = y1 - y0;
  if (w < 3 || hh < 3) return;
  const tmp = createCanvas(w, hh);
  const tc = tmp.getContext('2d', { willReadFrequently: true });
  tc.filter = `blur(${strength}px)`;
  tc.drawImage(layer.mask, -x0, -y0);
  const d = tc.getImageData(0, 0, w, hh);
  for (let i = 3; i < d.data.length; i += 4) d.data[i] = d.data[i] > 127 ? 255 : 0;
  tc.putImageData(d, 0, 0);
  const c = layer.mask.getContext('2d');
  c.save();
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.clip();
  c.clearRect(x0, y0, w, hh);
  c.drawImage(tmp, x0, y0);
  c.restore();
}

function applySelection(mode) {
  const layer = activeLayer();
  if (!layer || !doc.selection) return;
  pushHistory();
  const c = layer.mask.getContext('2d');
  c.save();
  c.globalCompositeOperation = mode === 'cut' ? 'destination-out' : 'source-over';
  c.drawImage(doc.selection, 0, 0);
  c.restore();
  markDirty(layer);
  emit('edit');
}

function smoothSelection() {
  const layer = activeLayer();
  if (!layer || !doc.selectionPath || doc.selectionPath.length < 3) return;
  pushHistory();
  const tmp = createCanvas(SIZE);
  const tc = tmp.getContext('2d');
  tc.filter = `blur(${Math.max(1, toolState.smooth)}px)`;
  tc.drawImage(layer.mask, 0, 0);
  const d = tc.getImageData(0, 0, SIZE, SIZE);
  for (let i = 3; i < d.data.length; i += 4) d.data[i] = d.data[i] > 127 ? 255 : 0;
  tc.putImageData(d, 0, 0);
  const c = layer.mask.getContext('2d');
  c.save();
  c.beginPath();
  doc.selectionPath.forEach((p, i) => (i ? c.lineTo(p.x, p.y) : c.moveTo(p.x, p.y)));
  c.closePath();
  c.clip();
  c.clearRect(0, 0, SIZE, SIZE);
  c.drawImage(tmp, 0, 0);
  c.restore();
  markDirty(layer);
  emit('edit');
}

export function clearSelection() {
  doc.selectionPath = null;
  setSelection(null);
}

// ---------- 工具定义 ----------
const TOOLS = {
  cut: {
    down(layer, p) {
      const c = layer.mask.getContext('2d');
      for (const q of symPoints(p)) strokeSegment(c, q, q, toolState.size, 'cut');
      markDirty(layer);
    },
    move(layer, p, last) {
      const c = layer.mask.getContext('2d');
      const a = symPoints(last), b = symPoints(p);
      for (let i = 0; i < b.length; i++) strokeSegment(c, a[i] || b[i], b[i], toolState.size, 'cut');
      markDirty(layer);
    },
  },
  add: {
    down(layer, p) {
      const c = layer.mask.getContext('2d');
      for (const q of symPoints(p)) strokeSegment(c, q, q, toolState.size, 'add');
      markDirty(layer);
    },
    move(layer, p, last) {
      const c = layer.mask.getContext('2d');
      const a = symPoints(last), b = symPoints(p);
      for (let i = 0; i < b.length; i++) strokeSegment(c, a[i] || b[i], b[i], toolState.size, 'add');
      markDirty(layer);
    },
  },
  punch: {
    down(layer, p) {
      this.acc = 0;
      this.angle = toolState.punchAngle === 'random' ? Math.random() * Math.PI * 2 : 0;
      this.stampAt(layer, p, 0);
    },
    move(layer, p, last) {
      const step = Math.max(4, toolState.punchSize * toolState.punchSpacing);
      const dx = p.x - last.x, dy = p.y - last.y;
      const dist = Math.hypot(dx, dy);
      if (dist < 1e-3) return;
      const dir = Math.atan2(dy, dx) + Math.PI / 2;
      if (toolState.punchAngle === 'follow') this.angle = dir;
      let remain = step - this.acc;
      while (remain <= dist) {
        const t = remain / dist;
        this.stampAt(layer, { x: last.x + dx * t, y: last.y + dy * t }, dir);
        remain += step;
      }
      this.acc = step - (remain - dist);
    },
    stampAt(layer, p, dir) {
      const c = layer.mask.getContext('2d');
      const ang = toolState.punchAngle === 'random' ? Math.random() * Math.PI * 2 : this.angle;
      const fx = Math.sin(ang), fy = -Math.cos(ang);
      for (const q of symPoints(p)) {
        // 对称副本的朝向跟着同一个对称变换走，否则一圈月牙会各朝各的方向
        const [ex, ey] = q.tf(fx, fy);
        stamp(c, toolState.punchShape, q.x, q.y, toolState.punchSize, Math.atan2(ex, -ey), 'cut');
      }
      markDirty(layer);
    },
  },
  bridge: {
    down(layer, p) {
      this.a = p;
      this.b = p;
      overlayDraw.fn = (ctx, px) => {
        ctx.save();
        ctx.lineCap = 'round';
        ctx.strokeStyle = 'rgba(255,255,255,0.85)';
        ctx.lineWidth = toolState.bridgeWidth;
        ctx.beginPath();
        ctx.moveTo(this.a.x, this.a.y);
        ctx.lineTo(this.b.x, this.b.y);
        ctx.stroke();
        ctx.restore();
      };
    },
    move(layer, p) {
      this.b = p;
    },
    up(layer) {
      overlayDraw.fn = null;
      if (!this.a) return;
      const c = layer.mask.getContext('2d');
      const a = symPoints(this.a), b = symPoints(this.b);
      for (let i = 0; i < b.length; i++) strokeSegment(c, a[i] || b[i], b[i], toolState.bridgeWidth, 'add');
      markDirty(layer);
      this.a = null;
    },
  },
  lasso: {
    down(layer, p) {
      this.pts = [p];
      overlayDraw.fn = (ctx) => {
        ctx.save();
        ctx.beginPath();
        this.pts.forEach((q, i) => (i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)));
        ctx.strokeStyle = 'rgba(255,255,255,0.9)';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.restore();
      };
    },
    move(layer, p) {
      const last = this.pts[this.pts.length - 1];
      if (Math.hypot(p.x - last.x, p.y - last.y) > 2) this.pts.push(p);
    },
    up(layer) {
      overlayDraw.fn = null;
      if (!this.pts || this.pts.length < 3) return;
      const sel = createCanvas(SIZE);
      const c = sel.getContext('2d');
      c.fillStyle = '#fff';
      c.beginPath();
      this.pts.forEach((q, i) => (i ? c.lineTo(q.x, q.y) : c.moveTo(q.x, q.y)));
      c.closePath();
      c.fill();
      doc.selectionPath = this.pts;
      setSelection(sel);
      this.pts = null;
    },
  },
  smooth: {
    down(layer, p) {
      for (const q of symPoints(p)) smoothAt(layer, q.x, q.y, toolState.size, toolState.smooth);
      markDirty(layer);
    },
    move(layer, p, last) {
      const dist = Math.hypot(p.x - last.x, p.y - last.y);
      const step = Math.max(2, toolState.size / 3);
      for (let d = step; d <= dist; d += step) {
        const t = d / dist;
        const q = { x: last.x + (p.x - last.x) * t, y: last.y + (p.y - last.y) * t };
        for (const s of symPoints(q)) smoothAt(layer, s.x, s.y, toolState.size, toolState.smooth);
      }
      markDirty(layer);
    },
  },
  pan: {},
};

// ---------- 工具选项条 ----------
function range(label, key, min, max, step, unit = '') {
  const val = h('span', { class: 'val' }, String(toolState[key]) + unit);
  const input = h('input', {
    type: 'range', min, max, step, value: toolState[key],
    oninput: (e) => {
      toolState[key] = Number(e.target.value);
      val.textContent = toolState[key] + unit;
    },
  });
  return h('label', {}, label, input, val);
}

function buildOptions() {
  const t = toolState.tool;
  const box = document.getElementById('tool-options');
  box.replaceChildren();
  const add = (...nodes) => box.append(...nodes);
  if (t === 'cut' || t === 'add' || t === 'smooth') {
    add(range('笔刷', 'size', 2, 120, 1, 'px'));
    if (t === 'smooth') add(range('力度', 'smooth', 1, 12, 0.5, 'px'));
  } else if (t === 'punch') {
    const sel = h('select', {
      onchange: (e) => { toolState.punchShape = e.target.value; },
    }, Object.entries(PUNCH_SHAPES).map(([k, v]) => h('option', { value: k, selected: toolState.punchShape === k }, v.label)));
    add(h('label', {}, '形状', sel));
    add(range('大小', 'punchSize', 8, 200, 1, 'px'));
    add(range('间距', 'punchSpacing', 0.6, 4, 0.1, '×'));
    const ang = h('select', { onchange: (e) => { toolState.punchAngle = e.target.value; } },
      [['follow', '跟随方向'], ['fixed', '固定'], ['random', '随机']].map(([k, l]) => h('option', { value: k, selected: toolState.punchAngle === k }, l)));
    add(h('label', {}, '朝向', ang));
  } else if (t === 'bridge') {
    add(range('桥宽', 'bridgeWidth', 2, 60, 1, 'px'));
  } else if (t === 'lasso') {
    const has = !!doc.selection;
    add(
      h('button', { class: 'btn small', disabled: !has, onclick: () => applySelection('cut') }, '剪掉选区'),
      h('button', { class: 'btn small', disabled: !has, onclick: () => applySelection('add') }, '填纸'),
      h('button', { class: 'btn small', disabled: !has, onclick: smoothSelection }, '平滑选区'),
      h('button', { class: 'btn small', disabled: !has, onclick: clearSelection }, '取消选择'),
    );
  }
  if (t !== 'pan') {
    const hint = TOOL_LIST.find((x) => x.key === t);
    add(h('span', { class: 'hint', style: { margin: 0 } }, hint ? hint.hint : ''));
  }
}

export function setTool(key) {
  if (!TOOLS[key]) return;
  toolState.tool = key;
  document.querySelectorAll('.tool').forEach((b) => b.classList.toggle('on', b.dataset.tool === key));
  const canvas = document.getElementById('view');
  canvas.style.cursor = key === 'pan' ? 'grab' : 'crosshair';
  buildOptions();
}

export function refreshToolOptions() {
  buildOptions();
}

export function initTools(canvas) {
  const bar = document.getElementById('tools');
  for (const t of TOOL_LIST) {
    bar.append(h('button', {
      class: 'tool', 'data-tool': t.key, title: `${t.name}：${t.hint}`,
      onclick: () => setTool(t.key),
    }, t.glyph, h('small', {}, String(TOOL_LIST.indexOf(t) + 1))));
  }
  setTool('cut');
  // 选区变化时刷新工具选项（套索的"剪掉选区"等按钮要跟着启用）
  onChange((type) => {
    if (type === 'selection') buildOptions();
  });

  let current = null;
  let last = null;
  let panning = null;
  let space = false;

  canvas.addEventListener('pointerdown', (e) => {
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch (err) {
      // 合成事件没有可捕获的指针，忽略即可
    }
    setPointer(e.clientX, e.clientY);
    if (e.button === 1 || space || toolState.tool === 'pan') {
      panning = { x: e.clientX, y: e.clientY };
      canvas.style.cursor = 'grabbing';
      return;
    }
    if (e.button !== 0) return;
    const layer = activeLayer();
    if (!layer || !layer.visible) {
      toast('当前图层被隐藏了，请先在「图层」里显示它', 'error');
      return;
    }
    const p = screenToDoc(e.clientX, e.clientY);
    const t = TOOLS[toolState.tool];
    if (toolState.tool !== 'lasso') pushHistory();
    current = t;
    last = p;
    t.down && t.down(layer, p, e);
    requestRender();
  });

  canvas.addEventListener('pointermove', (e) => {
    setPointer(e.clientX, e.clientY);
    if (panning) {
      panBy(e.clientX - panning.x, e.clientY - panning.y);
      panning = { x: e.clientX, y: e.clientY };
      return;
    }
    if (!current) return;
    const layer = activeLayer();
    const p = screenToDoc(e.clientX, e.clientY);
    current.move && current.move(layer, p, last, e);
    last = p;
    requestRender();
  });

  const finish = (e) => {
    if (panning) {
      panning = null;
      canvas.style.cursor = toolState.tool === 'pan' ? 'grab' : 'crosshair';
      return;
    }
    if (!current) return;
    current.up && current.up(activeLayer(), e);
    current = null;
    emit('edit');
    requestRender();
  };
  canvas.addEventListener('pointerup', finish);
  canvas.addEventListener('pointercancel', finish);

  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const r = canvas.getBoundingClientRect();
    zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });

  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
      space = true;
      canvas.style.cursor = 'grab';
    }
  });
  window.addEventListener('keyup', (e) => {
    if (e.code === 'Space') {
      space = false;
      canvas.style.cursor = toolState.tool === 'pan' ? 'grab' : 'crosshair';
    }
  });
}
