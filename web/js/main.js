// 入口：装配顶栏、工具、面板与状态栏，并处理全局快捷键。

import { api } from './api.js';
import { doc, onChange, addLayer, newLayer, undo, redo, canUndo, canRedo, SIZE, history } from './doc.js';
import { initRender, fit, requestRender, startClock, zoomAt, view, screenToDoc } from './render.js';
import { initTools, setTool, toolState, clearSelection, TOOL_LIST } from './tools.js';
import { initPanels, showStep, refreshPanel, openHelp } from './panels.js';
import { app, refreshStats, setActiveMask } from './core.js';
import { h, toast } from './util.js';

const $ = (id) => document.getElementById(id);

const SYM_QUICK = [
  ['off', '关', null],
  ['2', '对折', { kind: 'mirror_x', folds: 8 }],
  ['4', '四折', { kind: 'quad', folds: 8 }],
  ['6', '六折', { kind: 'dihedral', folds: 6 }],
  ['8', '八折', { kind: 'dihedral', folds: 8 }],
];

function currentSymQuick() {
  const s = doc.symmetry;
  if (!s.live || s.kind === 'none') return 'off';
  if (s.kind === 'mirror_x') return '2';
  if (s.kind === 'quad') return '4';
  if (s.kind === 'dihedral' && s.folds === 6) return '6';
  if (s.kind === 'dihedral' && s.folds === 8) return '8';
  return '';
}

function wireTopbar() {
  const seg = $('sym-quick');
  const draw = () => {
    const cur = currentSymQuick();
    seg.replaceChildren(...SYM_QUICK.map(([key, label, cfg]) => h('button', {
      class: key === cur ? 'on' : '',
      onclick: () => {
        if (!cfg) {
          doc.symmetry.live = false;
        } else {
          Object.assign(doc.symmetry, cfg, { live: true });
        }
        app.params.symmetry.kind = doc.symmetry.kind;
        app.params.symmetry.folds = doc.symmetry.folds;
        document.dispatchEvent(new CustomEvent('sym-change'));
        draw();
        requestRender();
        if (app.step === 'symmetry') refreshPanel();
      },
    }, label)));
  };
  draw();
  $('btn-undo').onclick = () => undo() && requestRender();
  $('btn-redo').onclick = () => redo() && requestRender();
  $('btn-zoom-in').onclick = () => zoomAt(1.25, view.w / 2, view.h / 2);
  $('btn-zoom-out').onclick = () => zoomAt(0.8, view.w / 2, view.h / 2);
  $('btn-fit').onclick = fit;
  $('btn-help').onclick = openHelp;
  const modal = $('modal');
  $('modal-close').onclick = () => { modal.hidden = true; };
  modal.onclick = (e) => { if (e.target === modal) modal.hidden = true; };
  return draw;
}

function wireStatus() {
  const box = $('status');
  const left = h('span');
  const right = h('span');
  box.append(left, h('span', { class: 'spacer' }), right);
  const draw = () => {
    const s = doc.stats;
    left.replaceChildren();
    if (s) {
      const cls = s.pieces === 1 ? 'ok' : s.pieces === 0 ? 'warn' : 'bad';
      left.append(
        h('span', { class: cls }, s.pieces === 1 ? '✓ 整张纸连成一体' : s.pieces === 0 ? '当前图层是空的' : `⚠ 有 ${s.pieces} 块纸没连上`),
        h('span', {}, `镂空 ${s.holes}`),
        h('span', { class: s.weak_points ? 'warn' : '' }, `薄弱处 ${s.weak_points}`),
      );
    }
    const t = TOOL_LIST.find((x) => x.key === toolState.tool);
    right.textContent = `${t ? t.name : ''} · ${Math.round(view.zoom * 100)}%`;
    $('zoom-readout').textContent = `${Math.round(view.zoom * 100)}%`;
  };
  $('view').addEventListener('pointermove', (e) => {
    const p = screenToDoc(e.clientX, e.clientY);
    const t = TOOL_LIST.find((x) => x.key === toolState.tool);
    right.textContent = `${t ? t.name : ''} · ${Math.round(p.x)}, ${Math.round(p.y)} · ${Math.round(view.zoom * 100)}%`;
  });
  return draw;
}

function wireKeys() {
  window.addEventListener('keydown', (e) => {
    const typing = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
    const mod = e.metaKey || e.ctrlKey;
    if (mod && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
      requestRender();
      return;
    }
    if (mod && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      redo();
      requestRender();
      return;
    }
    if (typing) return;
    if (e.key === 'Escape') {
      clearSelection();
      $('modal').hidden = true;
    } else if (/^[1-7]$/.test(e.key)) {
      setTool(TOOL_LIST[Number(e.key) - 1].key);
    } else if (e.key === '[' || e.key === ']') {
      toolState.size = Math.max(2, Math.min(120, toolState.size + (e.key === ']' ? 2 : -2)));
      const input = document.querySelector('#tool-options input[type=range]');
      if (input && ['cut', 'add', 'smooth'].includes(toolState.tool)) {
        input.value = toolState.size;
        input.dispatchEvent(new Event('input'));
      }
    }
  });
}

async function demo() {
  // 启动时先放一个团花，方便立刻看到效果
  try {
    const res = await api.rosette({ size: SIZE, preset: 'classic', folds: 8, seed: 0 });
    await setActiveMask(res.mask, { history: false });
    doc.symmetry.kind = 'dihedral';
    doc.symmetry.folds = res.folds;
    doc.foldOverlay = true;
    document.dispatchEvent(new CustomEvent('sym-change'));
    requestRender();
  } catch (e) {
    console.warn('示例团花生成失败', e);
  }
}

async function main() {
  const canvas = $('view');
  initRender(canvas);
  addLayer(newLayer('剪纸', '#C8102E'));
  initTools(canvas);
  initPanels();
  fit();
  startClock();

  const drawSym = wireTopbar();
  const drawStatus = wireStatus();
  wireKeys();

  let statsTimer = 0;
  const scheduleStats = () => {
    clearTimeout(statsTimer);
    statsTimer = setTimeout(refreshStats, 400);
  };
  document.addEventListener('sym-change', drawSym);
  onChange((type) => {
    if (type === 'layers') {
      refreshPanel();
      scheduleStats();
      requestRender();
    } else if (type === 'edit') {
      scheduleStats();
      requestRender();
    } else if (type === 'stats') {
      drawStatus();
      if (app.step === 'connect') refreshPanel();
    } else if (type === 'symmetry') {
      drawSym();
      if (app.step === 'symmetry') refreshPanel();
      requestRender();
    } else if (type === 'selection') {
      refreshPanel();
      requestRender();
    } else if (type === 'history') {
      $('btn-undo').disabled = !canUndo();
      $('btn-redo').disabled = !canRedo();
    } else if (type === 'source') {
      if (app.step === 'input') refreshPanel();
    }
    drawStatus();
  });
  $('btn-undo').disabled = true;
  $('btn-redo').disabled = true;
  drawStatus();

  try {
    app.status = await api.status();
  } catch (e) {
    toast('后端连接失败：' + e.message, 'error', 6000);
  }
  showStep('input');
  await demo();
  refreshStats();
  // 方便在控制台里查看状态
  window.__papercut = { doc, view, app, toolState, history };
}

main();
