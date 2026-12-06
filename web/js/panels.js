// 右侧步骤面板：输入 / 剪纸化 / 镂空 / 连接 / 对称。

import { api } from './api.js';
import { doc, SIZE, activeLayer, pushHistory, markDirty, emit } from './doc.js';
import { h, toast, withBusy, maskToDataURL, fileToDataURL } from './util.js';
import { requestRender } from './render.js';
import { toolState, setTool } from './tools.js';
import {
  app, slider, selectField, textField, checkField, chips, section,
  setActiveMask, refreshStats, prepareSource, runStylize, motifIcon,
} from './core.js';
import { layersPanel, previewPanel, exportPanel, helpModal } from './panels2.js';

export const STEPS = [
  { key: 'input', n: 1, title: '输入' },
  { key: 'stylize', n: 2, title: '剪纸化' },
  { key: 'hollow', n: 3, title: '镂空' },
  { key: 'connect', n: 4, title: '连接' },
  { key: 'symmetry', n: 5, title: '对称' },
  { key: 'layers', n: 6, title: '图层' },
  { key: 'preview', n: 7, title: '预览' },
  { key: 'export', n: 8, title: '导出' },
];

const builders = {
  input: inputPanel, stylize: stylizePanel, hollow: hollowPanel, connect: connectPanel,
  symmetry: symmetryPanel, layers: layersPanel, preview: previewPanel, export: exportPanel,
};
let currentRefresh = null;

export function showStep(key) {
  if (!builders[key]) return;
  app.step = key;
  document.querySelectorAll('.step').forEach((b) => b.classList.toggle('on', b.dataset.step === key));
  const panel = document.getElementById('panel');
  const { el, refresh } = builders[key]();
  currentRefresh = refresh || null;
  panel.replaceChildren(el);
  panel.scrollTop = 0;
  if (key === 'connect') refreshStats();
}

export function refreshPanel() {
  if (currentRefresh) currentRefresh();
}

export function initPanels() {
  const nav = document.getElementById('steps');
  for (const s of STEPS) {
    nav.append(h('button', { class: 'step', 'data-step': s.key, onclick: () => showStep(s.key) },
      h('b', {}, `${s.n} ${s.title}`)));
  }
  showStep('input');
}

export function openHelp() {
  helpModal();
}

const fail = (e) => toast(e.message || String(e), 'error', 5200);

// ======================= 1 输入 =======================
function inputPanel() {
  const p = app.params;
  const st = app.status || {};
  const el = h('div', {}, h('h2', {}, '输入：从照片、文字或模板开始'));

  // ---- 照片 ----
  const thumb = h('img', { class: 'thumb', hidden: true, alt: '已上传的照片' });
  const file = h('input', { type: 'file', accept: 'image/*', hidden: true });
  const drop = h('div', { class: 'drop' }, st.saliency === false ? '分割网络权重未下载：先运行 scripts/download_weights.py' : '点击或拖入照片（JPG / PNG）');
  const upload = async (f) => {
    try {
      await prepareSource(await fileToDataURL(f));
    } catch (e) {
      fail(e);
    }
  };
  drop.onclick = () => file.click();
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
  };
  file.onchange = () => {
    if (file.files[0]) upload(file.files[0]);
    file.value = '';
  };
  const srcRow = h('div', { class: 'row tight' });
  const refreshSource = () => {
    if (!doc.source) {
      thumb.hidden = true;
      srcRow.replaceChildren();
      return;
    }
    thumb.hidden = false;
    thumb.src = doc.showSource ? (doc.source.previewImg === doc.source.img ? doc.source.vis : doc.source.img).toDataURL('image/jpeg', 0.8) : doc.source.img.src;
    srcRow.replaceChildren(
      h('button', { class: 'btn small', onclick: () => { doc.showSource = !doc.showSource; doc.source.previewImg = doc.showSource ? doc.source.vis : doc.source.img; requestRender(); refreshSource(); } },
        doc.showSource ? '隐藏底图' : '在画布上显示主体'),
      h('button', { class: 'btn small', onclick: () => runStylize().catch(fail) }, '重新生成剪纸'),
    );
  };
  refreshSource();
  el.append(section('照片 → 剪纸', drop, file, thumb, srcRow,
    h('p', { class: 'hint' }, '上传后会自动用显著性分割网络抠出主体，再按「剪纸化」里的参数生成图案。')));

  // ---- 文字描述 ----
  const prompt = h('textarea', {
    placeholder: '例如：一只展翅的蝴蝶 / 一条锦鲤 / 一朵莲花',
    oninput: (e) => { p.text2img.prompt = e.target.value; },
  }, p.text2img.prompt);
  const candBox = h('div', { class: 'candidates' });
  const IDEAS = ['一只展翅的蝴蝶', '一条锦鲤', '一朵盛开的莲花', '一只可爱的熊猫', '一只昂首的公鸡', '一盏红灯笼', '一只老虎', '一只仙鹤', '一匹奔跑的马', '一只小兔子', '一朵牡丹花', '一只猫头鹰'];
  const idea = () => {
    const pick = IDEAS[Math.floor(Math.random() * IDEAS.length)];
    prompt.value = pick;
    p.text2img.prompt = pick;
  };
  const drawCands = () => {
    candBox.replaceChildren(...app.candidates.map((src, i) =>
      h('img', { src, class: i === app.selected ? 'on' : '', onclick: () => pick(i) })));
  };
  const pick = async (i) => {
    try {
      app.selected = i;
      drawCands();
      await prepareSource(app.candidates[i]);
    } catch (e) {
      fail(e);
    }
  };
  const generate = async () => {
    if (!p.text2img.prompt.trim()) {
      toast('请先输入文字描述', 'error');
      return;
    }
    try {
      const res = await withBusy('正在生成图像（首次加载模型需要十几秒）…', () => api.text2img({
        prompt: p.text2img.prompt, steps: p.text2img.steps, n: p.text2img.n,
        plain_background: p.text2img.plain_background, size: 512,
      }));
      app.candidates = res.images;
      candBox.scrollIntoView({ behavior: 'smooth', block: 'center' });
      await pick(0);
    } catch (e) {
      fail(e);
    }
  };
  drawCands();
  el.append(section('文字描述 → 剪纸',
    prompt,
    h('div', { class: 'row tight', style: { marginTop: '6px' } },
      h('button', { class: 'btn primary', style: { flex: '2' }, disabled: st.text2img === false, onclick: generate }, '生成图像'),
      h('button', { class: 'btn', style: { flex: '1' }, title: '随机换一个灵感', onclick: idea }, '随机灵感'),
      h('select', { style: { flex: '1', minWidth: '84px' }, onchange: (e) => { p.text2img.steps = Number(e.target.value); } },
        [[1, '1 步'], [2, '2 步'], [4, '4 步']].map(([v, l]) => h('option', { value: v, selected: p.text2img.steps === v }, l)))),
    checkField('提示词追加"纯白背景、单个主体、居中"，便于抠图', p.text2img.plain_background, (v) => { p.text2img.plain_background = v; }),
    candBox,
    h('p', { class: st.text2img === false ? 'hint warn' : 'hint' },
      st.text2img === false
        ? '文生图模型（SD-Turbo）尚未下载，见 README 的"模型下载"一节；也可以直接用下面的"文字剪纸"。'
        : '本地 SD-Turbo 文生图，生成 4 张候选图，点选任意一张即可替换。')));

  // ---- 文字剪纸 ----
  const tc = p.textcut;
  const fonts = (st.fonts || [{ key: 'mashanzheng', label: '马善政楷书', available: true }]).filter((f) => f.available);
  const runText = async () => {
    if (!tc.text.trim()) {
      toast('请输入文字', 'error');
      return;
    }
    try {
      const res = await withBusy('正在生成文字剪纸…', () => api.textcut({ ...tc, size: SIZE }));
      await setActiveMask(res.mask);
      activeLayer().name = `文字「${tc.text}」`;
      emit('layers');
      doc.symmetry.kind = 'none';
      emit('symmetry');
      requestRender();
      toast(`文字剪纸完成：加了 ${res.info.bridges} 条连接桥`, 'success');
    } catch (e) {
      fail(e);
    }
  };
  el.append(section('文字剪纸（把字直接做成剪纸）',
    textField('文字', tc.text, (v) => { tc.text = v; }, '囍 / 福 / 春 / 新年快乐'),
    selectField('字体', fonts.map((f) => [f.key, f.label]), tc.font_key, (v) => { tc.font_key = v; }),
    selectField('排版', [['auto', '自动'], ['horizontal', '横排'], ['vertical', '竖排'], ['grid', '方阵']], tc.layout, (v) => { tc.layout = v; }),
    selectField('外形', [['circle', '圆形'], ['diamond', '菱形'], ['square', '方形'], ['rounded', '圆角'], ['none', '无边框']], tc.frame, (v) => { tc.frame = v; }),
    h('div', { class: 'field wide' }, h('label', {}, '刻法'), chips([['positive', '阳刻（字是纸）'], ['negative', '阴刻（字是孔）']], tc.style, (v) => { tc.style = v; })),
    selectField('边框纹样', [['sawtooth', '锯齿纹'], ['petal', '花瓣纹'], ['dot', '圆点纹'], ['arc', '弧形缝'], ['none', '无']], tc.ornament, (v) => { tc.ornament = v; }),
    slider('边框宽度', { min: 0.06, max: 0.32, step: 0.01, value: tc.border, fmt: (v) => v.toFixed(2), onChange: (v) => { tc.border = v; } }).el,
    h('button', { class: 'btn primary block', onclick: runText }, '生成文字剪纸')));

  // ---- 程序生成 ----
  const rz = p.rosette;
  const presets = (st.rosette_presets || []).map((x) => [x.key, x.label]);
  const seedLabel = h('span', { class: 'val' }, String(rz.seed));
  const runRosette = async () => {
    try {
      if (rz.preset === 'snow') {
        const res = await withBusy('正在生成雪花…', () => api.snowflake({ size: SIZE, seed: rz.seed, arms: 6, levels: p.snow.levels, density: p.snow.density }));
        await setActiveMask(res.mask);
        doc.symmetry.kind = 'radial';
        doc.symmetry.folds = 6;
      } else {
        const res = await withBusy('正在生成团花…', () => api.rosette({
          size: SIZE, preset: rz.preset, folds: rz.folds, seed: rz.seed,
          center_text: rz.center_text.trim() || null, center_style: rz.center_style, center_radius: 0.15,
        }));
        await setActiveMask(res.mask);
        doc.symmetry.kind = 'dihedral';
        doc.symmetry.folds = res.folds;
      }
      activeLayer().name = rz.preset === 'snow' ? '雪花' : '团花';
      emit('layers');
      emit('symmetry');
      requestRender();
    } catch (e) {
      fail(e);
    }
  };
  el.append(section('程序生成（团花 / 窗花 / 雪花）',
    chips([...presets, ['random', '随机团花'], ['snow', '雪花']], rz.preset, (v) => { rz.preset = v; }),
    h('div', { class: 'field wide', style: { marginTop: '8px' } }, h('label', {}, '随机种子'),
      h('div', { class: 'row tight' },
        h('button', { class: 'btn small', onclick: () => { rz.seed = Math.floor(Math.random() * 1e6); seedLabel.textContent = String(rz.seed); runRosette(); } }, '换一个'),
        seedLabel)),
    textField('中心文字', rz.center_text, (v) => { rz.center_text = v; }, '可留空，如：福'),
    h('button', { class: 'btn primary block', onclick: runRosette }, '生成'),
    h('button', { class: 'btn block', style: { marginTop: '6px' }, onclick: () => {
      pushHistory();
      const c = activeLayer().mask.getContext('2d');
      c.clearRect(0, 0, SIZE, SIZE);
      markDirty();
      emit('edit');
      requestRender();
    } }, '清空当前图层')));

  return { el, refresh: refreshSource };
}

// ======================= 2 剪纸化 =======================
const MODE_OPTS = [
  ['positive', '阳刻'], ['negative', '阴刻'], ['carve', '线刻'], ['halftone', '半调'], ['lineart', '线描'], ['layers', '套色'],
];
const MODE_HINT = {
  positive: '主体本身就是纸，轮廓按"圆润度"磨圆。适合动物、人物、器物。',
  negative: '整张纸把主体镂空，主体是孔。',
  carve: '阳刻的基础上，沿主体内部的主要边缘刻出细线（DoG 线描），保留羽毛、叶脉等细节。',
  halftone: '用大小不一的孔表现明暗，孔越大越暗。类似报纸印刷的半调网屏。',
  lineart: '保留主体的轮廓线和内部线条，像白描一样；线条之间用连接桥相连。可以再选一个纸张外形加边框。',
  layers: '按颜色把图案拆成多层，叠起来有立体感；每一层都可以单独修改。',
};

function stylizePanel() {
  const p = app.params.stylize;
  const el = h('div', {}, h('h2', {}, '剪纸化：照片 → 可剪的图案'));
  if (!doc.source) {
    el.append(h('p', { class: 'hint warn' }, '这一步需要照片或文生图的结果。请先到「输入」里上传照片或生成图像。'),
      h('button', { class: 'btn', onclick: () => showStep('input') }, '去输入'));
    return { el };
  }
  const body = h('div');
  const rebuild = () => {
    body.replaceChildren();
    const m = p.mode;
    body.append(chips(MODE_OPTS, m, (v) => {
      const prev = p.mode;
      p.mode = v;
      if (v === 'lineart' && prev !== 'lineart') p.frame = 'none';
      rebuild();
    }), h('p', { class: 'hint' }, MODE_HINT[m]));
    if (['negative', 'halftone', 'lineart'].includes(m)) {
      body.append(selectField('纸张外形', [['circle', '圆形'], ['diamond', '菱形'], ['square', '方形'], ['rounded', '圆角'], ['full', '整幅']], p.frame, (v) => { p.frame = v; }));
    }
    if (['positive', 'carve', 'negative', 'layers'].includes(m)) {
      body.append(
        slider('圆润度', { min: 0, max: 12, step: 0.5, value: p.smooth, unit: 'px', onChange: (v) => { p.smooth = v; } }).el,
        slider('细节保留', { min: 0, max: 1, step: 0.05, value: p.detail, fmt: (v) => v.toFixed(2), onChange: (v) => { p.detail = v; } }).el,
        slider('保留细枝', { min: 0, max: 5, step: 0.5, value: p.keep_thin, unit: 'px', onChange: (v) => { p.keep_thin = v; } }).el,
      );
    }
    if (['carve', 'lineart'].includes(m)) {
      body.append(
        slider('线条密度', { min: 0, max: 1, step: 0.05, value: p.line_detail, fmt: (v) => v.toFixed(2), onChange: (v) => { p.line_detail = v; } }).el,
        slider('线宽', { min: 1, max: 8, step: 0.5, value: p.line_width, unit: 'px', onChange: (v) => { p.line_width = v; } }).el,
      );
    }
    if (m === 'carve') {
      body.append(slider('离边距离', { min: 2, max: 24, step: 1, value: p.margin, unit: 'px', onChange: (v) => { p.margin = v; } }).el);
    }
    if (m === 'halftone') {
      body.append(
        slider('孔距', { min: 6, max: 40, step: 1, value: p.cell, unit: 'px', onChange: (v) => { p.cell = v; } }).el,
        slider('网屏角度', { min: 0, max: 90, step: 5, value: p.angle, unit: '°', onChange: (v) => { p.angle = v; } }).el,
        selectField('孔形', [['circle', '圆点'], ['diamond', '菱形'], ['square', '方孔'], ['flower', '梅花'], ['heart', '心形'], ['star', '星形']], p.hole_shape, (v) => { p.hole_shape = v; }),
        slider('对比度', { min: 0.4, max: 3, step: 0.1, value: p.contrast, fmt: (v) => v.toFixed(1), onChange: (v) => { p.contrast = v; } }).el,
        slider('暗部偏移', { min: 0.4, max: 2.5, step: 0.1, value: p.gamma, fmt: (v) => v.toFixed(1), onChange: (v) => { p.gamma = v; } }).el,
        selectField('打孔范围', [['subject', '只打主体'], ['sheet', '整张纸']], p.region, (v) => { p.region = v; }),
        checkField('反转明暗（亮处孔大）', p.invert, (v) => { p.invert = v; }),
      );
    }
    if (m === 'layers') {
      body.append(
        slider('层数', { min: 2, max: 7, step: 1, value: p.n_layers, onChange: (v) => { p.n_layers = v; } }).el,
        selectField('配色', [['photo', '照片原色'], ['traditional', '传统色（红 / 金 / 墨）']], p.palette, (v) => { p.palette = v; }),
      );
    }
  };
  rebuild();
  el.append(body,
    h('button', { class: 'btn primary block', style: { marginTop: '10px' }, onclick: () => runStylize().catch(fail) }, '应用'),
    h('p', { class: 'hint' }, '想换一种主体？回「输入」重新上传；只想局部调整，用左边的剪刀笔、补纸笔直接改。'));
  return { el };
}

// ======================= 3 镂空 =======================
function hollowPanel() {
  const p = app.params.hollow;
  const el = h('div', {}, h('h2', {}, '镂空：在纸上刻出纹样'));
  const types = app.status?.motif_types || [];
  if (!types.length) {
    el.append(h('p', { class: 'hint warn' }, '镂空模块（papercut/motifs.py）不可用。'));
    return { el };
  }
  const info = () => types.find((t) => t.key === p.type) || types[0];
  const desc = h('p', { class: 'hint' });
  // 模块自带的默认值是按 420px 画布给的，这里换算到当前画布尺寸
  const k = SIZE / 420;
  const d0 = info().defaults || {};
  if (!p.spacing) p.spacing = Math.round((d0.spacing || 10) * k);
  if (!p.size) p.size = Math.round((d0.size || 10) * k);
  const sp = slider('间距', { min: 6, max: 160, step: 1, value: p.spacing, unit: 'px', onChange: (v) => { p.spacing = v; } });
  const sz = slider('大小', { min: 3, max: 160, step: 1, value: p.size, unit: 'px', onChange: (v) => { p.size = v; } });
  const grid = h('div', { class: 'motif-grid' });
  const drawGrid = () => {
    grid.replaceChildren(...types.map((t) => h('button', {
      class: `motif${t.key === p.type ? ' on' : ''}`, title: t.desc || '',
      onclick: () => {
        p.type = t.key;
        const d = t.defaults || {};
        p.spacing = Math.round((d.spacing || 10) * k);
        p.size = Math.round((d.size || 10) * k);
        sp.set(p.spacing);
        sz.set(p.size);
        drawGrid();
      },
    }, motifIcon(t.key), t.label || t.key)));
    desc.textContent = info().desc || '';
  };
  drawGrid();
  const run = async () => {
    const layer = activeLayer();
    if (!layer) return;
    const params = { ...p };
    delete params.scope;
    let region = null;
    if (p.scope === 'selection') {
      if (!doc.selection) {
        toast('请先用「套索」工具圈选一块区域', 'error');
        return;
      }
      region = maskToDataURL(doc.selection);
    }
    try {
      const res = await withBusy('正在镂空…', () => api.hollow(maskToDataURL(layer.mask), params, region));
      await setActiveMask(res.mask);
      requestRender();
      toast(`刻了 ${res.info.count} 个纹样` + (res.info.removed ? `，为保持纸张相连取消了 ${res.info.removed} 个` : ''), 'success', 3600);
    } catch (e) {
      fail(e);
    }
  };
  el.append(
    grid, desc,
    section('参数',
      sp.el, sz.el,
      slider('留边', { min: 0, max: 40, step: 1, value: p.margin, unit: 'px', onChange: (v) => { p.margin = v; } }).el,
      slider('细处保护', { min: 0.2, max: 1, step: 0.05, value: p.thickness_ratio, fmt: (v) => v.toFixed(2), onChange: (v) => { p.thickness_ratio = v; } }).el,
      slider('位置抖动', { min: 0, max: 1, step: 0.05, value: p.jitter, fmt: (v) => v.toFixed(2), onChange: (v) => { p.jitter = v; } }).el,
      selectField('朝向', [['gradient', '垂直于最近边缘'], ['tangent', '沿边缘'], ['fixed', '固定角度'], ['random', '随机']], p.angle_mode, (v) => { p.angle_mode = v; }),
      h('div', { class: 'field wide' }, h('label', {}, '范围'), chips([['all', '整幅'], ['selection', '仅选区']], p.scope, (v) => { p.scope = v; })),
      checkField('保持纸张连成一体（会取消会切断纸张的纹样）', p.keep_connected, (v) => { p.keep_connected = v; }),
      h('button', { class: 'btn primary block', onclick: run }, '生成镂空')),
    section('手动镂空',
      h('p', { class: 'hint' }, '选左边的「镂空笔」，沿拖动轨迹连续打出月牙、锯齿、水滴等形状；开启"对称绘制"可以一圈一圈地刻。'),
      h('button', { class: 'btn block', onclick: () => setTool('punch') }, '切换到镂空笔')),
  );
  return { el };
}

// ======================= 4 连接 =======================
function connectPanel() {
  const p = app.params.connect;
  const el = h('div', {}, h('h2', {}, '连接：让整张纸连成一体'));
  const stats = h('div', { class: 'stats' });
  const drawStats = () => {
    const s = doc.stats;
    if (!s) {
      stats.replaceChildren(h('p', { class: 'hint' }, '正在体检…'));
      return;
    }
    const stat = (label, value, cls = '') => h('div', { class: `stat ${cls}` }, h('span', {}, label), h('b', {}, value));
    stats.replaceChildren(
      stat('纸片数', s.pieces, s.pieces === 1 ? 'good' : 'bad'),
      stat('镂空数', s.holes),
      stat('薄弱处', s.weak_points, s.weak_points === 0 ? 'good' : ''),
      stat('最细处', s.min_thickness + 'px'),
    );
  };
  drawStats();
  const run = async () => {
    const layer = activeLayer();
    if (!layer) return;
    try {
      const res = await withBusy('正在自动连接…', () => api.connect(maskToDataURL(layer.mask), {
        width: p.width, max_len: p.max_len, min_island_area: p.min_island_area, strengthen: p.strengthen, fillet: p.fillet,
      }));
      await setActiveMask(res.mask);
      requestRender();
      const r = res.report;
      toast(r.bridges.length
        ? `加了 ${r.bridges.length} 条连接桥（总长 ${r.total_bridge_length}px），纸片 ${r.pieces_before} → ${r.pieces_after}`
        : (r.removed_dust ? `清理了 ${r.removed_dust} 个纸屑` : '本来就连成一体，无需加桥'), 'success', 3800);
    } catch (e) {
      fail(e);
    }
  };
  el.append(
    section('体检', stats,
      h('div', { class: 'row tight', style: { marginTop: '8px' } },
        h('button', { class: 'btn small', onclick: () => refreshStats() }, '刷新'),
        h('button', { class: 'btn small', onclick: () => { doc.showOverlay = !doc.showOverlay; requestRender(); } }, '显示 / 隐藏叠加')),
      h('p', { class: 'hint' }, '纸片数大于 1 说明有纸没连上；叠加图会用不同颜色标出离散的纸片，红色是容易被撕断的细颈。')),
    section('自动连接',
      slider('桥宽', { min: 2, max: 40, step: 1, value: p.width, unit: 'px', onChange: (v) => { p.width = v; toolState.bridgeWidth = v; } }).el,
      slider('最长桥', { min: 20, max: 600, step: 10, value: p.max_len, unit: 'px', onChange: (v) => { p.max_len = v; } }).el,
      slider('丢弃纸屑', { min: 0, max: 400, step: 10, value: p.min_island_area, unit: 'px²', onChange: (v) => { p.min_island_area = v; } }).el,
      slider('加固细颈', { min: 0, max: 16, step: 1, value: p.strengthen, unit: 'px', onChange: (v) => { p.strengthen = v; } }).el,
      checkField('接头处磨圆', p.fillet, (v) => { p.fillet = v; }),
      h('button', { class: 'btn primary block', onclick: run }, '自动连接'),
      h('p', { class: 'hint' }, '算法：按间距找出所有纸片两两之间的最近点，取最小生成树，用最短的总桥长把纸片连起来。')),
    section('手动搭桥',
      h('p', { class: 'hint' }, '选左边的「连接桥」工具，从一块纸拖到另一块纸，补一条纸带。'),
      h('button', { class: 'btn block', onclick: () => setTool('bridge') }, '切换到连接桥')),
  );
  return { el, refresh: drawStats };
}

// ======================= 5 对称 =======================
const SYM_OPTS = [
  ['none', '无'], ['mirror_x', '左右对折'], ['mirror_y', '上下对折'], ['quad', '四折'], ['radial', '旋转'], ['dihedral', '团花'],
];

export function setSymmetry(kind, folds) {
  doc.symmetry.kind = kind;
  if (folds) doc.symmetry.folds = folds;
  app.params.symmetry.kind = doc.symmetry.kind;
  app.params.symmetry.folds = doc.symmetry.folds;
  emit('symmetry');
}

function symmetryPanel() {
  const p = app.params.symmetry;
  const el = h('div', {}, h('h2', {}, '对称：折起来剪，展开就是图案'));
  const folds = slider('折数', { min: 2, max: 24, step: 1, value: p.folds, onChange: (v) => { p.folds = v; doc.symmetry.folds = v; emit('symmetry'); requestRender(); } });
  const body = h('div');
  const rebuild = () => {
    body.replaceChildren(
      chips(SYM_OPTS, p.kind, (v) => { p.kind = v; doc.symmetry.kind = v; emit('symmetry'); rebuild(); requestRender(); }),
    );
    if (p.kind === 'radial' || p.kind === 'dihedral') body.append(folds.el);
    body.append(
      h('p', { class: 'hint' },
        p.kind === 'none' ? '关闭对称。' :
        p.kind === 'mirror_x' ? '只保留左半边的图案，镜像到右边。' :
        p.kind === 'mirror_y' ? '只保留上半边的图案，镜像到下边。' :
        p.kind === 'quad' ? '只保留左上角，镜像到四个角。' :
        p.kind === 'radial' ? `只保留正上方 1/${p.folds} 扇区，绕中心旋转复制。` :
        `只保留正上方 1/${p.folds * 2} 的窄扇区，旋转 + 镜像，展开成团花。`),
    );
  };
  rebuild();
  const symmetrize = async () => {
    const layer = activeLayer();
    if (!layer || p.kind === 'none') {
      toast('请先选择一种对称方式', 'error');
      return;
    }
    try {
      const res = await withBusy('正在按对称展开…', () => api.symmetry(maskToDataURL(layer.mask), p.kind, p.folds, p.mode));
      await setActiveMask(res.mask);
      requestRender();
    } catch (e) {
      fail(e);
    }
  };
  el.append(
    body,
    h('div', { class: 'field wide' }, h('label', {}, '合成'), chips([['union', '并集（展开）'], ['intersect', '交集（对称核）']], p.mode, (v) => { p.mode = v; })),
    h('button', { class: 'btn primary block', onclick: symmetrize }, '把当前图层对称化'),
    section('对称绘制',
      checkField('开启：每一笔都同时画在所有对称位置', doc.symmetry.live, (v) => { doc.symmetry.live = v; emit('symmetry'); }),
      checkField('显示折痕线', doc.foldOverlay, (v) => { doc.foldOverlay = v; requestRender(); }),
      h('button', { class: 'btn block', onclick: () => {
        if (doc.symmetry.kind === 'none') {
          toast('请先选择一种对称方式', 'error');
          return;
        }
        doc.preview.unfold = { start: performance.now() / 1000, duration: 2.4, t: 0 };
        requestRender();
      } }, '播放展开动画')),
  );
  return { el, refresh: rebuild };
}
