// 右侧步骤面板：图层 / 预览 / 导出，以及"算法说明"弹窗。

import { doc, activeLayer, pushHistory, emit, markDirty, newLayer, addLayer, removeLayer, moveLayer, mergeDown, duplicateLayer, SIZE } from './doc.js';
import { h, toast, withBusy, createCanvas } from './util.js';
import { requestRender } from './render.js';
import { app, slider, selectField, textField, checkField, chips, section } from './core.js';
import { exportPng, exportPoster, exportSvg, saveProject, loadProject } from './export.js';

const SWATCHES = ['#C8102E', '#8E0E1A', '#E8B04A', '#2B2B2B', '#2E6E6E', '#F2C6C0', '#F6E7C1', '#FFFFFF'];

// ======================= 6 图层 =======================
/** 对当前图层做一次几何变换（缩放 / 旋转 / 翻转 / 居中），可撤销。 */
function transformActive(apply) {
  const layer = activeLayer();
  if (!layer) return;
  pushHistory();
  const tmp = createCanvas(SIZE);
  const c = tmp.getContext('2d');
  c.translate(SIZE / 2, SIZE / 2);
  apply(c, layer.mask);
  c.translate(-SIZE / 2, -SIZE / 2);
  c.drawImage(layer.mask, 0, 0);
  const ctx = layer.mask.getContext('2d');
  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.drawImage(tmp, 0, 0);
  markDirty(layer);
  emit('edit');
  requestRender();
}

function centerOnCanvas(c, mask) {
  const d = mask.getContext('2d').getImageData(0, 0, SIZE, SIZE).data;
  let x0 = SIZE, y0 = SIZE, x1 = -1, y1 = -1;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (d[(y * SIZE + x) * 4 + 3] > 127) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return;
  c.translate((SIZE - 1) / 2 - (x0 + x1) / 2, (SIZE - 1) / 2 - (y0 + y1) / 2);
}

export function layersPanel() {
  const el = h('div', {}, h('h2', {}, '图层：套色与叠放'));
  const list = h('div', { class: 'layers' });
  const draw = () => {
    list.replaceChildren(...doc.layers.map((layer, i) => {
      const acts = h('div', { class: 'acts' },
        h('button', { title: layer.visible ? '隐藏' : '显示', onclick: (e) => { e.stopPropagation(); layer.visible = !layer.visible; emit('layers'); requestRender(); } }, layer.visible ? '👁' : '🚫'),
        h('button', { title: '上移', onclick: (e) => { e.stopPropagation(); moveLayer(i, 1); requestRender(); } }, '↑'),
        h('button', { title: '下移', onclick: (e) => { e.stopPropagation(); moveLayer(i, -1); requestRender(); } }, '↓'),
        h('button', { title: '删除', onclick: (e) => {
          e.stopPropagation();
          if (!removeLayer(i)) toast('至少要保留一个图层', 'error');
          requestRender();
        } }, '✕'));
      return h('div', {
        class: `layer${i === doc.active ? ' on' : ''}${layer.visible ? '' : ' hidden-layer'}`,
        onclick: () => { doc.active = i; emit('layers'); requestRender(); },
      },
      h('input', { type: 'color', value: layer.color, title: '纸张颜色', onclick: (e) => e.stopPropagation(),
        oninput: (e) => { layer.color = e.target.value; layer.dirty = true; requestRender(); } }),
      h('input', { class: 'name', type: 'text', value: layer.name, onclick: (e) => e.stopPropagation(),
        onchange: (e) => { layer.name = e.target.value; } }),
      acts);
    }).reverse());
  };
  draw();
  const add = () => {
    pushHistory();
    addLayer(newLayer(`图层 ${doc.layers.length + 1}`, '#E8B04A'));
    requestRender();
  };
  el.append(
    list,
    h('div', { class: 'row tight', style: { marginTop: '10px' } },
      h('button', { class: 'btn small', onclick: add }, '新建图层'),
      h('button', { class: 'btn small', onclick: () => { if (doc.layers.length >= 8) toast('最多 8 层', 'error'); else { duplicateLayer(doc.active); requestRender(); } } }, '复制'),
      h('button', { class: 'btn small', onclick: () => { if (!mergeDown(doc.active)) toast('已经是最底层了', 'error'); requestRender(); } }, '向下合并')),
    section('变换当前图层',
      h('div', { class: 'row tight' },
        h('button', { class: 'btn small', onclick: () => transformActive((c) => c.scale(1.1, 1.1)) }, '放大'),
        h('button', { class: 'btn small', onclick: () => transformActive((c) => c.scale(0.9, 0.9)) }, '缩小'),
        h('button', { class: 'btn small', onclick: () => transformActive((c) => c.rotate(-Math.PI / 12)) }, '左转 15°'),
        h('button', { class: 'btn small', onclick: () => transformActive((c) => c.rotate(Math.PI / 12)) }, '右转 15°')),
      h('div', { class: 'row tight', style: { marginTop: '6px' } },
        h('button', { class: 'btn small', onclick: () => transformActive((c) => c.scale(-1, 1)) }, '水平翻转'),
        h('button', { class: 'btn small', onclick: () => transformActive((c) => c.scale(1, -1)) }, '垂直翻转'),
        h('button', { class: 'btn small', onclick: () => transformActive(centerOnCanvas) }, '居中'))),
    section('当前图层颜色',
      h('div', { class: 'swatches' }, SWATCHES.map((c) => h('button', {
        class: 'swatch', style: { background: c }, title: c,
        onclick: () => { const l = activeLayer(); l.color = c; l.dirty = true; emit('layers'); requestRender(); },
      }))),
      slider('不透明度', { min: 0.1, max: 1, step: 0.05, value: activeLayer()?.opacity ?? 1, fmt: (v) => v.toFixed(2), onChange: (v) => { const l = activeLayer(); if (l) { l.opacity = v; requestRender(); } } }).el),
    h('p', { class: 'hint' }, '画笔、镂空、连接都只作用在当前图层（红框标出的那一层）。多层叠加时打开「预览」里的"视差"可以看到立体感。'),
  );
  return { el, refresh: draw };
}

// ======================= 7 预览 =======================
const EFFECTS = [
  ['paper', '纸张'], ['window', '窗花'], ['lantern', '走马灯'], ['light', '光影'], ['frame', '装裱'],
];
const EFFECT_DESC = {
  paper: '在深色工作台上显示带纹理和投影的纸张，多层时自动叠出层次。',
  window: '把剪纸贴到木格窗上，窗外是逆光的雪景。',
  lantern: '把图案卷到圆柱形灯笼上缓缓转动，孔洞里透出灯光。',
  light: '关灯后把剪纸举在灯前：纸挡住光，镂空处投下暖色的光斑。',
  frame: '装裱进画框，挂在墙上。',
};

export function previewPanel() {
  const el = h('div', {}, h('h2', {}, '预览：看看剪出来是什么样'));
  const desc = h('p', { class: 'hint' }, EFFECT_DESC[doc.preview.mode]);
  el.append(
    section('场景',
      chips(EFFECTS, doc.preview.mode, (v) => {
        doc.preview.mode = v;
        desc.textContent = EFFECT_DESC[v];
        requestRender();
      }),
      desc,
      checkField('多层视差（移动鼠标看层次，仅"纸张"场景）', doc.preview.parallax, (v) => { doc.preview.parallax = v; requestRender(); })),
    section('折叠展开',
      h('p', { class: 'hint' }, '在「对称」里选好对称方式后，可以播放把折好的纸一层层展开的动画。'),
      h('button', { class: 'btn block', onclick: () => {
        if (doc.symmetry.kind === 'none') { toast('请先在「对称」里选一种对称方式', 'error'); return; }
        doc.preview.mode = 'paper';
        doc.preview.unfold = { start: performance.now() / 1000, duration: 2.4, t: 0 };
        requestRender();
      } }, '播放展开动画')),
  );
  return { el };
}

// ======================= 8 导出 =======================
export function exportPanel() {
  const p = app.params.export;
  const el = h('div', {}, h('h2', {}, '导出：把作品带走'));
  const report = h('div');
  const doSvg = async () => {
    try {
      const res = await withBusy('正在生成矢量文件…', () => exportSvg({
        size_mm: p.size_mm, fold_kind: doc.symmetry.kind === 'none' ? 'none' : doc.symmetry.kind, fold_folds: doc.symmetry.folds,
      }));
      report.replaceChildren(
        h('table', { class: 'report' },
          h('tr', {}, h('th', {}, '图层'), h('th', {}, '轮廓'), h('th', {}, '镂空'), h('th', {}, '剪裁长度')),
          ...res.stats.map((s) => h('tr', {}, h('td', {}, s.name), h('td', {}, s.contours), h('td', {}, s.holes), h('td', {}, `${s.cut_length_mm} mm`)))),
        h('p', { class: 'hint' }, 'SVG 里每层一条路径（实线为剪切线，虚线为折痕），可直接导入刻字机或激光切割软件。'),
      );
      toast('SVG 已导出', 'success');
    } catch (e) {
      toast(e.message || String(e), 'error', 5000);
    }
  };
  const file = h('input', { type: 'file', accept: '.json,application/json', hidden: true });
  file.onchange = async () => {
    if (!file.files[0]) return;
    try {
      await loadProject(file.files[0]);
      requestRender();
    } catch (e) {
      toast(e.message || String(e), 'error', 5000);
    }
    file.value = '';
  };
  el.append(
    textField('作品名称', doc.title, (v) => { doc.title = v; p.title = v; }),
    section('矢量 SVG（刻字机 / 激光切割）',
      slider('成品尺寸', { min: 30, max: 600, step: 5, value: p.size_mm, unit: 'mm', onChange: (v) => { p.size_mm = v; } }).el,
      h('p', { class: 'hint' }, `折痕：${doc.symmetry.kind === 'none' ? '无（可在「对称」里设置）' : '按当前对称方式标注'}`),
      h('button', { class: 'btn primary block', onclick: doSvg }, '导出 SVG'),
      report),
    section('位图 PNG',
      selectField('分辨率', [[1, '1024 px'], [2, '2048 px'], [3, '3072 px'], [4, '4096 px']], p.png_scale, (v) => { p.png_scale = Number(v); }),
      h('div', { class: 'row tight' },
        h('button', { class: 'btn', onclick: () => exportPng(p.png_scale, false) }, '透明底'),
        h('button', { class: 'btn', onclick: () => exportPng(p.png_scale, true) }, '带投影'))),
    section('作品卡',
      h('p', { class: 'hint' }, '把作品装裱成一张带统计信息（纸片数、镂空数、剪裁长度）的海报。'),
      h('button', { class: 'btn block', onclick: () => withBusy('正在生成作品卡…', () => exportPoster(p.size_mm)).catch((e) => toast(e.message, 'error')) }, '导出作品卡')),
    section('工程文件',
      h('div', { class: 'row tight' },
        h('button', { class: 'btn', onclick: saveProject }, '保存工程'),
        h('button', { class: 'btn', onclick: () => file.click() }, '载入工程')),
      file,
      h('p', { class: 'hint' }, '工程文件保存全部图层、颜色与对称设置，可以随时接着改。')),
  );
  return { el };
}

// ======================= 算法说明 =======================
export function helpModal() {
  const body = h('div', { html: `
    <h2>算法说明</h2>
    <p>这个工具把"照片 / 文字 → 剪纸图案 → 手工修整 → 导出"串成一条流水线。下面是每一步背后的算法，括号里是代码位置。</p>
    <h3>1. 显著性分割（自己训练的深度学习模型）</h3>
    <ul>
      <li>手写的 <b>ResUNet</b>：手写残差块编码器 + 注意力门解码器，在 DUTS-TR（1 万多张图）上训练，DUTS-TE 上评测（<code>papercut/models/unet.py</code>、<code>train/</code>）。</li>
      <li>推理时用<b>手写引导滤波</b>（He 等）把低分辨率的分割结果贴合到原图边缘。</li>
    </ul>
    <h3>2. 文字描述 → 图像</h3>
    <ul>
      <li>本地运行预训练的 <b>SD-Turbo</b>（一步蒸馏的 Stable Diffusion），生成 512–768 px 的图，再交给上面的分割网络抠图。</li>
      <li>不想用文生图时，可以直接用「文字剪纸」：把文字排成图案，字体缺"囍"字形时用两个"喜"拼出来。</li>
    </ul>
    <h3>3. 剪纸风格化</h3>
    <ul>
      <li><b>距离场平滑</b>：对有符号距离场做高斯平滑再取阈值，轮廓的尖角被磨圆，细节多少由 σ 控制（<code>papercut/sdf.py</code>）。</li>
      <li><b>线条</b>：模糊后做 Canny 边缘检测（滞回阈值，线条连续），再细化到 1 像素并加粗，用于线刻和线描。</li>
      <li><b>半调镂空</b>：旋转网格上按暗度决定孔的大小，孔之间始终留纸。</li>
      <li><b>套色分层</b>：手写 k-means 对 Lab 颜色聚类，拆成多层。</li>
    </ul>
    <h3>4. 镂空纹样合成</h3>
    <ul>
      <li>锯齿纹、月牙纹、圆点、水滴、涡旋、水波、网格、冰裂等传统纹样，由形状的距离场和骨架驱动摆放（Poisson-disk 采样、沿轮廓等距采样）。</li>
      <li>每个纹样都受"留边"和"细处保护"约束；会切断纸张的纹样会被自动取消。</li>
    </ul>
    <h3>5. 连接部分（剪纸独有的约束）</h3>
    <ul>
      <li>用距离变换求出每块纸片的 Voronoi 划分，边界上的像素对给出候选桥；按间距排序后用 <b>Kruskal 最小生成树</b>取最短总桥长（<code>papercut/connectivity.py</code>）。</li>
      <li>沿骨架找"细颈"并加粗，防止一拿就断。</li>
    </ul>
    <h3>6. 折叠对称与团花</h3>
    <ul>
      <li>对折 / 四折 / 旋转 / 团花：把基本域内的图案按对称群展开（<code>papercut/symmetry.py</code>）。</li>
      <li>团花直接在极坐标里用周期偶函数描述每一圈纹样，天然满足对称。</li>
    </ul>
    <h3>7. 矢量化与导出</h3>
    <ul>
      <li>手写 <b>marching squares</b> 亚像素轮廓追踪 → Douglas–Peucker 简化 → <b>Schneider 贝塞尔拟合</b>，导出 SVG（<code>papercut/vectorize.py</code>）。</li>
    </ul>
    <h3>快捷键</h3>
    <p><code>Ctrl/Cmd + Z</code> 撤销　<code>Ctrl/Cmd + Shift + Z</code> 重做　<code>[</code> <code>]</code> 调笔刷大小　<code>空格 + 拖动</code> 平移　<code>滚轮</code> 缩放　<code>Esc</code> 取消选区</p>
  ` });
  const modal = document.getElementById('modal');
  document.getElementById('modal-body').replaceChildren(body);
  modal.hidden = false;
}
