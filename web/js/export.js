// 导出：PNG、作品卡、SVG、工程文件。

import { doc, SIZE, emit } from './doc.js';
import { createCanvas, download, maskToDataURL, dataURLToMaskCanvas, toast } from './util.js';
import { composeLayer } from './render.js';
import { api } from './api.js';

const title = () => (doc.title || '剪纸作品').trim() || '剪纸作品';

export function exportPng(scale = 2, withShadow = false) {
  const c = createCanvas(SIZE * scale, SIZE * scale);
  const ctx = c.getContext('2d');
  ctx.scale(scale, scale);
  for (const layer of doc.layers) {
    if (!layer.visible) continue;
    ctx.save();
    ctx.globalAlpha = layer.opacity;
    if (withShadow) {
      ctx.shadowColor = 'rgba(30,10,5,0.45)';
      ctx.shadowBlur = 9 * scale;
      ctx.shadowOffsetX = 2 * scale;
      ctx.shadowOffsetY = 4 * scale;
    }
    ctx.drawImage(composeLayer(layer), 0, 0, SIZE, SIZE);
    ctx.restore();
  }
  c.toBlob((blob) => download(blob, `${title()}${withShadow ? '_带投影' : ''}.png`), 'image/png');
}

/** 作品卡：把图案装裱成一张带统计信息的海报。 */
export async function exportPoster(sizeMm = 150) {
  const W = 1200, H = 1600;
  const c = createCanvas(W, H);
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#f6efe1';
  ctx.fillRect(0, 0, W, H);
  for (let i = 0; i < 9000; i++) {
    ctx.fillStyle = `rgba(${Math.random() < 0.5 ? '120,90,50' : '255,255,255'},${Math.random() * 0.06})`;
    ctx.fillRect(Math.random() * W, Math.random() * H, 1 + Math.random() * 3, 1);
  }
  const vg = ctx.createRadialGradient(W / 2, H * 0.45, 200, W / 2, H / 2, H * 0.8);
  vg.addColorStop(0, 'rgba(255,255,255,0.35)');
  vg.addColorStop(1, 'rgba(120,90,50,0.18)');
  ctx.fillStyle = vg;
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = '#2a2420';
  ctx.textAlign = 'center';
  ctx.font = '700 76px "Songti SC", "STSong", "Noto Serif CJK SC", serif';
  ctx.fillText(title(), W / 2, 150);
  ctx.fillStyle = '#8a7f74';
  ctx.font = '28px -apple-system, "PingFang SC", sans-serif';
  ctx.fillText('剪纸工坊 · 交互式剪纸设计', W / 2, 200);

  const s = 900;
  const x0 = (W - s) / 2, y0 = 280;
  ctx.save();
  ctx.shadowColor = 'rgba(60,30,10,0.35)';
  ctx.shadowBlur = 40;
  ctx.shadowOffsetY = 18;
  ctx.fillStyle = '#fdf9f0';
  ctx.fillRect(x0, y0, s, s);
  ctx.restore();
  ctx.strokeStyle = '#c9a227';
  ctx.lineWidth = 2;
  ctx.strokeRect(x0 + 18, y0 + 18, s - 36, s - 36);
  ctx.save();
  ctx.shadowColor = 'rgba(40,10,5,0.4)';
  ctx.shadowBlur = 16;
  ctx.shadowOffsetX = 4;
  ctx.shadowOffsetY = 8;
  for (const layer of doc.layers) {
    if (!layer.visible) continue;
    ctx.globalAlpha = layer.opacity;
    ctx.drawImage(composeLayer(layer), x0 + 40, y0 + 40, s - 80, s - 80);
  }
  ctx.restore();

  let cutMm = null;
  try {
    const union = createCanvas(SIZE);
    const uc = union.getContext('2d');
    for (const layer of doc.layers) if (layer.visible) uc.drawImage(layer.mask, 0, 0);
    const res = await api.vectorize(maskToDataURL(union), 0.8, 1);
    cutMm = (res.cut_length * sizeMm) / SIZE;
  } catch (e) {
    console.warn(e);
  }
  const st = doc.stats || {};
  const items = [
    ['纸片', st.pieces != null ? `${st.pieces} 片` : '—'],
    ['镂空', st.holes != null ? `${st.holes} 处` : '—'],
    ['剪裁长度', cutMm != null ? `${cutMm.toFixed(0)} mm` : '—'],
    ['尺寸', `${sizeMm} × ${sizeMm} mm`],
  ];
  ctx.textAlign = 'left';
  items.forEach(([k, v], i) => {
    const x = x0 + 20 + i * 225;
    ctx.fillStyle = '#8a7f74';
    ctx.font = '24px -apple-system, "PingFang SC", sans-serif';
    ctx.fillText(k, x, y0 + s + 78);
    ctx.fillStyle = '#2a2420';
    ctx.font = '700 40px "Songti SC", "STSong", serif';
    ctx.fillText(v, x, y0 + s + 128);
  });
  ctx.fillStyle = '#8a7f74';
  ctx.font = '24px -apple-system, "PingFang SC", sans-serif';
  const sym = { none: '无对称', mirror_x: '左右对折', mirror_y: '上下对折', quad: '四折', radial: `旋转 ${doc.symmetry.folds} 折`, dihedral: `团花 ${doc.symmetry.folds} 折` }[doc.symmetry.kind];
  ctx.fillText(`对称方式：${sym}　　生成日期：${new Date().toLocaleDateString('zh-CN')}`, x0 + 20, y0 + s + 190);
  ctx.fillStyle = '#c8102e';
  ctx.fillRect(x0 + s - 110, y0 + s + 70, 110, 110);
  ctx.fillStyle = '#fff7e8';
  ctx.textAlign = 'center';
  ctx.font = '700 40px "Songti SC", "STSong", serif';
  ctx.fillText('剪纸', x0 + s - 55, y0 + s + 118);
  ctx.fillText('工坊', x0 + s - 55, y0 + s + 162);
  c.toBlob((blob) => download(blob, `${title()}_作品卡.png`), 'image/png');
}

export async function exportSvg(opts) {
  const layers = doc.layers.map((l) => ({
    mask: maskToDataURL(l.mask), color: l.color, name: l.name, visible: l.visible,
  }));
  const res = await api.exportSvg({
    layers, title: title(), size_mm: opts.size_mm, fold_kind: opts.fold_kind, fold_folds: opts.fold_folds,
    max_error: 0.6, upscale: 2,
  });
  download(res.svg, `${title()}.svg`, 'image/svg+xml');
  return res;
}

export function saveProject() {
  const data = {
    app: 'papercut-studio', version: 1, size: SIZE, title: doc.title,
    symmetry: doc.symmetry,
    source: doc.source ? { image: doc.source.image, saliency: doc.source.saliency } : null,
    layers: doc.layers.map((l) => ({
      name: l.name, color: l.color, visible: l.visible, opacity: l.opacity, mask: maskToDataURL(l.mask),
    })),
  };
  download(JSON.stringify(data), `${title()}.papercut.json`, 'application/json');
}

export async function loadProject(file) {
  const data = JSON.parse(await file.text());
  if (!data.layers || !data.layers.length) throw new Error('不是有效的工程文件');
  const { newLayer } = await import('./doc.js');
  const layers = [];
  for (const l of data.layers) {
    const layer = newLayer(l.name, l.color);
    layer.visible = l.visible !== false;
    layer.opacity = l.opacity ?? 1;
    layer.mask.getContext('2d').drawImage(await dataURLToMaskCanvas(l.mask, SIZE), 0, 0);
    layers.push(layer);
  }
  doc.layers = layers;
  doc.active = layers.length - 1;
  doc.title = data.title || '剪纸作品';
  if (data.symmetry) Object.assign(doc.symmetry, data.symmetry);
  doc.source = null;
  emit('layers');
  emit('symmetry');
  toast(`已载入工程：${layers.length} 个图层`, 'success');
}
