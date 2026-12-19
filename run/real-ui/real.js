/* ===== 写实图生剪纸 · FLUX.2 klein 4B (dialog logic) ===== */
(() => {
  const $r = (id) => document.getElementById(id);
  const dlg = $r('realDialog'); if (!dlg) return;
  const refCanvas = document.createElement('canvas'); refCanvas.width = refCanvas.height = 1024;
  const rctx = refCanvas.getContext('2d', { willReadFrequently: true });
  let refImage = null, refName = '', refFileMeta = '', refURL = null;
  let modelReady = false, busy = false, timer = null, startedAt = 0;
  let results = [], activeIdx = 0;

  const keepTexts = [
    'Keep every subject, facial features, poses, object count, background landmarks and relative positions.',
    'Preserve identity, facial proportions, expression, hairstyle, clothing and pose.',
    'Preserve the animal species, expression, distinctive markings, silhouette and pose.',
    'Keep every object, including small objects, scale, overlap, perspective and spatial arrangement.'
  ];

  function showErr(msg) {
    const e = $r('realError');
    if (!msg) { e.hidden = true; e.textContent = ''; return; }
    e.hidden = false; e.textContent = msg;
  }

  async function checkModel() {
    const el = $r('realReady');
    try {
      const r = await fetch('/installed', { cache: 'no-store' });
      const data = await r.json();
      modelReady = !!(data && data.klein);
    } catch (e) { modelReady = false; }
    if (modelReady) { el.textContent = '模型已就位 · 约 5.3 GB'; el.className = 'ok'; }
    else { el.textContent = '未检测到完整模型权重'; el.className = 'bad'; }
    return modelReady;
  }

  function refreshPreview() {
    if (!refImage) return;
    const n = 768;
    const ratio = $r('realFit').value === 'contain' ? Math.min(n / refImage.width, n / refImage.height) : Math.max(n / refImage.width, n / refImage.height);
    const w = refImage.width * ratio, h = refImage.height * ratio;
    rctx.fillStyle = '#ffffff'; rctx.fillRect(0, 0, n, n);
    rctx.imageSmoothingEnabled = true; rctx.imageSmoothingQuality = 'high';
    rctx.drawImage(refImage, (n - w) / 2, (n - h) / 2, w, h);
    if ($r('realTone').checked) {
      const a = rctx.getImageData(0, 0, n, n), d = a.data;
      for (let i = 0; i < d.length; i += 4) {
        const t = Math.min(1, Math.max(0, ((0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) - 45) / 195));
        d[i] = 154 + 101 * t; d[i + 1] = 24 + 231 * t; d[i + 2] = 17 + 238 * t;
      }
      rctx.putImageData(a, 0, 0);
    }
    $r('realPrevImg').src = refCanvas.toDataURL('image/png');
    $r('realUpEmpty').hidden = true; $r('realUpPrev').hidden = false;
    $r('realSrcName').textContent = refName;
    const fit = $r('realFit').value === 'contain' ? '完整留白' : '居中铺满';
    const tone = $r('realTone').checked ? ' · 已预转红白' : '';
    $r('realSrcMeta').textContent = `${refImage.width}×${refImage.height} · ${fit}${tone}`;
  }

  function loadRefFile(file) {
    if (!file) return;
    if (!/^image\/(jpeg|jpg|png|webp)$/i.test(file.type)) { showErr('仅支持 JPEG / PNG / WebP 图片'); return; }
    if (file.size > 15 * 1024 * 1024) { showErr('图片过大（上限 15 MB），请压缩后重试'); return; }
    showErr('');
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      if (refURL) URL.revokeObjectURL(refURL);
      refURL = url; refImage = img; refName = file.name; refFileMeta = `${file.size >= 1048576 ? (file.size / 1048576).toFixed(1) + ' MB' : Math.max(1, Math.round(file.size / 1024)) + ' KB'}`;
      refreshPreview();
    };
    img.onerror = () => { URL.revokeObjectURL(url); showErr('参考图已损坏或格式不支持，请更换图片'); };
    img.src = url;
  }

  function packReference(size) {
    // Render the reference exactly as previewed at the requested square generation size.
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, size, size);
    const contain = $r('realFit').value === 'contain';
    const ratio = contain ? Math.min(size / refImage.width, size / refImage.height) : Math.max(size / refImage.width, size / refImage.height);
    const w = refImage.width * ratio, h = refImage.height * ratio;
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(refImage, (size - w) / 2, (size - h) / 2, w, h);
    if ($r('realTone').checked) {
      const a = ctx.getImageData(0, 0, size, size), d = a.data;
      for (let i = 0; i < d.length; i += 4) {
        const t = Math.min(1, Math.max(0, ((0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) - 45) / 195));
        d[i] = 154 + 101 * t; d[i + 1] = 24 + 231 * t; d[i + 2] = 17 + 238 * t;
      }
      ctx.putImageData(a, 0, 0);
    }
    return c.toDataURL('image/png');
  }

  function buildPrompt(desc) {
    const idx = Math.max(0, Math.min(3, $r('realPriority').selectedIndex));
    const style = $r('realStyle').value;
    return 'Restyle this reference as a single flat vermilion Chinese papercut on white. ' + keepTexts[idx] +
      ' Preserve the composition. Delicate connected paper bridges, crisp negative space, no shadows, no added text. ' +
      desc + '。' + style;
  }

  function updateTier() {
    const el = $r('realTier'); if (!el) return;
    const steps = Number($r('realSteps').value) || 12, power = Number($r('realPower').value) || 100;
    const eff = Math.min(steps, Math.floor(power / 100 * steps) + 1);
    el.innerHTML = `当前档位：<b>${power}%</b> · 采样 ${steps} 步 → 有效去噪 <b>${eff} / ${steps}</b> 步`;
  }

  function fmtSec(n) { return n.toFixed(1) + 's'; }
  function setBusy(b) {
    busy = b;
    const btn = $r('realGenerate');
    btn.disabled = b;
    btn.textContent = b ? '写实重绘中…' : '✦　写实重绘';
    $r('realProgress').hidden = !b;
    if (b) {
      startedAt = performance.now(); $r('realBarFill').style.width = '8%';
      clearInterval(timer);
      timer = setInterval(() => {
        const s = (performance.now() - startedAt) / 1000;
        $r('realTimer').textContent = fmtSec(s);
        if (!busy) clearInterval(timer);
      }, 100);
    } else { clearInterval(timer); timer = null; }
  }

  function showActive() {
    if (!results.length) return;
    const r = results[activeIdx];
    $r('realImg').src = r.src;
    $r('realEmpty').hidden = true; $r('realResult').hidden = false;
    const items = $r('realVariants');
    items.hidden = results.length <= 1;
    items.replaceChildren();
    if (results.length > 1) {
      results.forEach((it, i) => {
        const b = document.createElement('button'); b.type = 'button'; if (i === activeIdx) b.className = 'active';
        const im = document.createElement('img'); im.src = it.src; im.alt = '方案 ' + (i + 1);
        const sp = document.createElement('span'); sp.textContent = '种子 ' + it.seed;
        b.append(im, sp); b.onclick = () => { activeIdx = i; showActive(); };
        items.append(b);
      });
    }
    const size = $r('realSize').value, power = $r('realPower').value, stepsUsed = r.steps || Number($r('realSteps').value) || 12;
    $r('realMeta').textContent = `FLUX.2 klein 4B · ${stepsUsed} 步 · ${size}×${size} · 重绘强度 ${power}% · 种子 ${r.seed}` + (r.elapsed ? ` · 用时 ${r.elapsed}s` : '') + ' · 已对齐默认纸红 #c9271c';
  }

  async function generate() {
    if (busy) return;
    showErr('');
    if (!refImage) { showErr('请先上传一张参考照片'); return; }
    if (!modelReady) { const ok = await checkModel(); if (!ok) { showErr('本地 FLUX.2 klein 4B 模型文件缺失或不完整，请检查 run/models 下的三个权重文件'); return; } }
    const desc = $r('realDesc').value.trim();
    if (!desc) { showErr('请先写下想保留或强调的内容'); return; }
    let seed = Math.floor(Math.random() * 2147483647);
    const rawSeed = $r('realSeed').value.trim();
    if (rawSeed !== '') {
      const sv = Number(rawSeed);
      if (!Number.isInteger(sv) || sv < 0 || sv > 2147483647) { showErr('随机种子需为 0–2147483647 的整数'); return; }
      seed = sv;
    }
    const size = Number($r('realSize').value), power = Number($r('realPower').value) / 100;
    const count = Number($r('realBatch').value);
    const prompt = buildPrompt(desc);
    results = []; activeIdx = 0; $r('realResult').hidden = true; $r('realEmpty').hidden = false; $r('realVariants').replaceChildren();
    setBusy(true);
    try {
      for (let k = 0; k < count; k++) {
        $r('realStage').textContent = count > 1 ? `正在生成第 ${k + 1}/${count} 张 · FLUX.2 klein 4B` : '正在生成 · FLUX.2 klein 4B';
        $r('realBarFill').style.width = Math.round(8 + 78 * (k / count)) + '%';
        const body = { image: packReference(size), prompt, strength: power, steps: Number($r('realSteps').value) || 12, size, seed: (seed + k) % 2147483648, low: $r('realLow').checked };
        const resp = await fetch('/realpaper', { method: 'POST', headers: { 'X-Local': 'LOCAL_TOKEN', 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
        let data = null; try { data = await resp.json(); } catch (e) {}
        if (!resp.ok || !data || !data.ok) throw new Error((data && data.error) || ('服务返回错误（HTTP ' + resp.status + '）'));
        results.push({ src: data.image, seed: data.seed, elapsed: data.elapsed, steps: data.steps || body.steps });
        activeIdx = k;
        showActive();
        $r('realStage').textContent = `已完成 ${k + 1}/${count} 张`;
        $r('realBarFill').style.width = Math.round(8 + 78 * ((k + 1) / count)) + '%';
      }
      $r('realBarFill').style.width = '100%';
      $r('realStage').textContent = count > 1 ? '全部生成完成 · 点击缩略图对比' : '生成完成';
    } catch (e) {
      showErr('生成未完成：' + (e && e.message ? e.message : '请保持启动窗口打开并重试'));
      if (!results.length) { $r('realEmpty').hidden = false; $r('realResult').hidden = true; }
    } finally {
      setBusy(false);
    }
  }

  function openReal() { showErr(''); if (typeof window.__demo !== 'undefined' && window.__demo && window.__demo.imageZoom) window.__demo.imageZoom(1); dlg.showModal(); checkModel(); }
  function closeReal() { if (dlg.open) dlg.close(); }
  $r('realClose').onclick = closeReal;
  dlg.addEventListener('click', (e) => { if (e.target === dlg) closeReal(); });
  document.querySelectorAll('#realEntry, .realOpen').forEach(b => b.addEventListener('click', openReal));

  const drop = $r('realDrop'), file = $r('realFile');
  drop.addEventListener('click', (e) => { if (e.target && e.target.id === 'realChangeFile') return; file.click(); });
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } });
  file.addEventListener('change', () => { if (file.files && file.files[0]) loadRefFile(file.files[0]); file.value = ''; });
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('drag'); }));
  drop.addEventListener('drop', e => { const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; if (f) loadRefFile(f); });
  $r('realChangeFile').addEventListener('click', (e) => { e.stopPropagation(); file.click(); });
  $r('realFit').addEventListener('change', refreshPreview);
  $r('realTone').addEventListener('change', refreshPreview);
  $r('realPower').addEventListener('input', () => { $r('realPowerV').textContent = $r('realPower').value + '%'; updateTier(); });
  $r('realSteps').addEventListener('change', updateTier);
  updateTier();
  $r('realGenerate').addEventListener('click', generate);

  $r('realLoad').addEventListener('click', () => {
    if (!results.length) return;
    const src = results[activeIdx].src;
    if (typeof loadPic !== 'function') { showErr('当前页面版本不支持载入画布'); return; }
    if (typeof editable === 'function' && !editable()) return;
    loadPic(src, () => {
      try {
        if (typeof color !== 'undefined') color = '#c9271c';
        if (typeof panels === 'function') panels();
        if (typeof draw === 'function') draw();
        if (typeof schedule === 'function') schedule();
      } catch (e) {}
    });
    closeReal();
    if (typeof notice === 'function') notice('写实剪纸已载入画布 · 可撤销或继续精修');
  });

  $r('realDownload').addEventListener('click', () => {
    if (!results.length) return;
    const r = results[activeIdx];
    const a = document.createElement('a');
    a.href = r.src; a.download = `纸上生花-写实剪纸-${r.seed}.png`;
    document.body.appendChild(a); a.click(); a.remove();
    if (typeof notice === 'function') notice('已导出写实剪纸 PNG');
  });

  // lightbox for the photorealistic result
  $r('realPreview').addEventListener('click', () => {
    if (!results.length) return;
    $r('realLightboxImg').src = results[activeIdx].src; $r('realLightbox').hidden = false;
  });
  $r('realLightbox').addEventListener('click', () => { $r('realLightbox').hidden = true; });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !$r('realLightbox').hidden) { e.stopPropagation(); $r('realLightbox').hidden = true; }
  }, true);

  // expose a small hook for automated verification
  window.__realPapercut = { open: openReal, hasResult: () => results.length > 0, checkModel };
})();
