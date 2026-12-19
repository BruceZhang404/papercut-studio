/* ===== AI 图生剪纸 · 深度学习 (dialog logic) ===== */
(function () {
  const A = (id) => document.getElementById(id);
  const dialog = A('aiDialog');
  if (!dialog) return;
  let srcDataUrl = null;
  let busy = false;
  let result = null;
  let currentKey = 'final';
  let compareOn = false;
  let tickHandle = null;
  let progressStart = 0;

  const CAPTIONS = {
    original: '原图',
    subject: '主体',
    art: 'AI 艺术稿',
    binary: '二值化',
    topology: '可剪性修复',
    final: '最终成品',
    traditional: '传统模式'
  };

  function showError(msg) {
    const el = A('aiError');
    el.textContent = msg || '操作失败，请重试';
    el.hidden = false;
  }
  function hideError() {
    const el = A('aiError');
    el.hidden = true;
    el.textContent = '';
  }

  function openDialog() {
    hideError();
    if (!dialog.open) {
      dialog.showModal();
      const target = srcDataUrl ? A('aiGenerate') : A('aiDrop');
      setTimeout(() => { try { target.focus(); } catch (e) {} }, 60);
    }
  }
  function closeDialog() {
    A('aiLightbox').hidden = true;
    if (dialog.open) dialog.close();
  }
  document.querySelectorAll('.aiOpen, #aiEntry').forEach((b) => b.addEventListener('click', openDialog));
  A('aiClose').addEventListener('click', closeDialog);
  dialog.addEventListener('click', (e) => { if (e.target === dialog) closeDialog(); });
  dialog.addEventListener('close', () => { A('aiLightbox').hidden = true; });

  // ---- sliders
  A('aiDeco').addEventListener('input', (e) => { A('aiDecoV').textContent = e.target.value + '%'; });
  A('aiStrength').addEventListener('input', (e) => { A('aiStrengthV').textContent = (+e.target.value).toFixed(2); });
  A('aiBridge').addEventListener('input', (e) => { A('aiBridgeV').textContent = (+e.target.value).toFixed(2); });

  // ---- upload / drag & drop
  const drop = A('aiDrop');
  const fileInput = A('aiFile');
  function acceptFile(file) {
    if (!file) return;
    if (!/^image\/(jpeg|png|webp)$/i.test(file.type || '')) { showError('仅支持 JPEG / PNG / WebP 格式的照片'); return; }
    if (file.size > 15 * 1024 * 1024) { showError('图片过大（' + (file.size / 1048576).toFixed(1) + ' MB），请压缩到 15 MB 以内'); return; }
    const rd = new FileReader();
    rd.onload = () => {
      const dataUrl = rd.result;
      const probe = new Image();
      probe.onload = () => {
        srcDataUrl = dataUrl;
        A('aiSrcImg').src = dataUrl;
        A('aiSrcName').textContent = file.name || '已粘贴图片';
        A('aiSrcMeta').textContent = (file.size / 1048576).toFixed(2) + ' MB · ' + probe.width + ' × ' + probe.height + ' px';
        A('aiUpPrev').hidden = false;
        A('aiUpEmpty').hidden = true;
        hideError();
      };
      probe.onerror = () => showError('图片解码失败，请换一张 JPEG / PNG / WebP 照片');
      probe.src = dataUrl;
    };
    rd.onerror = () => showError('读取图片失败，请重试');
    rd.readAsDataURL(file);
  }
  drop.addEventListener('click', (e) => { if (e.target && e.target.closest && e.target.closest('#aiChangeFile')) return; fileInput.click(); });
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
  A('aiChangeFile').addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
  fileInput.addEventListener('change', (e) => { if (e.target.files && e.target.files[0]) acceptFile(e.target.files[0]); e.target.value = ''; });
  ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); drop.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); drop.classList.remove('drag'); }));
  drop.addEventListener('drop', (e) => { const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; if (f) acceptFile(f); });

  // ---- progress ticker
  const TICKS = [
    [0.0, '读取照片并分析构图…'],
    [0.9, '深度主体分割 / 去除背景…'],
    [2.7, 'Z-Image-Turbo 正在艺术化生成剪纸（约 9–11 秒）…'],
    [12.0, '颜色感知二值化与连通性分析…'],
    [13.0, '智能孤岛搭桥 · 自然曲线优化…'],
    [14.0, '最小线宽 / 最小镂空可剪性修复…'],
    [15.0, 'VTracer 平滑矢量化与导出准备…']
  ];
  function tick() {
    const t = (Date.now() - progressStart) / 1000;
    let msg = TICKS[0][1];
    for (const [at, text] of TICKS) if (t >= at) msg = text;
    if (t > 17) msg = (A('aiStage').textContent.includes('矢量化')) ? '正在做最后的可剪性检查与矢量导出…' : '模型生成较慢时请稍候，仍在本机推理中…';
    const pct = Math.min(94, 100 * (1 - Math.exp(-t / 6.2)));
    A('aiBarFill').style.width = pct.toFixed(1) + '%';
    A('aiStage').textContent = msg;
    A('aiTimer').textContent = t.toFixed(1) + 's';
  }
  function startProgress() {
    hideError();
    A('aiProgress').hidden = false;
    A('aiBarFill').style.width = '2%';
    A('aiStage').textContent = TICKS[0][1];
    A('aiTimer').textContent = '0.0s';
    progressStart = Date.now();
    clearInterval(tickHandle);
    tickHandle = setInterval(tick, 140);
  }
  function finishProgress(ok) {
    clearInterval(tickHandle);
    tickHandle = null;
    if (ok) {
      A('aiBarFill').style.width = '100%';
      A('aiStage').textContent = '生成完成 ✓';
      A('aiTimer').textContent = ((Date.now() - progressStart) / 1000).toFixed(1) + 's';
      setTimeout(() => { if (!busy) A('aiProgress').hidden = true; }, 900);
    } else {
      A('aiProgress').hidden = true;
    }
  }

  // ---- generate
  async function generate() {
    if (busy) return;
    if (!srcDataUrl) { showError('请先点击上方区域上传一张照片'); return; }
    const num = (id, fallback) => { const v = parseFloat(A(id).value); return Number.isFinite(v) ? v : fallback; };
    const seedRaw = A('aiSeed').value.trim();
    let seed = -1;
    if (seedRaw !== '') {
      seed = Number(seedRaw);
      if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647) { showError('随机种子需为 0–2147483647 的整数，留空则每次随机'); return; }
    }
    const minW = num('aiMinW', 0.6), minH = num('aiMinH', 1.5), sizeCm = num('aiSizeCm', 21);
    if (!(minW >= 0.2 && minW <= 3)) { showError('最小线宽建议 0.2–3.0 mm'); return; }
    if (!(minH >= 0.2 && minH <= 6)) { showError('最小镂空建议 0.2–6.0 mm'); return; }
    if (!(sizeCm >= 5 && sizeCm <= 60)) { showError('成品边长建议 5–60 cm'); return; }
    const body = {
      image: srcDataUrl,
      description: A('aiDesc').value.trim(),
      mode: A('aiMode').value,
      decoration: num('aiDeco', 62) / 100,
      strength: num('aiStrength', 0.9),
      steps: parseInt(A('aiSteps').value, 10),
      size: parseInt(A('aiSize').value, 10),
      seed: seed,
      removeBg: A('aiRemoveBg').checked,
      forceConnected: A('aiForce').checked,
      bridgeStrength: num('aiBridge', 1.0),
      minWidthMM: minW,
      minHoleMM: minH,
      sizeCM: sizeCm,
      paperColor: A('aiPaper').value,
      bgColor: A('aiBg').value
    };
    busy = true;
    const btn = A('aiGenerate');
    btn.disabled = true;
    btn.textContent = 'AI 正在生成，请稍候…';
    startProgress();
    try {
      const r = await fetch('/papercut', {
        method: 'POST',
        headers: { 'X-Local': 'LOCAL_TOKEN', 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      let data = null;
      try { data = await r.json(); } catch (e) {}
      if (!r.ok || !data || !data.ok) {
        throw new Error((data && data.error) || ('服务返回错误（HTTP ' + r.status + '），请查看启动窗口日志'));
      }
      result = data;
      renderResult(data);
      finishProgress(true);
    } catch (e) {
      const msg = (e && e.message) ? e.message : String(e);
      showError(/Failed to fetch|NetworkError/i.test(msg) ? '无法连接本地服务，请确认从 JianChun 启动窗口打开本页面后重试' : msg);
      finishProgress(false);
    } finally {
      busy = false;
      btn.disabled = false;
      btn.textContent = '✦　生成 AI 剪纸';
    }
  }
  A('aiGenerate').addEventListener('click', generate);
  A('aiDesc').addEventListener('keydown', (e) => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); generate(); } });

  // ---- render result
  function stageList(res) {
    const list = (res.stageImages || []).map((s) => ({ key: s.key, label: s.label, url: s.key === 'final' ? (res.finalPng || s.dataUrl) : s.dataUrl }));
    return list;
  }
  function setActiveTab(key) {
    Array.from(A('aiStageTabs').children).forEach((b) => b.classList.toggle('active', b.dataset.key === key));
  }
  function showStage(key) {
    if (!result) return;
    const list = stageList(result);
    const st = list.find((s) => s.key === key) || list[list.length - 1];
    if (!st) return;
    compareOn = false;
    currentKey = st.key;
    A('aiMainImg').src = st.url;
    A('aiCaption').textContent = CAPTIONS[st.key] || st.label;
    A('aiCompare').textContent = '对比传统模式';
    A('aiCompare').classList.remove('on');
    setActiveTab(st.key);
  }
  function showTraditional() {
    if (!result || !result.traditionalPng) return;
    compareOn = true;
    A('aiMainImg').src = result.traditionalPng;
    A('aiCaption').textContent = CAPTIONS.traditional;
    A('aiCompare').textContent = '返回 AI 成品';
    A('aiCompare').classList.add('on');
    setActiveTab('');
  }
  function metricCard(label, value, sub, tone, wide) {
    const box = document.createElement('div');
    box.className = 'ai-metric' + (wide ? ' wide' : '');
    const sm = document.createElement('small'); sm.className = 'ai-label'; sm.textContent = label;
    const b = document.createElement('b'); b.textContent = value;
    if (tone) b.className = tone;
    box.append(sm, b);
    if (sub) { const st = document.createElement('small'); st.className = 'ai-sub'; st.textContent = sub; box.append(st); }
    return box;
  }
  function fmt(v, d) { return (v === null || v === undefined || !Number.isFinite(+v)) ? '—' : (+v).toFixed(d === undefined ? 1 : d); }
  function renderResult(res) {
    const list = stageList(res);
    currentKey = 'final';
    compareOn = false;
    const tabs = A('aiStageTabs');
    tabs.replaceChildren();
    list.forEach((st) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'ai-tab'; b.dataset.key = st.key; b.title = st.label;
      const im = document.createElement('img'); im.src = st.url; im.alt = st.label;
      const sp = document.createElement('span'); sp.textContent = st.label;
      b.append(im, sp);
      b.addEventListener('click', () => showStage(st.key));
      tabs.appendChild(b);
    });
    const s = res.summary || {};
    const okComp = s.components_after === 1;
    const boxes = A('aiMetrics');
    boxes.replaceChildren();
    boxes.append(metricCard('纸片连通', s.components_before + ' → ' + s.components_after + ' 片', okComp ? '连成一片' : '仍有孤岛', okComp ? 'ok' : 'warn'));
    boxes.append(metricCard('纸面留红', fmt((s.paper_ratio || 0) * 100, 1) + '%', '二值化 ' + fmt((s.paper_ratio_raw || 0) * 100, 1) + '%'));
    const thinOk = (s.thin_ratio_after || 0) < 0.001;
    boxes.append(metricCard('过细纸面', thinOk ? '已修复 ✓' : '待修复', fmt((s.thin_ratio_before || 0) * 100, 2) + '% → ' + fmt((s.thin_ratio_after || 0) * 100, 2) + '%', thinOk ? 'ok' : 'warn'));
    boxes.append(metricCard('实测线宽', fmt(s.ridge_p5_mm, 2) + ' mm', '中位 ' + fmt(s.ridge_median_mm, 2) + ' mm'));
    boxes.append(metricCard('镂空数量', (s.holes_after || 0) + ' 个', '修前 ' + (s.holes_before || 0) + ' 个'));
    boxes.append(metricCard('小镂空', (s.small_holes_before || 0) + ' → ' + (s.small_holes_after || 0), '填充 ' + (s.filled_holes || 0) + ' 个', (s.small_holes_after || 0) === 0 ? 'ok' : 'warn'));
    boxes.append(metricCard('自然搭桥', (s.bridges || 0) + ' 条', s.bridges ? '清理孤岛 ' + (s.removed_islands || 0) + ' 个' : '无需搭桥'));
    boxes.append(metricCard('矢量 SVG', fmt((s.svg_bytes || 0) / 1024, 1) + ' KB', (s.svg_paths || 0) + ' 路径 · ' + (s.vector_backend === 'vtracer' ? 'VTracer' : 'OpenCV')));
    boxes.append(metricCard('成品换算', fmt(s.size_cm, 0) + ' cm · ' + fmt(s.px_per_mm, 2) + ' px/mm', '线宽≥' + fmt(s.min_width_mm, 1) + ' mm · 镂空≥' + fmt(s.min_hole_mm, 1) + ' mm', '', true));
    boxes.append(metricCard('总耗时', fmt(s.total_seconds, 1) + ' s', 'AI 生成 ' + fmt(s.gen_seconds, 1) + ' s', '', true));
    A('aiSideSub').textContent = (res.prompt && res.prompt.mode_label ? res.prompt.mode_label + ' · ' : '') + '1024×1024';
    // warnings
    const wbox = A('aiWarnings');
    wbox.replaceChildren();
    const warns = Array.isArray(res.warnings) ? res.warnings.slice() : [];
    if (!okComp) warns.push('仍有 ' + s.components_after + ' 片纸面未连通，可载入画布后用「连接」笔手动补桥。');
    if (warns.length) {
      const t = document.createElement('b'); t.textContent = '处理提示'; wbox.appendChild(t);
      warns.forEach((w) => { const d = document.createElement('div'); d.textContent = w; wbox.appendChild(d); });
      wbox.hidden = false;
    } else {
      wbox.hidden = true;
    }
    // prompt / params
    const pb = A('aiPromptBox');
    pb.replaceChildren();
    const det = document.createElement('details');
    const sm = document.createElement('summary'); sm.textContent = '查看本次提示词与生成参数';
    det.appendChild(sm);
    const chips = document.createElement('div'); chips.className = 'ai-paramchips';
    const p = res.params || {};
    const chipVals = [
      '刻法：' + (res.prompt && res.prompt.mode_label || p.mode || '智能'),
      '艺术化 ' + fmt(p.strength, 2),
      '种子 ' + (res.init && res.init.seed !== undefined ? res.init.seed : (p.seed !== undefined ? p.seed : '—')),
      '步数 ' + (p.steps || 8) + ' · ' + (p.size || 768) + 'px',
      p.remove_bg ? '去背景：自动' : '去背景：关',
      p.force_connected ? '强制连通' : '不强制连通'
    ];
    chipVals.forEach((c) => { const sp = document.createElement('span'); sp.textContent = c; chips.appendChild(sp); });
    det.appendChild(chips);
    const pp = document.createElement('p'); pp.textContent = (res.prompt && res.prompt.prompt) || '';
    det.appendChild(pp);
    pb.appendChild(det);
    A('aiEmpty').hidden = true;
    A('aiResult').hidden = false;
    showStage('final');
    const scroller = A('aiResults');
    if (scroller) scroller.scrollTop = 0;
  }

  A('aiCompare').addEventListener('click', () => {
    if (!result) return;
    if (compareOn) showStage(currentKey || 'final'); else showTraditional();
  });

  // ---- exports
  function dataUrlToBlob(u) {
    const comma = u.indexOf(',');
    const head = u.slice(0, comma), b64 = u.slice(comma + 1);
    const mime = (head.match(/data:([^;]+)/) || [])[1] || 'application/octet-stream';
    const bin = atob(b64), arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return new Blob([arr], { type: mime });
  }
  function saveBlob(blob, ext) {
    if (typeof download === 'function') { download(URL.createObjectURL(blob), ext); return; }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = '纸上生花-AI剪纸.' + ext; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }
  A('aiPng').addEventListener('click', () => {
    if (!result || !result.finalPng) return;
    try { saveBlob(dataUrlToBlob(result.finalPng), 'png'); } catch (e) { showError('PNG 导出失败：' + e.message); }
  });
  A('aiSvg').addEventListener('click', () => {
    if (!result || !result.svg) return;
    try { saveBlob(new Blob([result.svg], { type: 'image/svg+xml;charset=utf-8' }), 'svg'); } catch (e) { showError('SVG 导出失败：' + e.message); }
  });

  // ---- load into the main editor canvas
  function hexToRgb(h) {
    const m = /^#([0-9a-f]{6})$/i.exec(h || '');
    if (!m) return null;
    const n = parseInt(m[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  A('aiLoad').addEventListener('click', () => {
    if (!result || !result.maskPng) { showError('结果尚未生成'); return; }
    if (typeof loadPic !== 'function') { showError('当前页面版本不支持载入画布'); return; }
    if (typeof mask !== 'undefined' && mask && typeof editable === 'function' && !editable()) return;
    const paper = /^#[0-9a-f]{6}$/i.test(result.paperColor || '') ? result.paperColor : '#c9271c';
    const rgb = hexToRgb(paper);
    loadPic(result.maskPng, () => {
      try {
        color = paper;
        if (typeof mark === 'function') mark('tone', ['#c9271c', '#942034', '#db6429', '#225653', '#244d77', '#292625'].indexOf(paper));
        if (typeof panels === 'function') panels();
        if (typeof draw === 'function') draw();
        if (typeof schedule === 'function') schedule();
      } catch (e) {}
    });
    closeDialog();
    if (typeof notice === 'function') notice('AI 剪纸（' + (result.prompt && result.prompt.mode_label || '成品') + '）已载入画布 · 可撤销或继续精修');
  });

  // ---- lightbox
  const light = A('aiLightbox');
  function openLightbox() {
    if (!result) return;
    const src = A('aiMainImg').src;
    if (!src) return;
    A('aiLightboxImg').src = src;
    light.hidden = false;
  }
  function closeLightbox() { light.hidden = true; }
  A('aiPreview').addEventListener('click', openLightbox);
  light.addEventListener('click', closeLightbox);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !light.hidden) { e.stopPropagation(); closeLightbox(); }
  }, true);

  // expose a tiny debug hook for automated tests (no behavioural impact)
  window.__aiPapercut = { open: openDialog, hasResult: () => !!result };
})();
