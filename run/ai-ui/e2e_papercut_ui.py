import sys, os, json, time, base64
from playwright.sync_api import sync_playwright
url, out, img = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
report = {}
with sync_playwright() as pw:
    b = pw.chromium.launch(args=['--no-sandbox'])
    ctx = b.new_context(viewport={'width':1600,'height':1000}, locale='zh-CN', accept_downloads=True)
    pg = ctx.new_page()
    errs = []
    pg.on('pageerror', lambda e: errs.append('pageerror:'+str(e)))
    pg.on('console', lambda m: errs.append('console:'+m.text) if m.type=='error' else None)
    pg.on('response', lambda r: report.setdefault('responses',[]).append((r.status, r.url.split('/')[-1])) if ('/papercut' in r.url or '/generate' in r.url) else None)
    pg.goto(url); pg.wait_for_timeout(1500)
    before = pg.evaluate("""() => { const [a,list]=components(mask); return {comps:list.length, ink:mask.reduce((x,y)=>x+y,0), color, layers:layers.length, latest}; }""")
    report['before'] = before
    # ---- open via header entry, upload, set params
    pg.click('#aiEntry'); pg.wait_for_timeout(300)
    pg.set_input_files('#aiFile', img); pg.wait_for_selector('#aiUpPrev:not([hidden])', timeout=10000); pg.wait_for_timeout(250)
    pg.fill('#aiDesc', '戴墨镜的年轻女子，肩前捧着一束白色小花，面带微笑')
    pg.screenshot(path=out+'/03_uploaded.png')
    # tweak a parameter to verify UI binding: decoration 70, bridge 1.1? keep defaults for main run; just adjust deco slider to 68
    pg.locator('#aiDeco').fill('68'); pg.locator('#aiDeco').dispatch_event('input')
    report['deco_label'] = pg.inner_text('#aiDecoV')
    t0=time.time()
    pg.click('#aiGenerate')
    pg.wait_for_timeout(2600)
    pg.screenshot(path=out+'/04_generating.png')
    report['progress_during'] = pg.evaluate("""() => ({visible: !document.getElementById('aiProgress').hidden, stage: document.getElementById('aiStage').textContent, timer: document.getElementById('aiTimer').textContent, btn: document.getElementById('aiGenerate').textContent})""")
    pg.wait_for_selector('#aiResult:not([hidden])', timeout=120000)
    report['gen_ui_seconds'] = round(time.time()-t0, 2)
    pg.wait_for_timeout(1100)
    pg.screenshot(path=out+'/05_result_final.png')
    report['result'] = pg.evaluate("""() => ({tabs: Array.from(document.querySelectorAll('.ai-tab')).map(b=>b.dataset.key+':'+b.querySelector('span').textContent), active: document.querySelector('.ai-tab.active')?.dataset.key, metrics: Array.from(document.querySelectorAll('.ai-metric')).map(m=>m.innerText.replace(/\\n/g,' | ')), caption: document.getElementById('aiCaption').textContent.slice(0,80), warnings: document.getElementById('aiWarnings').innerText, imgSrcLen: document.getElementById('aiMainImg').src.length, promptBox: document.getElementById('aiPromptBox').innerText.slice(0,160), dialogOverflowX: document.documentElement.scrollWidth>innerWidth, dialogRect: (()=>{let r=document.getElementById('aiDialog').getBoundingClientRect();return [r.x,r.y,r.width,r.height]})()})""")
    # click art tab
    pg.locator('.ai-tab').filter(has_text='AI 艺术稿').click(); pg.wait_for_timeout(400)
    report['art_active'] = pg.evaluate("document.querySelector('.ai-tab.active')?.dataset.key")
    pg.screenshot(path=out+'/06_result_art_stage.png')
    pg.locator('.ai-tab').filter(has_text='二值化').click(); pg.wait_for_timeout(300)
    pg.screenshot(path=out+'/07_result_binary_stage.png')
    pg.locator('.ai-tab').filter(has_text='最终成品').click(); pg.wait_for_timeout(300)
    # compare traditional
    pg.click('#aiCompare'); pg.wait_for_timeout(400)
    report['compare_on'] = pg.evaluate("({btn:document.getElementById('aiCompare').textContent, active:!!document.querySelector('.ai-tab.active'), caption:document.getElementById('aiCaption').textContent.slice(0,30)})")
    pg.screenshot(path=out+'/08_result_traditional_compare.png')
    pg.click('#aiCompare'); pg.wait_for_timeout(300)
    report['compare_off'] = pg.evaluate("({btn:document.getElementById('aiCompare').textContent, active:document.querySelector('.ai-tab.active')?.dataset.key})")
    # exports
    with pg.expect_download(timeout=15000) as di:
        pg.click('#aiPng')
    d = di.value; png_path = out+'/'+d.suggested_filename; d.save_as(png_path); report['export_png'] = [d.suggested_filename, os.path.getsize(png_path)]
    with pg.expect_download(timeout=15000) as di2:
        pg.click('#aiSvg')
    d2 = di2.value; svg_path = out+'/'+d2.suggested_filename; d2.save_as(svg_path); report['export_svg'] = [d2.suggested_filename, os.path.getsize(svg_path)]
    # lightbox
    pg.click('#aiPreview'); pg.wait_for_timeout(300)
    report['lightbox_open'] = pg.evaluate("!document.getElementById('aiLightbox').hidden")
    pg.screenshot(path=out+'/09_lightbox.png')
    pg.click('#aiLightbox'); pg.wait_for_timeout(200)
    report['lightbox_closed'] = pg.evaluate("document.getElementById('aiLightbox').hidden")
    # load into canvas
    pg.click('#aiLoad'); pg.wait_for_timeout(900)
    report['after_load'] = pg.evaluate("""() => { const [a,list]=components(mask); let ink=0; for(let i=0;i<L;i++) if(mask[i]) ink++; return {dialogOpen:document.getElementById('aiDialog').open, comps:list.length, ink, color, layers:layers.length, latest, undoDisabled:document.getElementById('undo').disabled, status:document.getElementById('status').textContent, notice:document.getElementById('notice').textContent}; }""")
    pg.screenshot(path=out+'/10_loaded_canvas.png')
    # undo
    pg.click('#undo'); pg.wait_for_timeout(700)
    report['after_undo'] = pg.evaluate("""() => { const [a,list]=components(mask); let ink=0; for(let i=0;i<L;i++) if(mask[i]) ink++; return {comps:list.length, ink, color, latest, undoDisabled:document.getElementById('undo').disabled, redoDisabled:document.getElementById('redo').disabled}; }""")
    pg.screenshot(path=out+'/11_after_undo.png')
    # redo back to AI result
    pg.click('#redo'); pg.wait_for_timeout(600)
    report['after_redo'] = pg.evaluate("""() => { const [a,list]=components(mask); let ink=0; for(let i=0;i<L;i++) if(mask[i]) ink++; return {comps:list.length, ink, color, latest}; }""")
    # old traditional import
    pg.set_input_files('#file', '/tmp/i2p_agent/imgs/arch2.jpg'); pg.wait_for_timeout(1400)
    report['traditional_import'] = pg.evaluate("""() => { const [a,list]=components(mask); let ink=0; for(let i=0;i<L;i++) if(mask[i]) ink++; return {comps:list.length, ink, color, latest, threshold:document.getElementById('threshold').value, msg:document.getElementById('msg').textContent}; }""")
    pg.locator('#threshold').fill('120'); pg.locator('#threshold').dispatch_event('change'); pg.wait_for_timeout(700)
    report['traditional_threshold'] = pg.evaluate("""() => { let ink=0; for(let i=0;i<L;i++) if(mask[i]) ink++; return {ink, latest, undoDisabled:document.getElementById('undo').disabled}; }""")
    pg.screenshot(path=out+'/12_traditional_import.png')
    # old AI free creation smoke (text-to-papercut through /generate on GPU)
    pg.evaluate("document.getElementById('reset').click()"); pg.wait_for_timeout(1400)
    pg.select_option('#resolution', '512'); pg.select_option('#steps', '8'); pg.select_option('#device', 'gpu'); pg.fill('#seed', '42')
    pg.fill('#idea', '月下玉兔与桂花，流云穿过圆月')
    t1=time.time()
    pg.click('#create')
    try:
        pg.wait_for_function("() => document.querySelectorAll('#variants img').length>0 || /生成未完成|已停止/.test(document.getElementById('msg').textContent)", timeout=100000)
        report['textgen_state'] = pg.inner_text('#msg')
    except Exception as e:
        report['textgen_state'] = 'TIMEOUT: '+str(e)[:120]
    report['textgen_seconds'] = round(time.time()-t1, 2)
    pg.wait_for_timeout(600)
    report['textgen'] = pg.evaluate("""() => { const [a,list]=components(mask); let ink=0; for(let i=0;i<L;i++) if(mask[i]) ink++; return {variants:document.querySelectorAll('#variants img').length, msg:document.getElementById('msg').textContent, comps:list.length, ink, latest}; }""")
    pg.screenshot(path=out+'/13_text_generation_smoke.png')
    report['errors'] = errs
    b.close()
json.dump(report, open(out+'/ui_report.json','w'), ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=1))
