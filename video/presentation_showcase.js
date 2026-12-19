/* Presentation overlay injected ONLY into the demo browser context for the
   showcase recording: visible pointer + click ripple, the classic compact
   bottom-centre caption pill (auto-width, never a full-width bar), optional
   top-layer lifting for dialogs, and a smooth stage zoom for key effects.
   It never alters the product UI logic. */
(() => {
  const install = () => {
    if (document.getElementById('__demoCaption')) return;
    const css = `
      #actions{display:none!important}
      #notice{display:none!important}
      #__demoCursor{position:fixed;left:0;top:0;width:31px;height:31px;z-index:2147483647;pointer-events:none;filter:drop-shadow(0 3px 4px rgba(0,0,0,.32));transform:translate(1000px,600px);transition:none}
      #__demoCursor svg{display:block;width:31px;height:31px}
      .__demoRipple{position:fixed;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;border:2.5px solid #d7372d;background:rgba(215,55,45,.16);z-index:2147483646;pointer-events:none;animation:__demoRip .58s ease-out forwards}
      @keyframes __demoRip{0%{transform:scale(.3);opacity:.95}100%{transform:scale(2.7);opacity:0}}
      #__demoCaption{position:fixed;left:50%;bottom:46px;transform:translate(-50%,12px);z-index:2147483645;pointer-events:none;max-width:92vw;padding:10px 32px 11px 35px;border-radius:15px;background:rgba(42,31,26,.915);border:1px solid rgba(255,238,220,.15);box-shadow:0 10px 32px rgba(35,18,10,.28);color:#fff8ef;font:500 26px/1.36 "Noto Sans SC","WenQuanYi Zen Hei",sans-serif;letter-spacing:.035em;opacity:0;transition:opacity .24s ease,transform .24s ease;white-space:nowrap;text-align:center}
      #__demoCaption.on{opacity:1;transform:translate(-50%,0)}
      #__demoCaption::before{content:"";position:absolute;left:0;top:15px;bottom:15px;width:4px;border-radius:0 4px 4px 0;background:#e56b52;opacity:.92}
      #__demoToast{position:fixed;right:26px;bottom:120px;z-index:2147483645;pointer-events:none;padding:8px 16px 9px 15px;border-radius:999px;background:rgba(255,251,245,.96);border:1px solid rgba(185,43,33,.26);box-shadow:0 6px 18px rgba(60,35,20,.14);color:#8e2019;font:600 18px/1.25 "Noto Sans SC","WenQuanYi Zen Hei",sans-serif;letter-spacing:.03em;opacity:0;transform:translateY(6px);transition:opacity .22s ease,transform .22s ease;white-space:nowrap}
      #__demoToast.on{opacity:1;transform:translateY(0)}
      #__demoToast::before{content:"✓";display:inline-grid;place-items:center;width:19px;height:19px;margin-right:7px;border-radius:50%;background:#bd3026;color:#fff;font:700 12px/1 sans-serif;vertical-align:-2px}
      #__demoZoom{position:fixed;inset:0;z-index:2147483640;pointer-events:none;background:radial-gradient(circle at 50% 50%,rgba(20,12,8,0) 35%,rgba(20,12,8,.22) 100%);opacity:0;transition:opacity .6s ease}
      #__demoZoom.on{opacity:1}
    `;
    const st = document.createElement('style');
    st.id = '__demoStyle';
    st.textContent = css;
    document.documentElement.appendChild(st);

    const c = document.createElement('div');
    c.id = '__demoCursor';
    c.innerHTML = '<svg viewBox="0 0 30 30" xmlns="http://www.w3.org/2000/svg"><path d="M5 3 L5 23.5 L11 18.2 L15.3 26.8 L19.1 25 L14.9 16.8 L22.5 16.3 Z" fill="#211b18" stroke="#ffffff" stroke-width="2.1" stroke-linejoin="round"/></svg>';
    document.documentElement.appendChild(c);

    const cap = document.createElement('div');
    cap.id = '__demoCaption';
    document.documentElement.appendChild(cap);

    const toastEl = document.createElement('div');
    toastEl.id = '__demoToast';
    document.documentElement.appendChild(toastEl);

    const zoomEl = document.createElement('div');
    zoomEl.id = '__demoZoom';
    document.documentElement.appendChild(zoomEl);

    let capTimer = null, toastTimer = null;
    const api = {
      caption(text) {
        clearTimeout(capTimer);
        if (!text) { cap.classList.remove('on'); return; }
        if (cap.classList.contains('on') && cap.textContent !== text) {
          cap.classList.remove('on');
          capTimer = setTimeout(() => { cap.textContent = text; cap.classList.add('on'); }, 150);
        } else {
          cap.textContent = text;
          requestAnimationFrame(() => cap.classList.add('on'));
        }
      },
      chapter() { /* transitions are supplied by title/chapter cards; no top overlay */ },
      toast(text, ms = 1600) {
        clearTimeout(toastTimer);
        if (!text) { toastEl.classList.remove('on'); return; }
        toastEl.textContent = text;
        requestAnimationFrame(() => toastEl.classList.add('on'));
        if (ms > 0) toastTimer = setTimeout(() => toastEl.classList.remove('on'), ms);
      },
      imageZoom(scale = 1, ox = '50%', oy = '50%') {
        const img = document.getElementById('aiMainImg');
        if (!img) return;
        img.style.transition = 'transform .8s cubic-bezier(.22,.8,.24,1)';
        img.style.transformOrigin = `${ox} ${oy}`;
        img.style.transform = scale > 1.001 ? `scale(${scale})` : '';
      },
      zoom(scale = 1, ox = '50%', oy = '50%') {
        const stage = document.getElementById('stage');
        if (!stage) return;
        stage.style.transition = 'transform .8s cubic-bezier(.22,.8,.24,1)';
        stage.style.transformOrigin = `${ox} ${oy}`;
        if (scale > 1.001) {
          stage.style.transform = `scale(${scale})`;
          stage.style.zIndex = '60';
          zoomEl.classList.add('on');
        } else {
          stage.style.transform = '';
          stage.style.zIndex = '';
          zoomEl.classList.remove('on');
        }
      },
      lift(sel) {
        const target = sel ? document.getElementById(sel) : document.documentElement;
        if (!target) return;
        for (const el of [c, cap, toastEl, zoomEl]) if (el && el.parentNode !== target) target.appendChild(el);
      }
    };
    window.__demo = api;

    window.addEventListener('pointermove', e => {
      c.style.transform = `translate(${e.clientX - 4}px, ${e.clientY - 3}px)`;
    }, true);
    window.addEventListener('pointerdown', e => {
      const r = document.createElement('div');
      r.className = '__demoRipple';
      r.style.left = e.clientX + 'px';
      r.style.top = e.clientY + 'px';
      const host = c.parentNode || document.documentElement;
      host.appendChild(r);
      setTimeout(() => r.remove(), 680);
      c.querySelector('path').setAttribute('fill', '#c9271c');
    }, true);
    window.addEventListener('pointerup', () => {
      c.querySelector('path').setAttribute('fill', '#211b18');
    }, true);
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', install);
  else install();
})();
