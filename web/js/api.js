// 后端接口封装。所有图像 / 蒙版都以 data URL 传输。

async function request(path, body) {
  const res = await fetch(path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const j = await res.json();
      msg = j.detail || JSON.stringify(j);
    } catch (e) {
      msg = (await res.text()) || msg;
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  status: () => request('/api/status'),
  prepare: (image, size, segment = true) => request('/api/prepare', { image, size, segment }),
  text2img: (opts) => request('/api/text2img', opts),
  stylize: (image, mask, params) => request('/api/stylize', { image, mask, params }),
  hollow: (mask, params, region = null) => request('/api/hollow', { mask, params, region }),
  connect: (mask, params) => request('/api/connect', { mask, params }),
  analyze: (mask, weakWidth = 3, overlay = true) => request('/api/analyze', { mask, weak_width: weakWidth, overlay }),
  symmetry: (mask, kind, folds, mode) => request('/api/symmetry', { mask, kind, folds, mode }),
  morph: (mask, opts) => request('/api/morph', { mask, ...opts }),
  textcut: (opts) => request('/api/textcut', opts),
  rosette: (opts) => request('/api/rosette', opts),
  snowflake: (opts) => request('/api/snowflake', opts),
  vectorize: (mask, maxError = 0.6, upscale = 1) => request('/api/vectorize', { mask, max_error: maxError, upscale }),
  exportSvg: (opts) => request('/api/export/svg', opts),
};
