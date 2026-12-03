/* ============================================================
   AngleDrop · 接触角测量工作台  前端逻辑
   ============================================================ */
'use strict';

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const STEP_NAMES = { 1: '超分 / 预处理', 2: '基线识别', 3: '接触线 / 分界线', 4: '轮廓拟合 / 输出' };
const LS_KEY = 'angledrop.params.v1';

const state = {
  meta: null,
  images: [],            // {id, name, w, h, thumb, has_result}
  activeId: null,
  result: null,          // 当前展示的结果
  stageFilter: 0,        // 0 = 全部
  lb: { list: [], index: 0, scale: 1, fit: true, x: 0, y: 0, dragging: false },
  running: false,
};

const PARAM_KEYS = ['use_sr', 'sr_scale', 'baseline_mode', 'max_slope', 'band',
  'edge_mode', 'threshold', 'contact_band', 'angle_method', 'window_frac', 'compare'];

/* ---------------------------------------------------------- 工具 */
function fmt(v, d = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  if (typeof v === 'number') return v.toFixed(d).replace(/\.?0+$/, (m) => (m.includes('.') ? '' : m));
  return String(v);
}
function esc(s) {
  return String(s === null || s === undefined ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
function toast(msg, kind = '', ms = 3200) {
  const el = document.createElement('div');
  el.className = 'toast ' + kind;
  el.innerHTML = msg;
  $('#toastWrap').appendChild(el);
  setTimeout(() => { el.style.opacity = '0'; el.style.transition = '.3s';
    setTimeout(() => el.remove(), 320); }, ms);
}
async function api(url, opts) {
  const r = await fetch(url, opts);
  const ct = r.headers.get('content-type') || '';
  const body = ct.includes('application/json') ? await r.json() : await r.text();
  if (!r.ok) throw new Error((body && body.error) || ('HTTP ' + r.status));
  return body;
}
function download(url) {
  const a = document.createElement('a');
  a.href = url; a.download = '';
  document.body.appendChild(a); a.click(); a.remove();
}
function downloadText(text, filename, mime = 'text/csv') {
  const blob = new Blob(['\ufeff' + text], { type: mime + ';charset=utf-8' });
  const url = URL.createObjectURL(blob);
  download(url);
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

/* ---------------------------------------------------------- 参数 */
function collectParams() {
  return {
    use_sr: $('#use_sr').checked,
    sr_scale: +$('#sr_scale').value,
    baseline_mode: $('#baseline_mode').value,
    max_slope: +$('#max_slope').value,
    band: +$('#band').value,
    edge_mode: $('#edge_mode').value,
    threshold: $('#threshold').value,
    contact_band: +$('#contact_band').value,
    angle_method: $('#angle_method').value,
    window_frac: +$('#window_frac').value,
    compare: $('#compare').checked,
  };
}
function applyParams(p) {
  if (!p) return;
  if (p.use_sr !== undefined) $('#use_sr').checked = !!p.use_sr;
  if (p.sr_scale) $('#sr_scale').value = String(p.sr_scale);
  if (p.baseline_mode) $('#baseline_mode').value = p.baseline_mode;
  if (p.max_slope) $('#max_slope').value = String(p.max_slope);
  if (p.band) $('#band').value = String(p.band);
  if (p.edge_mode) $('#edge_mode').value = p.edge_mode;
  if (p.threshold) $('#threshold').value = p.threshold;
  if (p.contact_band) $('#contact_band').value = String(p.contact_band);
  if (p.angle_method) $('#angle_method').value = p.angle_method;
  if (p.window_frac) $('#window_frac').value = String(p.window_frac);
  if (p.compare !== undefined) $('#compare').checked = !!p.compare;
  syncParamLabels();
}
function saveParams() {
  try { localStorage.setItem(LS_KEY, JSON.stringify(collectParams())); } catch (e) { /* ignore */ }
}
function syncParamLabels() {
  $('#v_slope').textContent = (+$('#max_slope').value).toFixed(2);
  $('#v_band').textContent = $('#band').value + ' px';
  $('#v_cband').textContent = $('#contact_band').value + ' px';
  $('#v_win').textContent = Math.round((+$('#window_frac').value) * 100) + ' %';
}

/* ---------------------------------------------------------- 初始化 */
async function boot() {
  try {
    const meta = await api('/api/meta');
    state.meta = meta;
    const chip = $('#engineChip');
    if (meta.sr_engine === 'fsrcnn') {
      chip.textContent = '超分引擎：FSRCNN (DNN)';
      chip.className = 'chip ok';
      $('#srHint').textContent = '当前环境已加载 FSRCNN 神经网络超分模型，细节恢复最佳。';
    } else {
      chip.textContent = '超分引擎：IBP 反投影';
      chip.className = 'chip warn';
      $('#srHint').textContent = '未安装 DNN 超分模型，使用经典迭代反投影（IBP）超分：'
        + '在不改变灰度分布的前提下恢复边缘高频，精度与 DNN 相当。';
    }
    fillSelect('#baseline_mode', { preprocess: '预处理内置基线（推荐）' }, meta.catalog.baseline);
    fillSelect('#edge_mode', null, meta.catalog.edge);
    fillSelect('#threshold', null, meta.catalog.threshold);
    fillSelect('#angle_method', { auto: '自适应（按残差择优）★' }, meta.catalog.angle);
    $('#angle_method').value = 'auto';
    $('#baseline_mode').value = 'preprocess';
    renderExtensions(meta.extensions);

    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(LS_KEY) || 'null'); } catch (e) { saved = null; }
    applyParams(saved || {});
    bind();
  } catch (e) {
    toast('初始化失败：' + e.message, 'err', 8000);
  }
}
function fillSelect(sel, first, catalog) {
  const el = $(sel);
  const keep = el.value;
  el.innerHTML = '';
  const seen = new Set();
  const add = (k, label) => {
    if (seen.has(k)) return;          // 避免与 first 重复（如 auto）
    seen.add(k);
    const o = document.createElement('option');
    o.value = k; o.textContent = label;
    el.appendChild(o);
  };
  if (first) Object.keys(first).forEach((k) => add(k, first[k]));
  Object.keys(catalog || {}).forEach((k) => add(k, catalog[k]));
  if (keep && seen.has(keep)) el.value = keep;
}

/* ---------------------------------------------------------- 扩展 */
function renderExtensions(ext) {
  const box = $('#extList');
  if (!box) return;
  if (!ext) { box.innerHTML = '<p class="hint">扩展信息不可用</p>'; return; }
  const kindName = { baseline: '② 基线', edge: '③ 接触线', angle: '④ 拟合', export: '导出' };
  let html = '';
  ['baseline', 'edge', 'angle', 'export'].forEach((k) => {
    (ext[k] || []).forEach((row) => {
      html += `<div class="ext-item"><span class="kk">${kindName[k]}</span>`
        + `<span class="vv" title="${esc(row.label)}">${esc(row.label)}</span>`
        + `<span class="src" title="${esc(row.source)}">${esc(row.source)}</span></div>`;
    });
  });
  (ext.errors || []).forEach((e) => {
    html += `<div class="ext-item bad" title="${esc(e.traceback || e.error)}">`
      + `<span class="kk">错误</span><span class="vv">${esc(e.file)}: ${esc(e.error)}</span></div>`;
  });
  if (!html) {
    html = '<p class="hint">尚未加载扩展。把 <code>*.py</code> 放进扩展目录后点「重载扩展」。</p>';
  }
  box.innerHTML = html;
}

async function reloadExtensions() {
  try {
    const r = await api('/api/extensions/reload', { method: 'POST' });
    state.meta.catalog = r.catalog;
    state.meta.extensions = r.extensions;
    fillSelect('#baseline_mode', { preprocess: '预处理内置基线（推荐）' }, r.catalog.baseline);
    fillSelect('#edge_mode', null, r.catalog.edge);
    fillSelect('#threshold', null, r.catalog.threshold);
    fillSelect('#angle_method', { auto: '自适应（按残差择优）★' }, r.catalog.angle);
    applyParams(collectParams());
    renderExtensions(r.extensions);
    const n = (r.extensions.loaded || []).length;
    toast(`已重载扩展：${n} 个文件`, 'ok', 2600);
  } catch (e) {
    toast('重载失败：' + e.message, 'err');
  }
}

function bind() {
  // 参数联动
  ['max_slope', 'band', 'contact_band', 'window_frac'].forEach((id) => {
    $('#' + id).addEventListener('input', () => { syncParamLabels(); saveParams(); });
  });
  PARAM_KEYS.forEach((k) => {
    const el = $('#'.concat(k));
    if (el && el.tagName !== 'INPUT') el.addEventListener('change', saveParams);
    if (el && el.tagName === 'INPUT' && el.type === 'checkbox') el.addEventListener('change', saveParams);
  });
  $('#max_slope').addEventListener('change', saveParams);
  $('#band').addEventListener('change', saveParams);
  $('#contact_band').addEventListener('change', saveParams);
  $('#window_frac').addEventListener('change', saveParams);

  $('#btnReset').onclick = () => {
    try { localStorage.removeItem(LS_KEY); } catch (e) { /* ignore */ }
    $('#use_sr').checked = false; $('#sr_scale').value = '3';
    $('#baseline_mode').value = 'preprocess';
    $('#max_slope').value = '0.2'; $('#band').value = '60';
    $('#edge_mode').value = 'sobel'; $('#threshold').value = 'otsu';
    $('#contact_band').value = '10';
    $('#angle_method').value = 'auto'; $('#window_frac').value = '0.25';
    $('#compare').checked = true;
    syncParamLabels(); saveParams();
    toast('已恢复默认参数', 'ok', 1800);
  };

  // 上传
  const dz = $('#dropzone');
  dz.onclick = () => $('#fileInput').click();
  $('#fileInput').onchange = (e) => { upload(e.target.files); e.target.value = ''; };
  ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => {
    e.preventDefault(); dz.classList.add('drag');
  }));
  ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => {
    e.preventDefault(); dz.classList.remove('drag');
  }));
  dz.addEventListener('drop', (e) => {
    if (e.dataTransfer && e.dataTransfer.files.length) upload(e.dataTransfer.files);
  });
  document.addEventListener('paste', (e) => {
    const items = Array.from(e.clipboardData ? e.clipboardData.files : []);
    if (items.length) upload(items);
  });

  $('#btnRun').onclick = run;
  $('#btnClear').onclick = async () => {
    if (!state.images.length) return;
    await api('/api/clear', { method: 'POST' });
    state.images = []; state.activeId = null; state.result = null;
    renderImages(); resetResultView();
    toast('已清空全部图片', 'ok', 1800);
  };
  $('#btnBatch').onclick = batch;
  $('#btnExtReload').onclick = reloadExtensions;
  $('#btnExtOpen').onclick = async () => {
    const r = await api('/api/extensions/open', { method: 'POST' });
    toast(r.path ? '已打开：' + esc(r.path) : '找不到扩展目录', r.path ? 'ok' : 'warn');
  };

  // 大图查看
  $('#lbClose').onclick = closeLightbox;
  $('#lbZoomIn').onclick = () => zoomBy(1.25);
  $('#lbZoomOut').onclick = () => zoomBy(0.8);
  $('#lbFit').onclick = () => { state.lb.fit = true; state.lb.scale = 1; state.lb.x = 0; state.lb.y = 0;
    applyTransform(); };
  $('#lbPrev').onclick = (e) => { e.stopPropagation(); navLightbox(-1); };
  $('#lbNext').onclick = (e) => { e.stopPropagation(); navLightbox(1); };
  $('#lbStage').addEventListener('wheel', (e) => {
    e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.12 : 0.89);
  }, { passive: false });
  const stage = $('#lbStage');
  stage.addEventListener('mousedown', (e) => {
    state.lb.dragging = true; state.lb.sx = e.clientX; state.lb.sy = e.clientY;
  });
  window.addEventListener('mousemove', (e) => {
    if (!state.lb.dragging) return;
    state.lb.x += e.clientX - state.lb.sx;
    state.lb.y += e.clientY - state.lb.sy;
    state.lb.sx = e.clientX; state.lb.sy = e.clientY;
    state.lb.fit = false; applyTransform();
  });
  window.addEventListener('mouseup', () => { state.lb.dragging = false; });
  window.addEventListener('keydown', (e) => {
    if ($('#lightbox').hidden) return;
    if (e.key === 'Escape') closeLightbox();
    else if (e.key === 'ArrowLeft') navLightbox(-1);
    else if (e.key === 'ArrowRight') navLightbox(1);
    else if (e.key === '+' || e.key === '=') zoomBy(1.25);
    else if (e.key === '-') zoomBy(0.8);
  });
}

/* ---------------------------------------------------------- 上传 */
async function upload(fileList) {
  const fd = new FormData();
  let n = 0;
  Array.from(fileList).forEach((f) => {
    if (f && f.type && f.type.startsWith('image/')) { fd.append('files', f, f.name); n++; }
  });
  if (!n) { toast('请选择图片文件', 'warn'); return; }
  toast('正在上传 ' + n + ' 张图片…');
  try {
    const r = await api('/api/upload', { method: 'POST', body: fd });
    r.added.forEach((a) => state.images.push(a));
    if (r.failed && r.failed.length) toast('有 ' + r.failed.length + ' 个文件无法解码', 'warn');
    if (!state.activeId && r.added.length) state.activeId = r.added[0].id;
    renderImages();
    toast('已添加 ' + r.added.length + ' 张图片', 'ok', 2000);
  } catch (e) {
    toast('上传失败：' + e.message, 'err');
  }
}

function renderImages() {
  const ul = $('#imglist');
  ul.innerHTML = '';
  state.images.forEach((im) => {
    const li = document.createElement('li');
    li.className = im.id === state.activeId ? 'active' : '';
    li.innerHTML = `
      <img src="${im.thumb}" alt="">
      <div class="meta">
        <div class="nm" title="${esc(im.name)}">${esc(im.name)}</div>
        <div class="sub">${im.w} × ${im.h} px</div>
      </div>
      ${im.has_result ? '<span class="badge">已分析</span>' : ''}
      <span class="x" title="移除">✕</span>`;
    li.onclick = () => selectImage(im.id);
    li.querySelector('.x').onclick = async (e) => {
      e.stopPropagation();
      await api('/api/remove', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: im.id }),
      });
      state.images = state.images.filter((x) => x.id !== im.id);
      if (state.activeId === im.id) {
        state.activeId = state.images.length ? state.images[0].id : null;
        state.result = null; resetResultView();
      }
      renderImages();
    };
    ul.appendChild(li);
  });
  $('#btnRun').disabled = !state.activeId || state.running;
}

function selectImage(id) {
  state.activeId = id;
  renderImages();
  const im = state.images.find((x) => x.id === id);
  if (im && im.has_result && im._result) { state.result = im._result; renderResult(); }
  else resetResultView();
}

/* ---------------------------------------------------------- 运行 */
function setBusy(on, cfg) {
  state.running = on;
  $('#busy').hidden = !on;
  $('#btnRun').disabled = on || !state.activeId;
  if (on) {
    $('#busyTitle').textContent = '正在分析…';
    $$('#busySteps li').forEach((li) => li.className = '');
    let i = 0;
    const items = $$('#busySteps li');
    items[0].classList.add('active');
    markFlow(1);
    clearInterval(state._busyTimer);
    state._busyTimer = setInterval(() => {
      if (i < items.length - 1) {
        items[i].classList.replace('active', 'done');
        i++;
        items[i].classList.add('active');
        markFlow(i + 1);
      }
    }, Math.max(700, ((cfg && cfg.use_sr) ? 1600 : 900)));
  } else {
    clearInterval(state._busyTimer);
    $$('#busySteps li').forEach((li) => li.className = 'done');
    markFlow(0);
  }
}
function markFlow(active) {
  $$('#flowbar .flow-step').forEach((el) => {
    const s = +el.dataset.step;
    el.classList.toggle('active', active === s);
    el.classList.toggle('done', active === 0 || (active > 0 && s < active));
  });
}
function clearFlow() {
  $$('#flowbar .flow-step').forEach((el) => el.classList.remove('active', 'done'));
}

async function run() {
  if (!state.activeId || state.running) return;
  const cfg = collectParams();
  saveParams();
  setBusy(true, cfg);
  const t0 = performance.now();
  try {
    const res = await api('/api/run', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(Object.assign({ id: state.activeId }, cfg)),
    });
    res.wall = ((performance.now() - t0) / 1000).toFixed(1);
    const im = state.images.find((x) => x.id === state.activeId);
    if (im) { im.has_result = true; im._result = res; }
    state.result = res;
    state.stageFilter = 0;
    renderImages();
    renderResult();
    if (res.ok) {
      toast(`分析完成：平均接触角 <b>${fmt(res.angle.avg_angle)}°</b>` +
        `（${esc(res.angle.method_label || '')}） · 用时 ${res.elapsed}s`, 'ok', 4200);
    } else {
      toast('流程未能给出结果：' + esc(res.error || '未知错误'), 'err', 6000);
    }
  } catch (e) {
    toast('分析失败：' + e.message, 'err', 6000);
  } finally {
    setBusy(false);
  }
}

/* ---------------------------------------------------------- 结果渲染 */
function resetResultView() {
  $('#placeholder').hidden = false;
  $('#result').hidden = true;
  $('#gallery').innerHTML = '';
  $('#tabs').innerHTML = '';
  $('#summary').innerHTML = '';
  $('#details').innerHTML = '';
  clearFlow();
}

function renderResult() {
  const r = state.result;
  if (!r) { resetResultView(); return; }
  $('#placeholder').hidden = true;
  $('#result').hidden = false;
  renderSummary(r);
  renderTabs(r);
  renderGallery(r);
  renderDetails(r);
  markFlow(0);
  $$('#flowbar .flow-step').forEach((el) => el.classList.add('done'));
}

function srTag(p, cfg) {
  if (!cfg || !cfg.use_sr) return '① 未超分';
  const eng = (p.sr_engine === 'fsrcnn') ? 'FSRCNN' : 'IBP 反投影';
  return `① 超分 ${eng} ×${cfg.sr_scale}`;
}

function renderSummary(r) {
  const a = r.angle || {};
  const b = r.baseline || {};
  const c = r.contact || {};
  const p = r.preprocess || {};
  const okCls = r.ok ? '' : 'style="color:var(--err)"';
  const cards = [
    { k: '左接触角', v: fmt(a.left), u: '°', cls: '', s: `RMS ${fmt(a.left_rms)} px · ${a.left_points || 0} 点` },
    { k: '右接触角', v: fmt(a.right), u: '°', cls: '', s: `RMS ${fmt(a.right_rms)} px · ${a.right_points || 0} 点` },
    { k: '平均接触角', v: fmt(a.avg_angle), u: '°', cls: 'main', s: `不对称度 ${fmt(a.asymmetry)}°` },
    { k: '置信度', v: a.confidence === null || a.confidence === undefined ? '—' : (a.confidence * 100).toFixed(0), u: '%', cls: '', s: `模型：${esc(a.method_label || '—')}` },
    { k: '耗时', v: fmt(r.elapsed, 2), u: 's', cls: '', s: `${r.image_size ? r.image_size[0] + '×' + r.image_size[1] : ''} px` },
  ];
  $('#summary').innerHTML = cards.map((c2) => `
    <div class="metric ${c2.cls}">
      <div class="k">${c2.k}</div>
      <div class="v" ${okCls}>${c2.v}<span class="u">${c2.u || ''}</span></div>
      <div class="s">${c2.s}</div>
    </div>`).join('') + `
    <div class="metric" style="grid-column:1/-1">
      <div class="headline" style="margin:0;border:none;background:transparent;padding:0;box-shadow:none">
        <span class="t">${esc(r.name || '')}</span>
        <div class="tags">
          <span class="tag ${p.ok ? 'ok' : 'err'}">① 定位${p.ok ? '成功' : '失败'}</span>
          <span class="tag s1">${srTag(p, r.config)}</span>
          <span class="tag s2">② ${esc(b.mode_label || '—')}</span>
          <span class="tag s3">③ ${esc(c.mode_label || '—')} · ${esc(c.threshold_label || '')}</span>
          <span class="tag s4">④ ${esc(a.method_label || '—')}</span>
          ${r.ok ? '' : '<span class="tag err">流程未成功：' + esc(r.error || '') + '</span>'}
        </div>
      </div>
    </div>`;
}

function renderTabs(r) {
  const counts = {};
  (r.stages || []).forEach((s) => { counts[s.step] = (counts[s.step] || 0) + 1; });
  const all = (r.stages || []).length;
  const tabs = [{ step: 0, label: '全部过程图', n: all }];
  [1, 2, 3, 4].forEach((s) => tabs.push({ step: s, label: STEP_NAMES[s], n: counts[s] || 0 }));
  $('#tabs').innerHTML = tabs.map((t) => `
    <button class="tab ${state.stageFilter === t.step ? 'active' : ''}" data-step="${t.step}">
      ${t.step ? '①②③④'[t.step - 1] + ' ' : ''}${t.label}<span class="n">${t.n}</span>
    </button>`).join('');
  $$('#tabs .tab').forEach((btn) => {
    btn.onclick = () => { state.stageFilter = +btn.dataset.step; renderTabs(r); renderGallery(r); };
  });
}

function renderGallery(r) {
  const list = (r.stages || []).filter((s) => !state.stageFilter || s.step === state.stageFilter);
  $('#gallery').innerHTML = list.map((s, i) => `
    <div class="shot" data-idx="${i}">
      <div class="thumb">
        <span class="stepbadge s${s.step}">${'①②③④'[s.step - 1]} ${esc(STEP_NAMES[s.step] || '')}</span>
        <img src="${s.url}" alt="${esc(s.name)}" loading="lazy">
        <span class="size">${s.w}×${s.h}</span>
      </div>
      <div class="info">
        <h4>${esc(s.name)}</h4>
        <p>${esc(s.desc || '')}</p>
      </div>
    </div>`).join('') || '<p class="hint">该步骤本次没有产生可视化图片。</p>';

  $$('#gallery .shot').forEach((el) => {
    el.querySelector('.thumb').onclick = () => openLightbox(list, +el.dataset.idx);
  });
  state._galleryList = list;
}

function kvItem(k, v) {
  return `<div class="item"><span class="kk">${k}</span><span class="vv">${v}</span></div>`;
}
function renderDetails(r) {
  const p = r.preprocess || {}, b = r.baseline || {}, c = r.contact || {}, a = r.angle || {};
  const ang = (x) => (x === null || x === undefined ? '—' : fmt(x) + '°');
  let html = '<h2 class="plain">详细数据</h2>';

  html += '<div class="sec-title">① 预处理 / 超分</div><div class="kv">'
    + kvItem('超分引擎', !(r.config && r.config.use_sr) ? '未启用'
        : (p.sr_engine === 'fsrcnn' ? 'FSRCNN 神经网络' : 'IBP 迭代反投影')
          + ' × ' + r.config.sr_scale)
    + kvItem('液滴包围盒', p.bbox ? `[${p.bbox.join(', ')}]` : '—')
    + kvItem('液滴面积', p.area ? p.area + ' px²' : '—')
    + kvItem('预处理基线', p.baseline ? `y = ${fmt(p.baseline.k, 4)} x + ${fmt(p.baseline.b)}` : '—')
    + kvItem('液滴位置', p.baseline ? (p.baseline.invert ? '基线下侧（倒置）' : '基线上侧（正立）') : '—')
    + '</div>';

  html += '<div class="sec-title">② 基线 / 分界线识别</div><div class="kv">'
    + kvItem('算法', esc(b.mode_label || '—'))
    + kvItem('直线方程', `y = ${fmt(b.k, 5)} x + ${fmt(b.b)}`)
    + kvItem('倾角', b.slope_deg !== undefined && b.slope_deg !== null ? fmt(b.slope_deg) + '°' : '—')
    + kvItem('拟合 RMSE', b.rmse !== null && b.rmse !== undefined ? fmt(b.rmse) + ' px' : '—')
    + kvItem('内点', (b.n_inliers !== undefined && b.n_inliers !== null) ? `${b.n_inliers} / ${b.n_points}` : '—')
    + kvItem('质量评分', fmt(b.quality, 3))
    + '</div>';

  html += '<div class="sec-title">③ 接触线 / 接触点</div><div class="kv">'
    + kvItem('边缘算法', esc(c.mode_label || '—'))
    + kvItem('阈值策略', esc(c.threshold_label || '—'))
    + kvItem('左接触点', c.left ? `(${fmt(c.left.x, 1)}, ${fmt(c.left.y, 1)})` : '—')
    + kvItem('右接触点', c.right ? `(${fmt(c.right.x, 1)}, ${fmt(c.right.y, 1)})` : '—')
    + kvItem('接触线跨度', c.span !== undefined && c.span !== null ? fmt(c.span, 1) + ' px' : '—')
    + kvItem('轮廓弧长', c.arc_length !== undefined && c.arc_length !== null ? fmt(c.arc_length, 1) + ' px' : '—')
    + '</div>';

  html += '<div class="sec-title">④ 轮廓拟合 / 输出</div><div class="kv">'
    + kvItem('拟合模型', esc(a.method_label || '—'))
    + kvItem('左 / 右接触角', `${ang(a.left)} / ${ang(a.right)}`)
    + kvItem('平均接触角', ang(a.avg_angle))
    + kvItem('不对称度', a.asymmetry !== null && a.asymmetry !== undefined ? fmt(a.asymmetry) + '°' : '—')
    + kvItem('置信度', a.confidence !== null && a.confidence !== undefined ? (a.confidence * 100).toFixed(1) + ' %' : '—')
    + kvItem('左 / 右 RMS', `${fmt(a.left_rms)} / ${fmt(a.right_rms)} px`)
    + kvItem('基底宽度', a.base_width !== null && a.base_width !== undefined ? fmt(a.base_width, 1) + ' px' : '—')
    + kvItem('液滴高度', a.height !== null && a.height !== undefined ? fmt(a.height, 1) + ' px' : '—')
    + kvItem('Y–L 参数', a.yl ? `B=${fmt(a.yl.b_left, 3)} / λ=${fmt(a.yl.lam_left, 3)}` : '—')
    + '</div>';

  if (a.comparison && a.comparison.length) {
    html += '<div class="sec-title">各拟合模型对比</div><table class="cmp"><thead><tr>'
      + '<th>模型</th><th>左 (°)</th><th>右 (°)</th><th>平均 (°)</th><th>RMS (px)</th></tr></thead><tbody>'
      + a.comparison.map((row) => {
        const l = row.left === undefined ? row.left_angle : row.left;
        const rr = row.right === undefined ? row.right_angle : row.right;
        const av = row.avg === undefined ? row.avg_angle : row.avg;
        const best = (a.method === row.method || a.method_label === row.label) ? ' class="best"' : '';
        return `<tr${best}><td>${esc(row.label || row.method || '')}</td>`
          + `<td class="num">${fmt(l)}</td><td class="num">${fmt(rr)}</td>`
          + `<td class="num">${fmt(av)}</td><td class="num">${fmt(row.rms || row.rms_px)}</td></tr>`;
      }).join('') + '</tbody></table>';
  }

  const btns = `
    <div class="sec-title">导出（④ 输出）</div>
    <div class="toolbar">
      <button class="btn" id="expJson">导出 JSON</button>
      <button class="btn" id="expCsv">导出 CSV</button>
      <button class="btn" id="expPng">导出标注图 PNG</button>
      <button class="btn" id="expZip">导出全部过程图 ZIP</button>
      ${extExportButtons()}
    </div>`;
  $('#details').innerHTML = html + btns;

  const id = state.activeId;
  const note = () => toast('已开始下载，请在「下载」文件夹查看', 'ok', 2600);
  $('#expJson').onclick = () => { download(`/api/export/json?id=${id}`); note(); };
  $('#expCsv').onclick = () => { download(`/api/export/csv?id=${id}`); note(); };
  $('#expPng').onclick = () => { download(`/api/export/png?id=${id}`); note(); };
  $('#expZip').onclick = () => { download(`/api/export/stages.zip?id=${id}`); note(); };
  $$('#details .exp-ext').forEach((b) => {
    b.onclick = () => { download(`/api/export/ext/${b.dataset.key}?id=${id}`); note(); };
  });
}

function extExportButtons() {
  const list = (state.meta && state.meta.extensions && state.meta.extensions.export) || [];
  return list.map((r) =>
    `<button class="btn exp-ext" data-key="${esc(r.key)}" title="扩展导出：${esc(r.source)}">`
    + `${esc(r.label)}</button>`).join('');
}

/* ---------------------------------------------------------- 批量 */
async function batch() {
  if (!state.images.length) { toast('请先上传图片', 'warn'); return; }
  if (state.running) return;
  const cfg = collectParams();
  setBusy(true, cfg);
  $('#busyTitle').textContent = `正在批量分析 ${state.images.length} 张图片…`;
  try {
    const r = await api('/api/batch', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
    });
    downloadText(r.csv, 'AngleDrop_batch_result.csv');
    const okN = r.summary.filter((s) => s.ok).length;
    toast(`批量完成：${okN}/${r.count} 张成功，CSV 已下载`, okN === r.count ? 'ok' : 'warn', 5200);
    state.images.forEach((im) => { im.has_result = true; });
    renderImages();
  } catch (e) {
    toast('批量处理失败：' + e.message, 'err', 6000);
  } finally {
    setBusy(false);
  }
}

/* ---------------------------------------------------------- 大图查看 */
function openLightbox(list, index) {
  state.lb.list = list;
  state.lb.index = index || 0;
  state.lb.fit = true; state.lb.scale = 1; state.lb.x = 0; state.lb.y = 0;
  $('#lightbox').hidden = false;
  showLightboxImage();
}
function showLightboxImage() {
  const s = state.lb.list[state.lb.index];
  if (!s) return;
  $('#lbImg').src = s.url;
  $('#lbTitle').textContent = `${'①②③④'[s.step - 1]} ${STEP_NAMES[s.step] || ''} · ${s.name}`;
  $('#lbCap').textContent = `${s.desc || ''}　（${s.w}×${s.h} px）　滚轮缩放 · 拖拽平移 · ←/→ 切换 · Esc 关闭`;
  $('#lbPrev').style.visibility = state.lb.list.length > 1 ? 'visible' : 'hidden';
  $('#lbNext').style.visibility = state.lb.list.length > 1 ? 'visible' : 'hidden';
  applyTransform();
}
function navLightbox(d) {
  const n = state.lb.list.length;
  if (!n) return;
  state.lb.index = (state.lb.index + d + n) % n;
  state.lb.fit = true; state.lb.scale = 1; state.lb.x = 0; state.lb.y = 0;
  showLightboxImage();
}
function zoomBy(f) {
  state.lb.fit = false;
  state.lb.scale = Math.min(12, Math.max(0.1, state.lb.scale * f));
  applyTransform();
}
function applyTransform() {
  const img = $('#lbImg');
  if (state.lb.fit) {
    img.style.transform = '';
    $('#lbZoom').textContent = '适应';
  } else {
    img.style.transform = `translate(${state.lb.x}px, ${state.lb.y}px) scale(${state.lb.scale})`;
    $('#lbZoom').textContent = Math.round(state.lb.scale * 100) + '%';
  }
}
function closeLightbox() { $('#lightbox').hidden = true; $('#lbImg').src = ''; }

/* ---------------------------------------------------------- 启动 */
document.addEventListener('DOMContentLoaded', boot);
