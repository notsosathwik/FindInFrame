import { detectFaces } from '../lib/scrfd.js';
import { embedFace } from '../lib/embed.js';
import { score, dot } from '../lib/match.js';
import * as R from '../lib/ranges.js';

const VERSION = '0.1.4';
const $ = (s) => document.querySelector(s);
// Show any unexpected error on the page itself, not only in the console.
function showErr(msg) { const el = document.querySelector('#refStatus'); if (el) el.textContent = 'Error: ' + msg; console.error(msg); }
window.addEventListener('error', (e) => showErr(e.message));
window.addEventListener('unhandledrejection', (e) => showErr(e.reason && e.reason.message ? e.reason.message : String(e.reason)));
const $$ = (s) => [...document.querySelectorAll(s)];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const withTimeout = (p, ms, what) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error(`${what} took longer than ${ms / 1000}s`)), ms))]);
const S = { det: null, rec: null, ref: [], gallery: [], vurl: null, vdur: 0, results: [], sel: -1, stop: false, paused: false, scanning: false, scanned: 0, framesDone: 0, facesSeen: 0 };
const PRESETS = {
  fast: { fps: 0.5, tiles: false, detConf: 0.5, minFace: 30, topk: 5, saveT: 0.3, mergeS: 4 },
  balanced: { fps: 1, tiles: true, detConf: 0.4, minFace: 24, topk: 5, saveT: 0.28, mergeS: 4 },
  thorough: { fps: 2, tiles: true, detConf: 0.3, minFace: 16, topk: 5, saveT: 0.25, mergeS: 4 },
};

// ---------- navigation ----------
let unlocked = { ref: false, video: false, scan: false, results: false };
function go(name) {
  $$('.panel').forEach((p) => (p.hidden = p.id !== name));
  $$('.step').forEach((b) => { b.classList.toggle('on', b.dataset.go === name); b.disabled = !unlocked[b.dataset.go]; });
}
$$('.step').forEach((b) => b.addEventListener('click', () => go(b.dataset.go)));
function unlock(n) { unlocked[n] = true; $$('.step').forEach((b) => (b.disabled = !unlocked[b.dataset.go])); }

// ---------- welcome ----------
$('#devinfo').textContent = `Version ${VERSION}. Runs on your CPU in the browser; a typical frame takes about a second. For long videos, use time ranges or the Fast preset.`;
$('#agree').addEventListener('change', (e) => ($('#start').disabled = !e.target.checked));
$('#start').addEventListener('click', () => { unlock('ref'); go('ref'); loadModels().catch((e) => ($('#modelStatus').textContent = 'Could not load models: ' + e.message)); });

// ---------- models ----------
async function fetchBytes(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  $('#modelStatus').textContent = `Loading ${label}…`;
  return new Uint8Array(await r.arrayBuffer());
}
let modelsPromise = null;
function loadModels() {
  return (modelsPromise ??= (async () => {
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    const det = await fetchBytes('models/det_10g.onnx', 'face detector (17 MB)');
    const parts = [];
    for (let i = 0; i < 4; i++) parts.push(await fetchBytes(`models/w600k_r50.onnx.part${i}`, `face recognizer, part ${i + 1} of 4`));
    const rec = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let off = 0; for (const p of parts) { rec.set(p, off); off += p.length; }
    const make = (buf, eps) => ort.InferenceSession.create(buf, { executionProviders: eps });
    const selfTest = () => withTimeout((async () => {
      const blank = { data: new Uint8ClampedArray(320 * 240 * 4).fill(128), width: 320, height: 240 };
      await detectFaces(ort, S.det, blank, { thresh: 0.5 });
      await S.rec.run({ [S.rec.inputNames[0]]: new ort.Tensor('float32', new Float32Array(3 * 112 * 112), [1, 3, 112, 112]) });
    })(), 90000, 'Model self-test');
    ort.env.wasm.numThreads = 1;
    // CPU (WebAssembly) is the default: it is reliable and fast enough. WebGPU failed on some browsers, so it is opt-in via ?gpu=1
    const eps = (navigator.gpu && new URLSearchParams(location.search).has('gpu')) ? ['webgpu', 'wasm'] : ['wasm'];
    $('#modelStatus').textContent = 'Starting models…';
    try {
      S.det = await make(det, eps); S.rec = await make(rec, eps); await selfTest(); S.backend = eps[0];
    } catch (e) {
      console.warn('GPU path failed, switching to CPU (WebAssembly):', e);
      $('#modelStatus').textContent = 'GPU path failed, switching to CPU…';
      S.det = await make(det, ['wasm']); S.rec = await make(rec, ['wasm']); await selfTest(); S.backend = 'wasm';
    }
    $('#modelStatus').textContent = `Models ready (${S.backend === 'wasm' ? 'CPU mode' : 'GPU mode'}).`;
  })());
}

// ---------- frame helpers ----------
const work = $('#work'), wctx = work.getContext('2d', { willReadFrequently: true });
function imgOf(ctx, x, y, w, h) { const d = ctx.getImageData(x, y, w, h); return { data: d.data, width: w, height: h }; }
function seek(v, t) {
  return new Promise((res) => {
    if (Math.abs(v.currentTime - t) < 1e-3 && v.readyState >= 2) return res();
    const done = () => { v.removeEventListener('seeked', done); res(); };
    v.addEventListener('seeked', done); v.currentTime = Math.min(t, Math.max(0, v.duration - 0.05));
    setTimeout(done, 8000);
  });
}
function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const i = w * h; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
}
// Detect + embed every face in the canvas (optionally also on 4 upscaled tiles for small faces).
async function analyze(canvas, o) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true }), W = canvas.width, H = canvas.height;
  const found = [];
  const run = async (img, ox, oy, s) => {
    for (const f of await detectFaces(ort, S.det, img, { thresh: o.detConf })) {
      if ((f.box[2] - f.box[0]) / s < o.minFace) continue;
      found.push({ img, kps: f.kps, score: f.score, box: f.box.map((v, i) => v / s + (i % 2 ? oy : ox)) });
    }
  };
  await run(imgOf(ctx, 0, 0, W, H), 0, 0, 1);
  if (o.tiles) {
    const tw = Math.floor(W * 0.55), th = Math.floor(H * 0.55), tc = document.createElement('canvas');
    tc.width = tw * 2; tc.height = th * 2;
    const tctx = tc.getContext('2d', { willReadFrequently: true }); tctx.imageSmoothingQuality = 'high';
    for (const y0 of [0, H - th]) for (const x0 of [0, W - tw]) {
      tctx.drawImage(canvas, x0, y0, tw, th, 0, 0, tw * 2, th * 2);
      await run(imgOf(tctx, 0, 0, tc.width, tc.height), x0, y0, 2);
    }
  }
  found.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const f of found) if (!keep.some((k) => iou(k.box, f.box) > 0.4)) keep.push(f);
  for (const f of keep) { f.emb = await embedFace(ort, S.rec, f.img, f.kps); delete f.img; }
  return keep;
}
function thumbOf(canvas, box, size = 96) {
  const w = box[2] - box[0], h = box[3] - box[1], m = 0.3 * Math.max(w, h);
  const x = Math.max(0, box[0] - m), y = Math.max(0, box[1] - m), x2 = Math.min(canvas.width, box[2] + m), y2 = Math.min(canvas.height, box[3] + m);
  const c = document.createElement('canvas'); c.width = c.height = size;
  const side = Math.max(x2 - x, y2 - y);
  c.getContext('2d').drawImage(canvas, x, y, side, side, 0, 0, size, size);
  return c.toDataURL('image/jpeg', 0.8);
}
function drawFrame(src, sw, sh, maxW) {
  const k = Math.min(1, maxW / sw); work.width = Math.round(sw * k); work.height = Math.round(sh * k);
  wctx.drawImage(src, 0, 0, work.width, work.height); return work;
}

// ---------- reference ----------
$('#refFiles').addEventListener('change', async (e) => {
  const files = [...e.target.files]; e.target.value = ''; if (!files.length) return;
  try { await addReference(files); } catch (err) { console.error(err); $('#refStatus').textContent = 'Problem: ' + err.message + '. Open the browser console (Cmd+Option+J) for details.'; refreshRef(); }
});
async function addReference(files) {
  await loadModels();
  const status = $('#refStatus'); $('#refNext').disabled = true;
  for (const file of files) {
    status.textContent = `Reading ${file.name}…`;
    const url = URL.createObjectURL(file);
    const add = async (canvas) => {
      const fs = await withTimeout(analyze(canvas, { detConf: 0.7, minFace: 60, tiles: false }), 120000, 'Face analysis');
      if (!fs.length) return;
      const f = fs.sort((a, b) => (b.box[2] - b.box[0]) - (a.box[2] - a.box[0]))[0];
      S.ref.push({ emb: f.emb, thumb: thumbOf(canvas, f.box), src: file.name, off: false, flag: false });
    };
    if (file.type.startsWith('image/')) {
      status.textContent = `Detecting faces in ${file.name}…`; const bmp = await createImageBitmap(file); await add(drawFrame(bmp, bmp.width, bmp.height, 1280));
    } else {
      const v = document.createElement('video'); v.muted = true; v.src = url; v.preload = 'auto';
      await new Promise((r) => v.addEventListener('loadedmetadata', r, { once: true }));
      const n = Math.min(40, Math.max(3, Math.floor(v.duration * 2)));
      for (let i = 0; i < n; i++) {
        status.textContent = `Reading ${file.name}: frame ${i + 1} of ${n}`;
        await seek(v, (v.duration * (i + 0.5)) / n);
        if (!v.videoWidth) throw new Error(`${file.name}: this browser could not decode the video frames. Try a different clip or convert it to H.264 MP4`);
        await add(drawFrame(v, v.videoWidth, v.videoHeight, 1280));
      }
    }
    URL.revokeObjectURL(url);
  }
  status.textContent = ''; refreshRef();
}
function refreshRef(manual = false) {
  const R0 = S.ref; if (!R0.length) return;
  if (!manual) {   // dominant identity: robust centroid, flag outliers, drop near-duplicates
    let c = norm(mean(R0.map((r) => r.emb)));
    for (let i = 0; i < 5; i++) { const ok = R0.filter((r) => dot(r.emb, c) >= 0.4); if (ok.length) c = norm(mean(ok.map((r) => r.emb))); }
    const seen = [];
    for (const r of R0) {
      r.flag = dot(r.emb, c) < 0.4;
      r.dup = !r.flag && seen.some((e) => dot(e, r.emb) > 0.9);
      if (!r.flag && !r.dup) seen.push(r.emb);
      if (r.userSet === undefined) r.off = r.flag || r.dup;
    }
  }
  const use = R0.filter((r) => !r.off);
  S.gallery = use.map((r) => r.emb);
  const c = use.length ? norm(mean(use.map((r) => r.emb))) : null;
  const sims = c ? use.map((r) => dot(r.emb, c)) : [];
  $('#refStats').innerHTML = `<span>Detected <b>${R0.length}</b></span><span>Using <b>${use.length}</b></span><span>Flagged <b>${R0.filter((r) => r.flag).length}</b></span><span>Consistency <b>${sims.length ? (sims.reduce((a, b) => a + b, 0) / sims.length).toFixed(2) : '–'}</b> (want above 0.5)</span>`;
  $('#refGrid').innerHTML = '';
  R0.forEach((r, i) => {
    const b = document.createElement('button'); b.className = (r.flag ? 'flag ' : '') + (r.off ? 'off' : '');
    b.setAttribute('aria-label', `${r.off ? 'Excluded' : 'Included'} face from ${r.src}${r.flag ? ', flagged as different' : ''}. Click to toggle.`);
    b.innerHTML = `<img src="${r.thumb}" alt=""><span class="tag">${r.flag ? 'different?' : r.dup ? 'duplicate' : r.off ? 'off' : 'on'}</span>`;
    b.onclick = () => { r.off = !r.off; r.userSet = true; refreshRef(true); };
    $('#refGrid').append(b);
  });
  $('#refNext').disabled = use.length < 3;
  if (use.length < 3) $('#refStatus').textContent = 'Need at least 3 usable faces. Add more photos or clips.';
}
const mean = (a) => a[0].map((_, i) => a.reduce((s, v) => s + v[i], 0) / a.length);
const norm = (v) => { const n = Math.hypot(...v) || 1; return Float32Array.from(v, (x) => x / n); };
$('#refNext').addEventListener('click', () => { unlock('video'); go('video'); });

// ---------- video + settings ----------
$('#vidFile').addEventListener('change', (e) => {
  const f = e.target.files[0]; if (!f) return;
  if (S.vurl) URL.revokeObjectURL(S.vurl);
  S.vurl = URL.createObjectURL(f);
  const pv = $('#pv'); pv.src = S.vurl;
  pv.onloadedmetadata = () => {
    S.vdur = pv.duration;
    $('#vidMeta').innerHTML = `<span>File <b>${f.name}</b></span><span>Length <b>${R.fmtTime(pv.duration)}</b></span><span>Size <b>${pv.videoWidth}×${pv.videoHeight}</b></span><span>${(f.size / 1e9).toFixed(2)} GB</span>`;
    $('#startScan').disabled = false; updateEst();
  };
  pv.onerror = () => ($('#vidMeta').textContent = 'This browser cannot play that file. Try an H.264 MP4 (1080p or 1440p).');
});
const SETTINGS = ['fps', 'detConf', 'minFace', 'topk', 'saveT', 'mergeS'];
function cfg() {
  return { fps: +$('#fps').value, tiles: $('#tiles').checked, detConf: +$('#detConf').value, minFace: +$('#minFace').value, topk: +$('#topk').value, saveT: +$('#saveT').value, mergeS: +$('#mergeS').value, maxW: +$('#maxW').value };
}
function syncOut() { SETTINGS.forEach((k) => { const o = document.querySelector(`output[data-for=${k}]`); if (o) o.textContent = $('#' + k).value; }); }
function applyPreset(name) {
  const p = PRESETS[name]; SETTINGS.forEach((k) => ($('#' + k).value = p[k])); $('#tiles').checked = p.tiles;
  $$('.chip').forEach((c) => c.classList.toggle('on', c.dataset.preset === name)); syncOut(); updateEst();
}
$$('.chip').forEach((c) => c.addEventListener('click', () => applyPreset(c.dataset.preset)));
$$('.panel#video input, .panel#video textarea, .panel#video select').forEach((el) => el.addEventListener('input', () => { syncOut(); updateEst(); }));
function plan() {
  const mode = document.querySelector('input[name=mode]:checked').value, errs = [], D = S.vdur || Infinity;
  $('#m-ranges').hidden = mode !== 'ranges'; $('#m-around').hidden = mode !== 'around';
  let ranges = [[0, S.vdur || 0]];
  if (mode === 'ranges') { const p = R.parseRanges($('#rangesTxt').value, D); ranges = p.ranges; errs.push(...p.errors); if (!ranges.length && !errs.length) errs.push('Add at least one range.'); }
  if (mode === 'around') { const p = R.parseTimestamps($('#aroundTxt').value); errs.push(...p.errors); ranges = R.aroundTimestamps(p.times.filter((t) => t <= D), +$('#aroundWin').value || 30, D); if (!ranges.length && !errs.length) errs.push('Add at least one timestamp.'); }
  const ex = R.parseRanges($('#excludeTxt').value, D); errs.push(...ex.errors);
  ranges = R.subtract(ranges, ex.ranges);
  $('#rangeErr').textContent = errs.join(' ');
  return { ranges, errs };
}
let perFrame = null;   // measured seconds per sampled frame, refined during scans
function updateEst() {
  if (!S.vdur) return;
  const { ranges, errs } = plan(), c = cfg(), secs = R.totalSeconds(ranges), frames = Math.ceil(secs * c.fps);
  const pf = perFrame ?? (navigator.gpu ? 0.6 : 3) * (c.tiles ? 1 : 0.3);
  $('#est').innerHTML = errs.length ? 'Fix the highlighted range problem to continue.' : `Scanning <b>${R.fmtTime(secs)}</b> of video · about <b>${frames.toLocaleString()}</b> frames · estimated <b>${R.fmtTime(frames * pf)}</b> ${perFrame ? '(measured)' : '(rough guess, refined as the scan runs)'}`;
  $('#startScan').disabled = !!errs.length || !frames;
}
$$('input[name=mode]').forEach((r) => r.addEventListener('change', updateEst));

// ---------- scan ----------
$('#startScan').addEventListener('click', startScan);
$('#pauseBtn').addEventListener('click', () => { S.paused = !S.paused; $('#pauseBtn').textContent = S.paused ? 'Resume' : 'Pause'; });
$('#stopBtn').addEventListener('click', () => { S.stop = true; });
async function startScan() {
  const { ranges, errs } = plan(); if (errs.length) return;
  const c = cfg(), times = R.sampleTimes(ranges, c.fps);
  S.results = []; S.sel = -1; S.stop = false; S.paused = false; S.scanning = true; S.framesDone = 0; S.facesSeen = 0;
  unlock('scan'); go('scan'); $('#live').innerHTML = '';
  await loadModels();
  const sv = $('#sv'); sv.src = S.vurl; await new Promise((r) => (sv.readyState >= 1 ? r() : sv.addEventListener('loadedmetadata', r, { once: true })));
  const t0 = performance.now(); let best = 0;
  for (let i = 0; i < times.length && !S.stop; i++) {
    while (S.paused && !S.stop) await sleep(200);
    const t = times[i];
    await seek(sv, t);
    const cv = drawFrame(sv, sv.videoWidth, sv.videoHeight, +c.maxW);
    for (const f of await analyze(cv, c)) {
      S.facesSeen++;
      const sim = score(f.emb, S.gallery, c.topk); best = Math.max(best, sim);
      const rec = { t, sim, det: f.score, width: Math.round(f.box[2] - f.box[0]) };
      if (sim >= c.saveT) rec.thumb = thumbOf(cv, f.box);
      S.results.push(rec);
    }
    S.framesDone = i + 1;
    const el = (performance.now() - t0) / 1000; perFrame = el / S.framesDone;
    $('#prog').value = (100 * S.framesDone) / times.length;
    $('#scanInfo').innerHTML = `<span>Video time <b>${R.fmtTime(t)}</b></span><span>Frames <b>${S.framesDone}/${times.length}</b></span><span>Speed <b>${(S.framesDone / el).toFixed(2)}</b> fr/s</span><span>Faces seen <b>${S.facesSeen}</b></span><span>Best score <b>${best.toFixed(2)}</b></span><span>ETA <b>${R.fmtTime((times.length - S.framesDone) * perFrame)}</b></span>`;
    if (i % 3 === 0) renderLive();
  }
  S.scanning = false; renderLive(); showResults();
}
function topHits(c) {
  const hits = S.results.filter((r) => r.thumb && r.sim >= c.saveT).sort((a, b) => b.sim - a.sim), out = [];
  for (const h of hits) if (!out.some((o) => Math.abs(o.t - h.t) < c.mergeS)) out.push(h);
  return out;
}
function renderLive() {
  $('#live').innerHTML = '';
  for (const h of topHits(cfg()).slice(0, 12)) { const d = document.createElement('div'); d.className = 'hit'; d.innerHTML = `<img src="${h.thumb}" alt="Candidate"><div class="sc"><b>${h.sim.toFixed(2)}</b><span>${R.fmtTime(h.t)}</span></div>`; $('#live').append(d); }
}

// ---------- results ----------
function link(t) { const u = $('#srcUrl').value.trim(); return u ? `${u}${u.includes('?') ? '&' : '?'}t=${Math.floor(t)}s` : ''; }
function showResults() {
  unlock('results'); go('results');
  const rv = $('#rv'); if (rv.src !== S.vurl) rv.src = S.vurl;
  renderResults();
}
function renderResults() {
  const c = cfg(), hits = topHits(c).slice(0, 100);
  $('#resStats').innerHTML = `<span>Frames scanned <b>${S.framesDone}</b></span><span>Faces seen <b>${S.facesSeen}</b></span><span>Candidates <b>${hits.length}</b></span>`;
  $('#resGrid').innerHTML = '';
  if (!hits.length) $('#resGrid').textContent = 'No candidates above the threshold. Try a lower "Keep candidates" score, a lower detection confidence, or Thorough with Small-face mode on.';
  hits.forEach((h, i) => {
    const d = document.createElement('div'); d.className = 'hit' + (i === S.sel ? ' sel' : '');
    const l = link(h.t);
    d.innerHTML = `<img src="${h.thumb}" alt="Candidate ${i + 1}"><div class="sc"><b>${h.sim.toFixed(2)}</b><span>face ${h.width}px</span></div><button>#${i + 1} · ${R.fmtTime(h.t)}</button>${l ? `<a href="${l}" target="_blank" rel="noopener">open source</a>` : ''}`;
    d.querySelector('button').onclick = () => { S.sel = i; $('#selTitle').textContent = `Candidate #${i + 1} · ${R.fmtTime(h.t)}`; const rv = $('#rv'); rv.currentTime = Math.max(0, h.t - 2); rv.play().catch(() => {}); renderResults(); };
    $('#resGrid').append(d);
  });
  S.hits = hits;
}
$('#srcUrl').addEventListener('input', renderResults);
function download(name, text, type) { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click(); }
$('#csvBtn').addEventListener('click', () => download('findinframe-results.csv', 'rank,timestamp,seconds,score,face_px,link\n' + (S.hits || []).map((h, i) => `${i + 1},${R.fmtTime(h.t)},${h.t},${h.sim.toFixed(4)},${h.width},${link(h.t)}`).join('\n'), 'text/csv'));
$('#jsonBtn').addEventListener('click', () => download('findinframe-results.json', JSON.stringify((S.hits || []).map((h, i) => ({ rank: i + 1, timestamp: R.fmtTime(h.t), seconds: h.t, score: +h.sim.toFixed(4), face_px: h.width, link: link(h.t) })), null, 2), 'application/json'));
$('#refineBtn').addEventListener('click', () => {
  const h = (S.hits || [])[S.sel]; if (!h) return alert('Select a candidate first.');
  document.querySelector('input[name=mode][value=around]').checked = true;
  $('#aroundTxt').value = R.fmtTime(h.t); $('#aroundWin').value = 10; applyPreset('thorough'); $('#fps').value = 4; syncOut(); updateEst(); go('video');
});
applyPreset('balanced'); go('welcome');