// @entry Run both AI inference paths in the shared lightweight CFD 3D viewport.
import * as ort from '/ort/ort.webgpu.min.mjs';
import {openSteady} from './field_steady.mjs';
import {createFieldScene} from './field_scene.mjs';
import {createRunner} from './runtime.mjs';
import {liveControls} from './live_controls.mjs';
import {averageVolumeThrough, sampleVolumeCell} from './volume_postprocess.mjs';

const el = id => document.getElementById(id);
const controls = Object.fromEntries([
  'case', 'predict', 'play', 'frame', 'position', 'slice', 'body', 'lines', 'particles', 'grid', 'time-average',
].map(id => [id, el(id)]));
const probeCoordinates = ['probe-x', 'probe-y', 'probe-z'].map(el);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
controls.particles.checked = !reducedMotion.matches;

let descriptor, renderer, adapterInfo, activeRunner, activeId;
let requested = 0, processed = 0, working = false, selectedMode = 'transient';
let volume, displayed = null, probeField = null;
let modeCases = {};
let raf = 0, dirty = false, playing = false, clock = 0;
let inFlight, inspectHistory = false;
let frame = 0, axis = 2, index = 0, quantity = 'speed';
let particleUpdates = 0;
const historySize = 121;

async function response(path) {
  const result = await fetch(path);
  if (!result.ok) throw new Error('资源加载失败 · ' + path);
  return result;
}

async function openTransient(config) {
  const base = config.bundleUrl;
  const [manifest, meta, bytes, indexBytes] = await Promise.all([
    response(base + 'manifest.json').then(r => r.json()),
    response(base + 'view.json').then(r => r.json()),
    response(base + 'input.f32').then(r => r.arrayBuffer()),
    response(base + 'wet-indices.u32').then(r => r.arrayBuffer()),
  ]);
  const input = new Float32Array(bytes);
  const indices = new Uint32Array(indexBytes);
  const split = manifest.sites * manifest.width;
  if (
    input.length !== split + (manifest.frames - 1) * 6 ||
    indices.length !== manifest.points || meta.times_s.length !== manifest.frames
  ) throw new Error('非稳态模型的输入与显示网格不匹配');
  const timeline = liveControls(input.subarray(split), meta.times_s);
  if (!config.physicalDecoderUrl) throw new Error('模型缺少单帧物理场解码器');
  const runner = await createRunner(ort, base, manifest, {live: true, physicalDecoderUrl: config.physicalDecoderUrl});
  return {
    meta,
    async predict() {
      return {...await runner.reset(input.subarray(0, split)), indices};
    },
    advance: step => runner.advance(timeline.at(step)),
    time: timeline.time,
    dispose: runner.dispose,
  };
}

function bindVolume(meta, indices) {
  if (
    !Array.isArray(meta.dims) || meta.dims.length !== 3 ||
    !meta.dims.every(size => Number.isInteger(size) && size > 1) || !indices.length ||
    meta.origin_m?.length !== 3 || !meta.origin_m.every(Number.isFinite)
  ) throw new Error('AI 预测场的尺寸或数值异常');
  const dim = meta.dims;
  const size = dim.reduce((a, b) => a * b, 1);
  const mask = new Uint8Array(size).fill(1);
  for (const cell of indices) {
    if (!Number.isInteger(cell) || cell < 0 || cell >= size || !mask[cell]) {
      throw new Error('预测场包含无效体素');
    }
    mask[cell] = 0;
  }
  return {meta, dim, mask, indices, frames: new Map(), latest: -1};
}

function commitFrame(run, field, index, timeS) {
  const {meta, dim, mask, indices} = run;
  if (field.length !== indices.length * 4 || !field.every(Number.isFinite)) {
    throw new Error('预测场无效，已停止推进');
  }
  const u = new Float32Array(mask.length * 3), p = new Float32Array(mask.length);
  let max = 0;
  for (let i = 0; i < indices.length; i++) {
    const cell = indices[i], source = i * 4, target = cell * 3;
    const vx = field[source] * meta.velocity_scale_m_s;
    const vy = field[source + 1] * meta.velocity_scale_m_s;
    const vz = field[source + 2] * meta.velocity_scale_m_s;
    u[target] = vx; u[target + 1] = vy; u[target + 2] = vz;
    p[cell] = field[source + 3];
    max = Math.max(max, Math.hypot(vx, vy, vz));
  }
  run.frames.set(index, {meta, dim, mask, u, p, max, timeS});
  run.latest = index;
  if (run.frames.size > historySize) run.frames.delete(index - historySize);
}

function status(text, state) {
  el('status').textContent = text;
  el('status').dataset.state = state;
}

function setPressed(group, value) {
  for (const button of el(group).querySelectorAll('button[data-value]')) {
    button.setAttribute('aria-pressed', String(button.dataset.value === String(value)));
  }
}

const formatSample = value => String(Number(value.toPrecision(6)));

function updateProbe() {
  const result = el('probe-result');
  const sample = probeField && sampleVolumeCell(probeField, probeCoordinates.map(input => input.valueAsNumber));
  const state = sample?.state ?? 'unavailable';
  let text;
  if (sample?.state === 'fluid') {
    const [u, v, w] = sample.velocity.map(formatSample);
    const center = sample.center.map(formatSample).join(', ');
    text = `中心 (${center}) m · u ${u} · v ${v} · w ${w} m/s · Cp ${formatSample(sample.cp)}`;
  } else {
    text = {
      empty: '请输入 X、Y、Z', outside: '不可用 · 域外坐标', solid: '不可用 · 固体单元',
      unavailable: '暂无可查询的流场',
    }[state];
  }
  if (result.dataset.state !== state) result.dataset.state = state;
  if (result.textContent !== text) result.textContent = text;
}

function syncAverageControl() {
  const average = controls['time-average'];
  average.disabled = !volume || playing || Boolean(inFlight) || controls.predict.disabled;
  if (average.checked) return;
  el('average-window').textContent = selectedMode === 'steady' ? '稳态平均等于当前场' :
    average.disabled ? '暂停后可查看时间平均' : '从最早保留帧平均到当前检查帧';
}

function setPlaying(active) {
  playing = Boolean(active && volume && activeRunner?.advance);
  if (playing) {
    controls['time-average'].checked = false;
    volume.average = undefined;
    inspectHistory = false;
    frame = volume.latest;
    dirty = true;
  }
  syncAverageControl();
  el('play').textContent = playing ? '暂停推进' : volume?.latest > 0 ? '继续推进' : '开始推进';
  if (volume && activeRunner?.advance && !working) {
    status(playing ? '正在推进' : inFlight ? '正在暂停' : '已暂停', 'ready');
  }
  if (window.cfdWorkbench) window.cfdWorkbench.playing = playing;
  schedule();
}

function selectMode(mode) {
  selectedMode = mode;
  setPressed('mode', mode);
  controls.case.replaceChildren(...modeCases[mode].map(item => new Option(item.name, item.id)));
  const first = modeCases[mode][0];
  if (!first) {
    status('当前服务没有此模式的模型', 'error');
    return;
  }
  selectCase(first.id);
}

function selectCase(id) {
  descriptor = modeCases[selectedMode].find(item => item.id === id);
  if (!descriptor) return;
  controls.case.value = id;
  el('case-name').textContent = descriptor.name;
  el('inlet').textContent = '入口 ' + descriptor.inlet + ' m/s';
  el('model-info').textContent = descriptor.model;
  controls.predict.textContent = selectedMode === 'transient' ? '从初态重算' : '重新预测';
  controls.predict.disabled = true;
  controls.play.disabled = controls.frame.disabled = true;
  el('timeline').hidden = selectedMode === 'steady';
  el('steady-note').hidden = selectedMode !== 'steady';
  setPlaying(false);
  volume = null;
  probeField = null;
  updateProbe();
  renderer.clear();
  el('legend').hidden = true;
  el('field-description').textContent = '';
  el('metric').textContent = '';
  requestPrediction();
}

function requestPrediction() {
  requested++;
  playing = false;
  controls['time-average'].checked = false;
  status('正在预测', 'pending');
  controls.predict.disabled = true;
  controls.play.disabled = controls.frame.disabled = true;
  syncAverageControl();
  update();
  if (!working) runPredictions();
}

async function runPredictions() {
  working = true;
  try {
    while (processed < requested) {
      const ticket = requested;
      const config = descriptor;
      const mode = selectedMode;
      processed = ticket;
      try {
        await inFlight;
        if (activeId !== config.id) {
          await activeRunner?.dispose();
          activeRunner = null;
          activeId = null;
          activeRunner = mode === 'steady'
            ? await openSteady(ort, config)
            : await openTransient(config);
          activeId = config.id;
        }
        if (ticket !== requested) continue;
        const start = performance.now();
        const {field, indices, timings} = await activeRunner.predict();
        if (ticket !== requested) continue;
        const elapsed = performance.now() - start;
        volume = bindVolume(activeRunner.meta, indices);
        frame = 0;
        inspectHistory = false;
        commitFrame(volume, field, 0, activeRunner.meta.times_s[0]);
        controls.play.disabled = mode === 'steady';
        index = Math.floor(volume.dim[axis] * 0.5);
        displayed = {mode, caseId: config.id, predictionMs: elapsed,
          steadyCorrectionMs: timings?.corrector_ms,
          fluidPoints: volume.indices.length};
        particleUpdates = 0;
        draw();
        setPlaying(false);
        el('metric').textContent = '预测 ' + Math.round(elapsed) + ' ms · ' +
          volume.indices.length.toLocaleString('zh-CN') + ' 流体点/帧';
        controls.predict.disabled = false;
        status('预测就绪', 'ready');
      } catch (error) {
        if (ticket !== requested) continue;
        controls.predict.disabled = false;
        status(String(error?.message ?? error), 'error');
      }
    }
  } finally {
    working = false;
    syncAverageControl();
  }
}

function draw() {
  if (!volume) return;
  let current = volume.frames.get(frame), averageWindow = null;
  if (controls['time-average'].checked) {
    const firstFrame = volume.frames.keys().next().value;
    const cached = volume.average?.window;
    if (!cached || cached.firstFrame !== firstFrame || cached.lastFrame !== frame) {
      volume.average = averageVolumeThrough(volume.frames, frame);
    }
    current = volume.average.field;
    averageWindow = volume.average.window;
    const {startS, endS} = averageWindow;
    el('average-window').textContent = selectedMode === 'steady' ? '时间平均 · 稳态场' :
      averageWindow.firstFrame === frame ? `时间平均 · 单帧 ${formatSample(endS)} s` :
      `时间平均 · ${formatSample(startS)}–${formatSample(endS)} s`;
  } else {
    volume.average = undefined;
  }
  const {dim, meta} = current;
  controls.position.max = dim[axis] - 1;
  controls.position.value = index;
  controls.frame.min = Math.max(0, volume.latest - historySize + 1);
  controls.frame.max = volume.latest;
  controls.frame.disabled = selectedMode === 'steady' || volume.frames.size < 2 || controls.predict.disabled;
  controls.frame.value = frame;
  const pos = (meta.origin_m[axis] ?? 0) + (index + 0.5) * meta.spacing_m[axis];
  el('plane').textContent = 'XYZ'[axis] + ' ' + pos.toFixed(3) + ' m';
  el('time').textContent = current.timeS.toFixed(3) + ' s';
  const trainingEnd = meta.training_horizon_s ?? meta.times_s.at(-1);
  const description = selectedMode === 'steady' ? '稳态 AI 预测' :
    '非稳态 · ' + el('time').textContent + ' · 第 ' + frame + ' 帧' +
    (current.timeS > trainingEnd ? ' · 超出训练时段，误差可能快速放大' : '');
  el('field-description').textContent = description + (averageWindow ? ' · 时间平均' : '');
  const layerOptions = {};
  for (const key of ['slice', 'body', 'lines', 'particles', 'grid']) layerOptions[key] = controls[key].checked;
  const receipt = renderer.draw(current, {index, axis, quantity, ...layerOptions,
    tracerSubsteps: selectedMode === 'transient' ? 4 : undefined});
  const [low, high] = receipt.range;
  el('legend-title').textContent = {
    speed: '速度 · m/s', u: '轴向速度 · m/s', v: '横向速度 · m/s', cp: '压力系数 · Cp',
  }[quantity];
  el('color-ramp').classList.toggle('pressure', quantity !== 'speed');
  el('low').textContent = Number(low.toPrecision(3)).toString();
  el('high').textContent = Number(high.toPrecision(3)).toString();
  el('legend').hidden = false;
  probeField = current;
  if (!el('workspace').classList.contains('inspector-closed')) updateProbe();
  window.cfdWorkbench = {...displayed, adapter: adapterInfo, frame, quantity,
    latestFrame: volume.latest, historyFrames: volume.frames.size, frames: volume.latest + 1,
    timeS: current.timeS, ...receipt, particlesAnimated: particleUpdates, playing,
    fieldMode: averageWindow ? 'average' : 'instantaneous', averageWindow};
}

function schedule() {
  if (
    !raf && volume && !document.hidden &&
    (dirty || playing || controls.particles.checked)
  ) raf = requestAnimationFrame(animate);
}

function advanceLive() {
  const ticket = requested;
  const run = volume;
  const step = run.latest + 1;
  inFlight = (async () => {
    try {
      const {field, total_ms} = await activeRunner.advance(step);
      if (ticket !== requested || volume !== run) return;
      const postStart = performance.now();
      commitFrame(run, field, step, activeRunner.time(step));
      frame = inspectHistory ? Math.max(frame, step - historySize + 1) : step;
      draw();
      const postMs = performance.now() - postStart;
      el('metric').textContent = '单帧 ' + total_ms.toFixed(1) + ' ms · 后处理 ' +
        postMs.toFixed(1) + ' ms · ' + run.indices.length.toLocaleString('zh-CN') + ' 流体点';
      const timing = {step, inferenceMs: total_ms, postMs};
      window.cfdWorkbench.timing = timing;
      window.dispatchEvent(new CustomEvent('cfd-frame', {detail: timing}));
      if (!playing) status('已暂停', 'ready');
    } catch (error) {
      if (ticket !== requested) return;
      setPlaying(false);
      controls.play.disabled = true;
      status(String(error?.message ?? error), 'error');
    }
  })().finally(() => {
    inFlight = undefined;
    if (!playing) syncAverageControl();
    schedule();
  });
}

function animate(time) {
  raf = 0;
  if (!volume || document.hidden) { clock = 0; return; }
  const seconds = clock ? Math.min(0.04, (time - clock) / 1000) : 0;
  clock = time;
  if (playing && !inFlight && !working) advanceLive();
  if (dirty) { dirty = false; draw(); }
  if (controls.particles.checked && renderer.advanceParticles(seconds)) {
    particleUpdates++;
    if (window.cfdWorkbench) window.cfdWorkbench.particlesAnimated = particleUpdates;
  }
  schedule();
}

function update() {
  dirty = true;
  schedule();
}

for (const group of ['mode', 'axis', 'quantity']) {
  el(group).addEventListener('click', event => {
    const value = event.target.closest('button')?.dataset.value;
    if (value === undefined) return;
    if (group === 'mode') {
      if (modeCases[value]?.length && value !== selectedMode) selectMode(value);
      return;
    }
    setPressed(group, value);
    if (group === 'quantity') quantity = value;
    if (group === 'axis') {
      axis = Number(value);
      if (volume) index = Math.floor(volume.dim[axis] * 0.5);
    }
    update();
  });
}
controls.predict.onclick = requestPrediction;
controls.case.onchange = event => selectCase(event.target.value);
controls.play.onclick = () => setPlaying(!playing);
controls.frame.oninput = event => {
  setPlaying(false);
  inspectHistory = true;
  frame = Number(event.target.value);
  update();
};
controls.position.oninput = event => { index = Number(event.target.value); update(); };
controls['time-average'].onchange = () => {
  syncAverageControl();
  update();
};
for (const input of probeCoordinates) input.oninput = updateProbe;
for (const key of ['slice', 'body', 'lines', 'particles', 'grid']) controls[key].onchange = update;
el('fit').onclick = () => renderer?.reset();
el('normal').onclick = () => renderer?.faceSlice(axis);
el('inspector-toggle').onclick = () => {
  const open = el('workspace').classList.toggle('inspector-closed') === false;
  el('inspector-toggle').setAttribute('aria-expanded', String(open));
  el('inspector-toggle').textContent = open ? '收起配置' : '展开配置';
  if (open) updateProbe();
};
function syncFullscreen() {
  const active = document.fullscreenElement === el('workspace') ||
    el('workspace').classList.contains('full-viewport');
  el('fullscreen').setAttribute('aria-pressed', String(active));
  el('fullscreen').textContent = active ? '退出全屏' : '全屏';
  document.body.classList.toggle('viewport-expanded', active);
}
document.addEventListener('fullscreenchange', syncFullscreen);
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && el('workspace').classList.contains('full-viewport')) {
    el('workspace').classList.remove('full-viewport');
    syncFullscreen();
  }
});
el('fullscreen').onclick = async () => {
  if (el('workspace').classList.contains('full-viewport')) {
    el('workspace').classList.remove('full-viewport');
  } else if (document.fullscreenElement === el('workspace')) {
    await document.exitFullscreen();
  } else {
    try {
      await el('workspace').requestFullscreen();
    } catch {
      // Embedded browsers can deny fullscreen; still expand the complete workbench.
      el('workspace').classList.add('full-viewport');
    }
  }
  syncFullscreen();
};
document.addEventListener('visibilitychange', () => { clock = 0; schedule(); });

try {
  const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
  if (!adapter || adapter.info.isFallbackAdapter) throw new Error('需要可用的硬件 WebGPU');
  adapterInfo = {vendor: adapter.info.vendor, architecture: adapter.info.architecture};
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.webgpu.adapter = adapter;
  const [config, scene] = await Promise.all([
    response('/workbench.json').then(r => r.json()),
    createFieldScene(el('scene'), el('navcube')),
  ]);
  modeCases = config.cases;
  renderer = scene;
  for (const button of el('mode').querySelectorAll('button')) {
    button.disabled = !modeCases[button.dataset.value]?.length;
  }
  controls.case.disabled = false;
  selectMode(modeCases.transient.length ? 'transient' : 'steady');
} catch (error) {
  status(String(error?.message ?? error), 'error');
}
