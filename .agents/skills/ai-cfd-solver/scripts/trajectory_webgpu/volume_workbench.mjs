// @entry Inspect stored results and run optional AI inference in a common viewport.
import {openSteady} from './field_steady.mjs';
import {createFieldScene} from './field_scene.mjs';
import {createRunner} from './runtime.mjs';
import {liveControls} from './live_controls.mjs';
import {createLiveHistory} from './live_history.mjs';
import {loadSteadyReference, openResultArchive} from './result_archive.mjs';
import {loadSharedFieldDecoder} from './shared_field_decoder.mjs';
import {averageVolumeThrough, sampleVolumeCell, streamwiseFluxDeviation} from './volume_postprocess.mjs';

const el = id => document.getElementById(id);
const controls = Object.fromEntries([
  'case', 'variant', 'difference', 'predict', 'play', 'replay', 'previous-frame', 'single-step', 'latest', 'frame', 'position', 'position-mm',
  'slice', 'body', 'lines', 'particles', 'grid', 'slice-opacity', 'line-density', 'time-average',
].map(id => [id, el(id)]));
const probeCoordinates = ['probe-x', 'probe-y', 'probe-z'].map(el);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
controls.particles.checked = !reducedMotion.matches;

let descriptor, renderer, adapterInfo, inferenceApi, activeRunner, activeId;
let requested = 0, processed = 0, working = false, selectedMode = 'transient';
let volume, displayed = null, probeField = null;
let modeCases = {};
let fieldDecoder, sharedDecoder;
const sceneByMode = {};
let raf = 0, dirty = false, playing = false, replaying = false, clock = 0, replayTime = 0;
let inFlight, inspectHistory = false;
let seekTicket = 0, seeking = false, inspectedFrame;
let frame = 0, axis = 2, index = 0, quantity = 'speed';
let sliceIndices = [0, 0, 0];
let particleUpdates = 0;
const historySize = 121;

async function response(path) {
  const result = await fetch(path);
  if (!result.ok) throw new Error('资源加载失败 · ' + path);
  return result;
}

function loadInferenceApi() {
  inferenceApi ??= (async () => {
    const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
    if (!adapter || adapter.info.isFallbackAdapter) throw Error('实时预测需要硬件 WebGPU');
    adapterInfo = {vendor: adapter.info.vendor, architecture: adapter.info.architecture};
    const ort = await import('/ort/ort.webgpu.min.mjs');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = '/ort/';
    ort.env.webgpu.adapter = adapter;
    return ort;
  })().catch(error => {
    inferenceApi = undefined;
    throw error;
  });
  return inferenceApi;
}

function readSurface(bytes, {origin_m: origin, spacing_m: spacing, dims}) {
  const data = new DataView(bytes);
  const count = data.byteLength >= 84 ? data.getUint32(80, true) : 0;
  if (!count || data.byteLength !== 84 + 50 * count) throw new Error('原始 STL 三角面数据无效');
  const positions = new Float32Array(count * 9);
  for (let tri = 0; tri < count; tri++) {
    for (let j = 0; j < 9; j++) {
      const axis = j % 3;
      const value = data.getFloat32(96 + 50 * tri + 4 * j, true) - origin[axis];
      if (!Number.isFinite(value) || value < -1e-7 || value > dims[axis] * spacing[axis] + 1e-7) {
        throw new Error('原始 STL 与流场域坐标不一致');
      }
      positions[9 * tri + j] = value;
    }
  }
  return positions;
}

async function openTransient(ort, config) {
  const base = config.bundleUrl;
  const [manifest, meta, bytes, indexBytes, surfaceBytes] = await Promise.all([
    response(base + 'manifest.json').then(r => r.json()),
    response(base + 'view.json').then(r => r.json()),
    response(base + 'input.f32').then(r => r.arrayBuffer()),
    response(base + 'wet-indices.u32').then(r => r.arrayBuffer()),
    config.surfaceUrl && response(config.surfaceUrl).then(r => r.arrayBuffer()),
  ]);
  if (surfaceBytes) meta.surface = readSurface(surfaceBytes, meta);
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

async function openLive(ort, mode, config) {
  const open = mode === 'steady' ? openSteady : openTransient;
  if (!fieldDecoder) throw Error('实时预测缺少统一扩散模型');
  sharedDecoder ??= loadSharedFieldDecoder(ort, fieldDecoder).catch(error => {
    sharedDecoder = undefined;
    throw error;
  });
  const bind = await sharedDecoder;
  const runner = await open(ort, config);
  let decode;
  const live = {
    ...runner,
    async predict() {
      const result = await runner.predict();
      decode ??= bind(runner.meta, result.indices);
      const start = performance.now();
      const field = await decode(result.field);
      return {...result, field, fieldDecodeMs: performance.now() - start};
    },
  };
  if (runner.advance) {
    live.advance = async step => {
      const start = performance.now();
      const result = await runner.advance(step);
      const field = await decode(result.field);
      return {...result, field, total_ms: performance.now() - start};
    };
  }
  return live;
}

function bindVolume(meta, indices) {
  if (
    !Array.isArray(meta.dims) || meta.dims.length !== 3 ||
    !meta.dims.every(size => Number.isInteger(size) && size > 0) || !indices.length ||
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
  return {meta, dim, mask, indices, frames: new Map(), times: [], latest: -1};
}

function unpackFrame(run, field, timeS) {
  const {meta, dim, mask, indices} = run;
  const phase = meta.phase_model === 'water-air';
  const channels = phase ? 5 : 4;
  if (field.length !== indices.length * channels || !field.every(Number.isFinite)) {
    throw new Error('预测场无效，已停止推进');
  }
  const u = new Float32Array(mask.length * 3), p = new Float32Array(mask.length);
  const alpha = phase ? new Float32Array(mask.length) : undefined;
  let max = 0;
  for (let i = 0; i < indices.length; i++) {
    const cell = indices[i], source = i * channels, target = cell * 3;
    const vx = field[source] * meta.velocity_scale_m_s;
    const vy = field[source + 1] * meta.velocity_scale_m_s;
    const vz = field[source + 2] * meta.velocity_scale_m_s;
    u[target] = vx; u[target + 1] = vy; u[target + 2] = vz;
    p[cell] = field[source + 3];
    if (alpha) alpha[cell] = field[source + 4];
    max = Math.max(max, Math.hypot(vx, vy, vz));
  }
  return {meta, dim, mask, u, p, alpha, max, timeS};
}

function commitFrame(run, snapshot, index) {
  run.frames.set(index, snapshot);
  run.times[index] = snapshot.timeS;
  run.latest = index;
  if (run.history && run.frames.size > historySize) run.frames.delete(index - historySize);
}

function materializeResult(meta, indices, read) {
  const run = bindVolume(meta, indices);
  run.recorded = true;
  for (const [index, time] of meta.times_s.entries()) {
    commitFrame(run, unpackFrame(run, read(index), time), index);
  }
  return run;
}

function firstHotFrame() {
  return volume.frames.keys().next().value;
}

function firstAvailableFrame() {
  return volume.history?.failed ? firstHotFrame() : 0;
}

function cancelSeek() {
  seekTicket++;
  seeking = false;
}

async function showFrame(next) {
  const run = volume;
  const ticket = ++seekTicket;
  let field = run.frames.get(next);
  seeking = !field;
  if (seeking) {
    syncStepControl();
    syncAverageControl();
    try {
      const channels = run.meta.phase_model === 'water-air' ? 5 : 4;
      const values = await run.history.read(next, run.indices.length * channels);
      if (ticket !== seekTicket) return;
      field = unpackFrame(run, values, run.times[next]);
    } catch {
      if (ticket !== seekTicket) return;
      cancelSeek();
      setPlaying(false);
      status('无法读取此历史帧', 'error');
      update();
      return;
    }
  }
  seeking = false;
  inspectedFrame = field;
  frame = next;
  if (frame < firstHotFrame()) controls['time-average'].checked = false;
  syncAverageControl();
  update();
}

function discardLiveHistory() {
  const history = volume?.history;
  if (history) Promise.resolve(inFlight).then(() => history.dispose()).catch(() => {});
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
    const unit = probeField.meta.pressure_label || (sample.alpha === undefined ? 'Cp' : 'Pa');
    const pressure = `${unit} ${formatSample(sample.cp)}` +
      (sample.alpha === undefined ? '' : ` · 水 α ${formatSample(sample.alpha)}`);
    text = `中心 (${center}) m · u ${u} · v ${v} · w ${w} m/s · ${pressure}`;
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
  const older = volume && frame < firstHotFrame();
  average.disabled = !volume || playing || Boolean(inFlight) || working || seeking || older;
  if (average.checked) return;
  el('average-window').textContent = selectedMode === 'steady' ? '稳态平均等于当前场' :
    older ? `最近 ${historySize} 帧支持时间平均` :
    average.disabled ? '暂停后可查看时间平均' : '从可平均的最早帧到当前帧';
}

function syncStepControl() {
  const locked = !volume || playing || Boolean(inFlight) || working || seeking;
  const historical = volume?.recorded || (volume && frame < volume.latest);
  controls.replay.disabled = !volume?.history || working || Boolean(inFlight) ||
    (playing && !replaying) || (seeking && !replaying) || volume.latest <= firstAvailableFrame();
  controls['previous-frame'].disabled = locked || frame <= firstAvailableFrame();
  controls['single-step'].disabled = locked || (historical ? frame >= volume.latest : controls.play.disabled);
  controls['single-step'].textContent = historical ? '下一帧' : '单步';
  controls.difference.disabled = locked || !volume.reference || showingSteadyReference() || quantity === 'interface';
}

function showingSteadyReference() {
  return selectedMode === 'steady' && volume?.reference && controls.variant.value === 'cfd';
}

function setPlaying(active, replay = volume?.recorded) {
  const recorded = volume?.recorded;
  const wasReplaying = replaying;
  playing = Boolean(active && volume && (replay ? volume.latest > firstAvailableFrame() : activeRunner?.advance));
  replaying = playing && replay;
  clock = 0;
  if (wasReplaying || playing) cancelSeek();
  if (playing) {
    controls['time-average'].checked = false;
    volume.average = undefined;
    inspectHistory = replaying;
    if (replaying) {
      const start = frame === volume.latest ? firstAvailableFrame() : frame;
      replayTime = volume.times[start];
      if (start !== frame) void showFrame(start);
    } else {
      frame = volume.latest;
      inspectedFrame = undefined;
    }
    dirty = true;
  }
  syncAverageControl();
  syncStepControl();
  controls.play.textContent = recorded ? (playing ? '暂停' : '播放') :
    (playing && !replaying ? '暂停推进' : volume?.latest > 0 ? '继续推进' : '开始推进');
  controls.replay.textContent = replaying ? '暂停回放' : '回放历史';
  if (recorded && !working) status(playing ? '正在播放结果' : '结果就绪', 'ready');
  else if (volume && activeRunner?.advance && !working) {
    const paused = volume.latest >= volume.meta.max_preview_steps ? '已到验证时段末尾' : '已暂停';
    status(replaying ? '正在回放历史' : playing ? '正在推进' : inFlight ? '正在暂停' : paused, 'ready');
  }
  if (window.cfdWorkbench) Object.assign(window.cfdWorkbench, {playing, replaying});
  schedule();
}

function selectMode(mode) {
  selectedMode = mode;
  setPressed('mode', mode);
  controls.case.replaceChildren(...modeCases[mode].map(item => new Option(item.name, item.id)));
  const first = modeCases[mode].find(item => item.id === sceneByMode[mode]) ?? modeCases[mode][0];
  if (!first) {
    status('当前服务没有此模式的模型', 'error');
    return;
  }
  selectCase(first.id);
}

function selectCase(id) {
  descriptor = modeCases[selectedMode].find(item => item.id === id);
  if (!descriptor) return;
  sceneByMode[selectedMode] = id;
  controls.case.value = id;
  el('case-name').textContent = descriptor.name;
  const archived = selectedMode === 'result';
  const phase = descriptor.phaseModel === 'water-air';
  const planar = descriptor.view?.planar;
  if (planar) axis = 2;
  setPressed('axis', axis);
  for (const button of el('axis').querySelectorAll('[data-value]')) button.hidden = Boolean(planar && button.dataset.value !== '2');
  el('quantity').querySelector('[data-value="w"]').hidden = Boolean(planar);
  if (planar && quantity === 'w') quantity = 'speed';
  el('inlet').textContent = descriptor.detail ?? descriptor.initialLabel ?? ('入口 ' + descriptor.inlet + ' m/s');
  el('source-name').textContent = '';
  el('variant-picker').hidden = !archived;
  controls.variant.replaceChildren(...(descriptor.variants ?? []).map(item => new Option(item.name, item.id)));
  controls.variant.disabled = !archived;
  controls.difference.checked = false;
  el('difference-option').hidden = true;
  for (const key of ['alpha', 'interface']) el('quantity').querySelector(`[data-value="${key}"]`).hidden = !phase;
  const pressureUnit = descriptor.view?.pressure_label ?? (phase ? 'Pa' : 'Cp');
  el('quantity').querySelector('[data-value="cp"]').textContent =
    pressureUnit === '归一化压力' ? pressureUnit : '压力 ' + pressureUnit;
  quantity = phase ? 'alpha' : ['alpha', 'interface'].includes(quantity) ? 'speed' : quantity;
  setPressed('quantity', quantity);
  el('model-info').textContent = descriptor.model;
  controls.predict.hidden = archived;
  controls.predict.textContent = selectedMode === 'transient' ? '从初态重算' : '重新预测';
  controls.predict.disabled = true;
  controls.play.disabled = controls.frame.disabled = controls.replay.disabled = true;
  controls.position.disabled = controls['position-mm'].disabled = true;
  controls.latest.hidden = true;
  const single = selectedMode === 'steady' || descriptor.view?.times_s.length === 1;
  el('timeline').hidden = single;
  el('steady-note').hidden = !single;
  el('steady-note').textContent = archived ? '单帧结果' : '稳态流场 · 示踪粒子沿固定流场运动';
  controls.replay.hidden = selectedMode !== 'transient';
  controls['previous-frame'].hidden = single;
  setPlaying(false);
  discardLiveHistory();
  volume = null;
  inspectedFrame = undefined;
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
  cancelSeek();
  setPlaying(false);
  discardLiveHistory();
  controls['time-average'].checked = false;
  status(selectedMode === 'result' ? '正在读取结果' : '正在预测', 'pending');
  controls.predict.disabled = true;
  controls.play.disabled = controls.frame.disabled = controls.replay.disabled = true;
  if (!working) void runPredictions();
  syncAverageControl();
  syncStepControl();
  update();
}

async function runPredictions() {
  working = true;
  try {
    while (processed < requested) {
      const ticket = requested;
      const config = descriptor;
      const mode = selectedMode;
      const variant = controls.variant.value;
      processed = ticket;
      try {
        await inFlight;
        if (activeId !== config.id) {
          await activeRunner?.dispose();
          activeRunner = null;
          activeId = null;
          if (mode === 'result') activeRunner = await openResultArchive(config, response, readSurface);
          else {
            const ort = await loadInferenceApi();
            if (ticket !== requested) continue;
            activeRunner = await openLive(ort, mode, config);
          }
          activeId = config.id;
        }
        if (ticket !== requested) continue;
        const start = performance.now();
        if (mode === 'result') {
          const referenceId = config.reference !== variant ? config.reference : null;
          const [read, reference] = await Promise.all([
            activeRunner.load(variant),
            referenceId && activeRunner.load(referenceId),
          ]);
          if (ticket !== requested) continue;
          const preserve = displayed?.caseId === config.id && volume;
          const {meta, indices} = activeRunner;
          volume = materializeResult(meta, indices, read);
          if (reference) volume.reference = materializeResult(meta, indices, reference);
          if (!preserve) {
            frame = 0;
            particleUpdates = 0;
            sliceIndices = volume.dim.map(size => Math.floor(size * .5));
            index = sliceIndices[axis];
          }
          const sourceName = config.variants.find(item => item.id === variant).name;
          displayed = {mode, caseId: config.id, variant, sourceName, fluidPoints: indices.length};
          controls.play.disabled = volume.latest === 0;
          el('difference-option').hidden = !reference;
          if (!reference) controls.difference.checked = false;
          el('source-name').textContent = sourceName;
          el('model-info').textContent = config.detail ?? '';
          el('metric').textContent = `${volume.latest + 1} 帧 · ${indices.length.toLocaleString('zh-CN')} 采样点/帧`;
          setPlaying(false);
          draw();
          status('结果就绪', 'ready');
          continue;
        }
        const {field, indices, fieldDecodeMs} = await activeRunner.predict();
        if (ticket !== requested) continue;
        const elapsed = performance.now() - start;
        const {meta} = activeRunner;
        const referenceConfig = mode === 'steady' && config.caseSha256 && modeCases.result.find(result =>
          result.reference && result.view.case_sha256 === config.caseSha256);
        let reference, referenceError;
        if (referenceConfig) {
          try {
            reference = await loadSteadyReference(referenceConfig, {...config, meta, indices}, response, readSurface);
          } catch (error) {
            referenceError = error.message;
          }
        }
        if (ticket !== requested) continue;
        const keepSlice = mode === 'steady' && volume && displayed?.caseId === config.id;
        volume = bindVolume(reference ? {...meta, display_ranges: reference.meta.display_ranges} : meta, indices);
        frame = 0;
        inspectHistory = false;
        inspectedFrame = undefined;
        commitFrame(volume, unpackFrame(volume, field, meta.times_s[0]), 0);
        if (reference) {
          volume.reference = materializeResult(reference.meta, indices, reference.read);
          volume.reference.fluxDeviation = streamwiseFluxDeviation(reference.read(0), indices, meta.dims[0]);
        }
        if (mode === 'steady') {
          const previous = controls.variant.value;
          const choices = [new Option('AI 预测', 'ai')];
          if (volume.reference) choices.push(new Option('同工况 CFD 参考', 'cfd'));
          controls.variant.replaceChildren(...choices);
          controls.variant.value = choices.some(choice => choice.value === previous) ? previous : 'ai';
          controls.variant.disabled = el('variant-picker').hidden = choices.length < 2;
          el('difference-option').hidden = !reference;
          if (!reference) controls.difference.checked = false;
          volume.fluxDeviation = streamwiseFluxDeviation(field, indices, meta.dims[0]);
        }
        if (mode === 'transient') {
          volume.history = createLiveHistory(historySize);
          void volume.history.record(field);
        }
        controls.play.disabled = mode === 'steady';
        if (!keepSlice) sliceIndices = volume.dim.map(size => Math.floor(size * 0.5));
        index = sliceIndices[axis];
        displayed = {mode, caseId: config.id, predictionMs: elapsed, fieldDecodeMs,
          fieldDecoderSha256: fieldDecoder.sha256, steadyReferenceAvailable: Boolean(reference),
          referenceError,
          fluidPoints: volume.indices.length};
        particleUpdates = 0;
        draw();
        setPlaying(false);
        if (mode !== 'steady') {
          el('metric').textContent = `预测 ${Math.round(elapsed)} ms · ${indices.length.toLocaleString('zh-CN')} 流体点/帧`;
        }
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
    syncStepControl();
  }
}

function draw() {
  if (!volume) return;
  const showCfd = showingSteadyReference();
  const source = showCfd ? volume.reference : volume;
  let current = source.frames.get(frame) ?? inspectedFrame, averageWindow = null;
  if (controls['time-average'].checked) {
    const firstFrame = firstHotFrame();
    const cached = source.average?.window;
    if (!cached || cached.firstFrame !== firstFrame || cached.lastFrame !== frame) {
      source.average = averageVolumeThrough(source.frames, frame);
    }
    current = source.average.field;
    averageWindow = source.average.window;
    const {startS, endS} = averageWindow;
    el('average-window').textContent = selectedMode === 'steady' ? '时间平均 · 稳态场' :
      averageWindow.firstFrame === frame ? `时间平均 · 单帧 ${formatSample(endS)} s` :
      `时间平均 · ${formatSample(startS)}–${formatSample(endS)} s`;
  } else {
    source.average = undefined;
  }
  const compared = !showCfd && controls.difference.checked && quantity !== 'interface' ? volume.reference : null;
  let reference = compared?.frames.get(frame);
  if (reference && averageWindow) {
    if (compared.average?.window.lastFrame !== frame) {
      compared.average = averageVolumeThrough(compared.frames, frame);
    }
    reference = compared.average.field;
  }
  const {dim, meta} = current;
  controls.position.disabled = controls['position-mm'].disabled = dim[axis] === 1;
  controls.position.max = dim[axis] - 1;
  controls.position.value = index;
  controls.frame.min = firstAvailableFrame();
  controls.frame.max = volume.latest;
  controls.frame.disabled = volume.frames.size < 2 || (!volume.recorded && controls.predict.disabled);
  if (!seeking) controls.frame.value = frame;
  controls.latest.hidden = selectedMode === 'steady' || frame === volume.latest;
  controls.latest.textContent = volume.recorded ? '最后一帧' : '回到最新';
  const first = meta.origin_m[axis] + .5 * meta.spacing_m[axis];
  const pos = first + index * meta.spacing_m[axis];
  el('normal-axis').textContent = 'XYZ'[axis];
  const positionMm = controls['position-mm'];
  positionMm.min = formatSample(first * 1000);
  positionMm.max = formatSample((first + (dim[axis] - 1) * meta.spacing_m[axis]) * 1000);
  if (document.activeElement !== positionMm) positionMm.value = formatSample(pos * 1000);
  el('plane').textContent = meta.planar ? '原始二维场 · XY 平面' :
    `第 ${index + 1} / ${dim[axis]} 层 · 间距 ${formatSample(meta.spacing_m[axis] * 1000)} mm`;
  el('time').textContent = current.timeS.toFixed(3) + ' s';
  if (!seeking) controls.frame.setAttribute('aria-valuetext', `第 ${frame} 帧，${el('time').textContent}`);
  const description = volume.recorded
    ? (volume.latest ? `${el('time').textContent} · 第 ${frame + 1} / ${volume.latest + 1} 帧` : '单帧结果')
    : selectedMode === 'steady' ?
      (showCfd ? '稳态 CFD 参考' : '稳态 AI 预测') :
    '非稳态 · ' + el('time').textContent + ' · 第 ' + frame + ' / ' + volume.latest + ' 帧';
  el('field-description').textContent = description + (averageWindow ? ' · 时间平均' : '') +
    (volume.history?.failed ? ` · 本地存储不可用，仅保留最近 ${historySize} 帧` : '');
  if (selectedMode === 'steady') {
    const flux = 100 * source.fluxDeviation;
    const fluxText = Number.isFinite(flux) ? (flux < .01 ? '< 0.01%' : flux.toFixed(1) + '%') : null;
    el('metric').textContent = [
      `预测 ${Math.round(displayed.predictionMs)} ms`,
      fluxText && `当前场截面流量最大偏差 ${fluxText}`,
      displayed.referenceError,
    ].filter(Boolean).join(' · ');
  }
  const layerOptions = {};
  for (const key of ['slice', 'body', 'lines', 'particles', 'grid']) layerOptions[key] = controls[key].checked;
  const receipt = renderer.draw(current, {index, axis, quantity, reference, ...layerOptions,
    sliceOpacity: Number(controls['slice-opacity'].value) / 100,
    lineDensity: Number(controls['line-density'].value),
    tracerSubsteps: selectedMode === 'transient' ? 4 : undefined});
  const [low, high] = receipt.range;
  const pressureLabel = meta.pressure_label ?? (current.alpha ? 'Pa' : 'Cp');
  const label = {
    speed: '速度 · m/s', u: '轴向速度 · m/s', v: '横向速度 · m/s', w: '展向速度 · m/s',
    cp: {'Pa': '静压 · Pa', 'Cp': '压力系数 · Cp'}[pressureLabel] ?? pressureLabel, omega_z: '展向涡量 · s⁻¹',
    swirl: '有符号涡核旋转强度 · s⁻¹', alpha: '水体积分数 · α', interface: '气液界面 · α = 0.5',
  }[quantity];
  el('legend-title').textContent = reference ? label + ' · AI − CFD' : label;
  el('color-ramp').classList.toggle('pressure', quantity !== 'speed' || Boolean(reference));
  el('low').textContent = Number(low.toPrecision(3)).toString();
  el('high').textContent = Number(high.toPrecision(3)).toString();
  el('legend').hidden = quantity === 'interface';
  probeField = current;
  if (!el('workspace').classList.contains('inspector-closed')) updateProbe();
  window.cfdWorkbench = {...displayed, adapter: volume.recorded ? undefined : adapterInfo, frame, quantity,
    ...(selectedMode === 'steady' && {variant: showCfd ? 'cfd' : 'ai',
      fluxDeviation: source.fluxDeviation}),
    latestFrame: volume.latest, historyFrames: volume.latest - firstAvailableFrame() + 1, frames: volume.latest + 1,
    timeS: current.timeS, slicePositionM: pos, ...receipt, particlesAnimated: particleUpdates, playing, replaying,
    fieldMode: averageWindow ? 'average' : 'instantaneous', averageWindow, difference: Boolean(reference)};
  syncStepControl();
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
      const snapshot = unpackFrame(run, field, activeRunner.time(step));
      await run.history.record(field);
      if (ticket !== requested || volume !== run) return;
      commitFrame(run, snapshot, step);
      if (!inspectHistory) frame = step;
      else if (frame < firstAvailableFrame()) {
        cancelSeek();
        frame = firstAvailableFrame();
      }
      draw();
      const postMs = performance.now() - postStart;
      el('metric').textContent = '单帧 ' + total_ms.toFixed(1) + ' ms · 后处理 ' +
        postMs.toFixed(1) + ' ms · ' + run.indices.length.toLocaleString('zh-CN') + ' 流体点';
      const timing = {step, inferenceMs: total_ms, postMs};
      window.cfdWorkbench.timing = timing;
      window.dispatchEvent(new CustomEvent('cfd-frame', {detail: timing}));
      if (step >= run.meta.max_preview_steps) {
        controls.play.disabled = true;
        setPlaying(false);
        status('已到验证时段末尾', 'ready');
      } else if (!playing) status('已暂停', 'ready');
    } catch (error) {
      if (ticket !== requested) return;
      setPlaying(false);
      controls.play.disabled = true;
      status(String(error?.message ?? error), 'error');
    }
  })().finally(() => {
    inFlight = undefined;
    if (!playing) syncAverageControl();
    syncStepControl();
    schedule();
  });
  syncStepControl();
  syncAverageControl();
}

function animate(time) {
  raf = 0;
  if (!volume || document.hidden) { clock = 0; return; }
  const seconds = clock ? Math.min(0.04, (time - clock) / 1000) : 0;
  clock = time;
  if (playing && !inFlight && !working && !seeking) {
    if (!replaying) advanceLive();
    else {
      replayTime += seconds;
      let next = frame;
      while (next < volume.latest && volume.times[next + 1] <= replayTime) next++;
      if (next !== frame) void showFrame(next);
      if (frame === volume.latest) setPlaying(false);
    }
  }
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

function pausePlayback() {
  setPlaying(false);
  if (dirty) {
    dirty = false;
    draw();
  }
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
      index = sliceIndices[axis];
    }
    syncStepControl();
    update();
  });
}
controls.predict.onclick = requestPrediction;
controls.case.onchange = event => selectCase(event.target.value);
controls.variant.onchange = () => {
  if (selectedMode === 'result') requestPrediction();
  else if (selectedMode === 'steady') {
    if (showingSteadyReference()) controls.difference.checked = false;
    update();
  }
};
controls.difference.onchange = update;
controls.play.onclick = () => {
  if (volume.recorded && replaying) pausePlayback();
  else setPlaying(!playing || replaying);
};
controls.replay.onclick = () => {
  if (replaying) pausePlayback();
  else setPlaying(true, true);
};
controls['previous-frame'].onclick = () => {
  inspectHistory = true;
  void showFrame(frame - 1);
};
controls['single-step'].onclick = () => {
  if (controls['single-step'].disabled || !volume || inFlight || playing) return;
  controls['time-average'].checked = false;
  if (frame < volume.latest) {
    inspectHistory = true;
    void showFrame(frame + 1);
    return;
  }
  inspectHistory = false;
  advanceLive();
};
controls.frame.oninput = event => {
  setPlaying(false);
  inspectHistory = true;
  void showFrame(Number(event.target.value));
};
controls.latest.onclick = () => {
  if (replaying) setPlaying(false);
  cancelSeek();
  inspectHistory = false;
  void showFrame(volume.latest);
};
function selectSlice(value) {
  if (!volume) return;
  index = Math.max(0, Math.min(volume.dim[axis] - 1, value));
  sliceIndices[axis] = index;
  update();
}
controls.position.oninput = event => selectSlice(Number(event.target.value));
controls['position-mm'].onchange = event => {
  if (!volume) return;
  const input = event.target;
  const {origin_m, spacing_m} = volume.meta;
  if (Number.isFinite(input.valueAsNumber)) {
    selectSlice(Math.round((input.valueAsNumber / 1000 - origin_m[axis]) / spacing_m[axis] - .5));
  }
  input.value = formatSample((origin_m[axis] + (index + .5) * spacing_m[axis]) * 1000);
};
controls['position-mm'].onkeydown = event => {
  if (event.key === 'Enter') event.target.blur();
};
controls['slice-opacity'].oninput = event => {
  el('opacity-value').textContent = event.target.value + '%';
  update();
};
controls['line-density'].onchange = update;
controls['time-average'].onchange = () => {
  syncAverageControl();
  update();
};
for (const input of probeCoordinates) input.oninput = updateProbe;
for (const key of ['slice', 'body', 'lines', 'particles', 'grid']) controls[key].onchange = update;
el('fit').onclick = () => renderer?.reset();
el('normal').onclick = () => renderer?.faceSlice(axis, index);
el('inspector-toggle').onclick = () => {
  const open = el('workspace').classList.toggle('inspector-closed') === false;
  el('inspector-toggle').setAttribute('aria-expanded', String(open));
  el('inspector-toggle').textContent = open ? '隐藏后处理' : '显示后处理';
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

const toolbarBox = document.querySelector('.toolbar');
new ResizeObserver(() => el('workspace').style.setProperty('--bar', toolbarBox.offsetHeight + 'px')).observe(toolbarBox);

try {
  const [config, scene] = await Promise.all([
    response('/workbench.json').then(r => r.json()),
    createFieldScene(el('scene'), el('navcube')),
  ]);
  modeCases = config.cases;
  fieldDecoder = config.fieldDecoder;
  renderer = scene;
  for (const button of el('mode').querySelectorAll('button')) {
    button.disabled = !modeCases[button.dataset.value]?.length;
  }
  controls.case.disabled = false;
  selectMode(modeCases.result?.length ? 'result' : modeCases.transient.length ? 'transient' : 'steady');
} catch (error) {
  status(String(error?.message ?? error), 'error');
}
