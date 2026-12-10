// @entry Inspect stored results and run optional AI inference in a common viewport.
import {createFieldScene} from './field_scene.mjs';
import {createLiveHistory} from './live_history.mjs';
import {loadLatentModel, openLatentCase} from './latent_live.mjs';
import {loadLiveReference, openResultArchive} from './result_archive.mjs';
import {buildSceneCases} from './result_catalog.mjs';
import {mountCatalogue, mountPresetDetail} from './case_library.mjs';
import {averageVolumeThrough, sampleVolumeCell, streamwiseFluxDeviation} from './volume_postprocess.mjs';

const el = id => document.getElementById(id);
const controls = Object.fromEntries([
  'case-select',
  'variant', 'predict', 'play', 'replay', 'previous-frame', 'single-step', 'latest', 'frame', 'position', 'position-mm',
  'slice', 'body', 'lines', 'particles', 'grid', 'slice-opacity', 'line-density', 'time-average',
].map(id => [id, el(id)]));
const probeCoordinates = ['probe-x', 'probe-y', 'probe-z'].map(el);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
controls.particles.checked = !reducedMotion.matches;
const shell = {
  catalogue: el('catalogue'), workspacePage: el('workspace-page'), link: el('catalogue-link'),
  active: el('active-case'), theme: el('theme'), immersive: el('immersive'),
};
const themeKey = 'ai-cfd.workbench.theme';
let theme = 'dark';
try { if (localStorage.getItem(themeKey) === 'light') theme = 'light'; } catch { /* Optional storage. */ }
let immersive = false;

function setTheme(next) {
  theme = next;
  document.documentElement.dataset.theme = theme;
  shell.theme.textContent = theme === 'dark' ? '浅色' : '深色';
  shell.theme.setAttribute('aria-label', '切换' + shell.theme.textContent + '主题');
  try { localStorage.setItem(themeKey, theme); } catch { /* Optional storage. */ }
}

function setImmersive(next) {
  immersive = Boolean(next);
  document.body.toggleAttribute('data-immersive', immersive);
  shell.immersive.setAttribute('aria-pressed', String(immersive));
  shell.immersive.textContent = immersive ? '退出沉浸' : '沉浸';
  dispatchEvent(new Event('resize'));
}

const dockButtons = [...document.querySelectorAll('[data-dock]')];
const dockPanels = [...document.querySelectorAll('[data-dock-panel]')];

function setDock(id, open) {
  for (const panel of dockPanels) panel.hidden = !(open && panel.dataset.dockPanel === id);
  for (const button of dockButtons) {
    button.setAttribute('aria-expanded', String(open && button.dataset.dock === id));
  }
  if (open) el('workspace').dataset.dock = id;
  else delete el('workspace').dataset.dock;
  if (open && id === 'post') updateProbe();
}

function toggleDock(id) {
  const panel = dockPanels.find(item => item.dataset.dockPanel === id);
  if (!panel) return;
  setDock(id, panel.hidden);
}

for (const button of dockButtons) button.onclick = () => toggleDock(button.dataset.dock);
for (const button of document.querySelectorAll('[data-dock-close]')) {
  button.onclick = () => setDock('', false);
}
let dockDrag;
for (const panel of dockPanels) {
  const head = panel.querySelector('.dock-head');
  if (!head) continue;
  head.title = '拖动移动 · 双击复位';
  head.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0 || event.target.closest('button') ||
        matchMedia('(max-width: 760px)').matches) return;
    const panelRect = panel.getBoundingClientRect();
    const stageRect = el('stage').getBoundingClientRect();
    panel.style.left = panelRect.left - stageRect.left + 'px';
    panel.style.top = panelRect.top - stageRect.top + 'px';
    panel.style.right = 'auto';
    dockDrag = {panel, pointer: event.pointerId, dx: event.clientX - panelRect.left, dy: event.clientY - panelRect.top};
    head.setPointerCapture(event.pointerId);
    head.dataset.dragging = '';
  });
  head.addEventListener('pointermove', event => {
    if (!dockDrag || dockDrag.panel !== panel || dockDrag.pointer !== event.pointerId) return;
    const stageRect = el('stage').getBoundingClientRect();
    const x = Math.max(6, Math.min(stageRect.width - panel.offsetWidth - 6,
      event.clientX - stageRect.left - dockDrag.dx));
    const y = Math.max(6, Math.min(stageRect.height - panel.offsetHeight - 6,
      event.clientY - stageRect.top - dockDrag.dy));
    panel.style.left = x + 'px';
    panel.style.top = y + 'px';
    panel.style.right = 'auto';
  });
  const finishDrag = event => {
    if (!dockDrag || dockDrag.panel !== panel || dockDrag.pointer !== event.pointerId) return;
    dockDrag = undefined;
    delete head.dataset.dragging;
  };
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) head.addEventListener(type, finishDrag);
  head.addEventListener('dblclick', event => {
    if (event.target.closest('button')) return;
    panel.style.left = panel.style.top = panel.style.right = panel.style.bottom = '';
  });
}
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && el('workspace').dataset.dock) setDock('', false);
});

function showCatalogue() {
  shell.catalogue.hidden = false;
  shell.workspacePage.hidden = true;
  shell.active.hidden = true;
  shell.immersive.hidden = true;
  shell.link.textContent = '案例库';
  shell.link.setAttribute('aria-current', 'page');
  document.title = 'AI CFD 工作台';
  document.body.removeAttribute('data-workbench-active');
}

function showWorkspace() {
  shell.catalogue.hidden = true;
  shell.workspacePage.hidden = false;
  shell.active.hidden = false;
  shell.immersive.hidden = false;
  shell.link.textContent = '案例库';
  shell.link.removeAttribute('aria-current');
  document.body.setAttribute('data-workbench-active', '');
}

setTheme(theme);
shell.theme.onclick = () => setTheme(theme === 'dark' ? 'light' : 'dark');
shell.immersive.onclick = () => setImmersive(!immersive);

let descriptor, renderer, adapterInfo, inferenceApi, activeRunner, activeId;
let requested = 0, processed = 0, working = false, selectedMode = 'transient';
let volume, displayed = null, probeField = null;
let modeCases = {};
let sceneCases = {steady: [], transient: []};
let selectedType = 'transient';
let latentModelConfig, latentModel;
let selectedScene, viewMode = 'compare', referenceRenderer, referenceLoading, referenceFailure = false;
let lastCamera, lastReference, lastReferenceOptions;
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

async function openLive(ort, config) {
  if (!config.latent || !latentModelConfig) throw new Error('实时案例缺少共享高维场模型');
  latentModel ??= loadLatentModel(ort, latentModelConfig, response).catch(error => {
    latentModel = undefined;
    throw error;
  });
  return openLatentCase(ort, await latentModel, config, response, readSurface);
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
  const hasPair = Boolean(volume?.reference?.frames.has(frame));
  const viewButtons = el('view-mode').querySelectorAll('button');
  for (const button of viewButtons) {
    const value = button.dataset.value;
    button.disabled = !volume || (value === 'ai' && descriptor.referenceOnly) ||
      (value === 'reference' && !descriptor.referenceOnly && !hasPair) ||
      (value === 'difference' && (!hasPair || quantity === 'interface'));
  }
}

function syncCamera() {
  if (!referenceRenderer || !lastReference || el('reference-pane').hidden) return;
  const camera = renderer.captureCameraView();
  if (lastCamera && camera.projection === lastCamera.projection && camera.zoom === lastCamera.zoom &&
      ['position', 'rotation', 'up', 'target'].every(key => camera[key].equals(lastCamera[key]))) return;
  referenceRenderer.restoreCameraView(camera);
  lastCamera = camera;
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

function selectType(type, preferredId) {
  if (!sceneCases[type]?.length) return;
  selectedType = type;
  setPressed('mode', type);
  controls['case-select'].replaceChildren(...sceneCases[type].map(item =>
    new Option(item.descriptor.name, item.id)));
  const first = sceneCases[type].find(item => item.id === preferredId || item.descriptor.id === preferredId) ??
    sceneCases[type][0];
  if (!first) {
    status('当前服务没有此模式的模型', 'error');
    return;
  }
  selectScene(first.id);
}

function selectScene(id) {
  const scene = sceneCases[selectedType].find(item => item.id === id);
  if (!scene) return;
  descriptor = scene.descriptor;
  selectedMode = scene.runtime;
  selectedScene = id;
  controls['case-select'].value = id;
  el('case-name').textContent = descriptor.name;
  el('case-kicker').textContent = selectedMode === 'result' ?
    (selectedType === 'steady' ? 'AI CFD · 稳态归档' : 'AI CFD · 非稳态归档') :
    selectedMode === 'steady' ? 'AI CFD · 稳态预测' : 'AI CFD · 非稳态预测';
  el('case-subtitle').textContent = descriptor.detail ?? descriptor.initialLabel ?? '';
  el('dock-case-name').textContent = descriptor.name;
  el('dock-case-type').textContent = selectedMode === 'result' ?
    (selectedType === 'steady' ? '稳态归档结果' : '非稳态归档回放') :
    selectedMode === 'steady' ? '稳态 AI 预测' : '非稳态 AI 预测';
  el('dock-case-source').textContent = descriptor.model ?? '共享高维流场 + 条件扩散';
  el('dock-case-detail').textContent = descriptor.detail ?? descriptor.initialLabel ?? '—';
  const inletValue = descriptor.inlet ??
    Number(descriptor.detail?.match(/([\d.]+)\s*m\/s/)?.[1]);
  el('bc-inlet').textContent = Number.isFinite(inletValue) ? inletValue + ' m/s' : '—';
  el('bc-detail').textContent = descriptor.detail ?? descriptor.initialLabel ?? '—';
  el('solve-model').textContent = descriptor.model ?? '共享高维流场 + 条件扩散';
  el('solve-backend').textContent = selectedMode === 'result' ? '归档场 · 不执行实时推理' : 'WebGPU · 浏览器本机';
  el('solve-latent').textContent = '坐标查询 · 条件扩散修正';
  el('solve-diffusion').textContent = latentModelConfig ?
    (latentModelConfig.correctionGate ?? '条件扩散') + (Number.isFinite(latentModelConfig.gateScale) ? ' · 门控 ' + latentModelConfig.gateScale : '') : '—';
  el('solve-checkpoint').textContent = latentModelConfig?.checkpointSha256 ?
    latentModelConfig.checkpointSha256.slice(0, 16) + '…' : '—';
  shell.active.textContent = descriptor.name;
  shell.active.title = descriptor.name;
  document.title = descriptor.name + ' · AI CFD';
  for (const button of el('mode').querySelectorAll('button')) {
    const supported = sceneCases[button.dataset.value].some(item => item.id === selectedScene);
    button.disabled = !supported;
    button.title = supported ? '' : '此案例暂无该模式';
  }
  const archived = selectedMode === 'result';
  const phase = descriptor.phaseModel === 'water-air';
  const planar = descriptor.view?.planar;
  el('quantity').querySelector('[data-value="u"]').textContent = descriptor.view?.inlet_axis ? '速度 X' : '轴向 u';
  el('quantity').querySelector('[data-value="v"]').textContent = descriptor.view?.inlet_axis ? '速度 Y' : '横向 v';
  if (planar) axis = 2;
  setPressed('axis', axis);
  for (const button of el('axis').querySelectorAll('[data-value]')) button.hidden = Boolean(planar && button.dataset.value !== '2');
  el('quantity').querySelector('[data-value="w"]').hidden = Boolean(planar);
  if (planar && quantity === 'w') quantity = 'speed';
  el('inlet').textContent = descriptor.detail ?? descriptor.initialLabel ?? ('入口 ' + descriptor.inlet + ' m/s');
  el('source-name').textContent = '';
  const variants = (descriptor.variants ?? []).filter(item => item.id !== descriptor.reference);
  el('variant-picker').hidden = variants.length < 2;
  controls.variant.replaceChildren(...variants.map(item => new Option(item.name, item.id)));
  controls.variant.disabled = variants.length < 2;
  viewMode = 'compare';
  setPressed('view-mode', viewMode);
  for (const key of ['alpha', 'interface']) el('quantity').querySelector(`[data-value="${key}"]`).hidden = !phase;
  const pressureUnit = descriptor.view?.pressure_label ?? (phase ? 'Pa' : 'Cp');
  el('quantity').querySelector('[data-value="cp"]').textContent =
    pressureUnit === '归一化压力' ? pressureUnit : '压力 ' + pressureUnit;
  quantity = phase ? 'alpha' : ['alpha', 'interface'].includes(quantity) ? 'speed' : quantity;
  setPressed('quantity', quantity);
  controls.predict.textContent = selectedMode === 'transient' ? '从初态重算' : '重算';
  el('solve-predict').textContent = controls.predict.textContent;
  controls.predict.title = archived ? '此案例提供归档结果，暂无实时模型绑定' : '';
  controls.predict.disabled = true;
  el('solve-predict').disabled = true;
  controls.play.disabled = controls.frame.disabled = controls.replay.disabled = true;
  controls.position.disabled = controls['position-mm'].disabled = true;
  controls.latest.hidden = true;
  const single = selectedMode === 'steady' || descriptor.view?.times_s.length === 1;
  el('timeline').hidden = single;
  controls.replay.hidden = selectedMode !== 'transient';
  controls['previous-frame'].hidden = single;
  setPlaying(false);
  discardLiveHistory();
  volume = null;
  inspectedFrame = undefined;
  probeField = null;
  updateProbe();
  renderer.clear();
  referenceRenderer?.clear();
  el('primary-empty').hidden = true;
  el('scene').hidden = false;
  lastReference = lastReferenceOptions = lastCamera = undefined;
  el('reference-pane').hidden = true;
  el('flow-panes').classList.remove('paired');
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
  el('solve-predict').disabled = true;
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
            activeRunner = await openLive(ort, config);
          }
          activeId = config.id;
        }
        if (ticket !== requested) continue;
        const start = performance.now();
        if (mode === 'result') {
          const referenceId = config.reference;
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
          el('source-name').textContent = sourceName;
          el('dock-case-detail').textContent = config.detail ?? '';
          const comparison = meta.comparison;
          el('metric').textContent = comparison ?
            `速度误差 ${(100 * comparison.velocity_rmse_over_u).toFixed(1)}% 来流速度 · Cp RMSE ${comparison.cp_rmse.toFixed(3)}` :
            `${volume.latest + 1} 帧 · ${indices.length.toLocaleString('zh-CN')} 采样点/帧`;
          setPlaying(false);
          draw();
          status('结果就绪', 'ready');
          continue;
        }
        const {field, indices, fieldDecodeMs} = await activeRunner.predict();
        if (ticket !== requested) continue;
        const elapsed = performance.now() - start;
        const {meta} = activeRunner;
        const referenceConfig = modeCases.result.find(result => result.reference && (config.referenceId ?
          result.id === config.referenceId : config.caseSha256 && result.view.case_sha256 === config.caseSha256));
        let reference, referenceError;
        if (referenceConfig) {
          try {
            reference = await loadLiveReference(referenceConfig, {...config, meta, indices}, response, readSurface);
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
          volume.reference = materializeResult({...reference.meta, surface: meta.surface ?? reference.meta.surface,
            inlet_axis: meta.inlet_axis, inlet_sign: meta.inlet_sign}, indices, reference.read);
          if (mode === 'steady') volume.reference.fluxDeviation = streamwiseFluxDeviation(reference.read(0), indices, meta);
        }
        volume.referenceName = referenceConfig?.variants.find(item => item.id === referenceConfig.reference)?.name;
        if (mode === 'steady') {
          volume.fluxDeviation = streamwiseFluxDeviation(field, indices, meta);
        }
        if (mode === 'transient') {
          volume.history = createLiveHistory(historySize);
          void volume.history.record(field);
        }
        controls.play.disabled = mode === 'steady';
        if (!keepSlice) sliceIndices = volume.dim.map(size => Math.floor(size * 0.5));
        index = sliceIndices[axis];
        displayed = {mode, caseId: config.id, predictionMs: elapsed, fieldDecodeMs,
          checkpointSha256: latentModelConfig.checkpointSha256,
          stepSha256: latentModelConfig.stepSha256, querySha256: latentModelConfig.querySha256,
          correctionGate: latentModelConfig.correctionGate, gateScale: latentModelConfig.gateScale,
          referenceAvailable: Boolean(reference),
          ...(mode === 'steady' && {steadyReferenceAvailable: Boolean(reference)}),
          referenceError,
          fluidPoints: volume.indices.length};
        particleUpdates = 0;
        draw();
        setPlaying(false);
        if (mode !== 'steady') {
          el('metric').textContent = `预测 ${Math.round(elapsed)} ms · ${indices.length.toLocaleString('zh-CN')} 流体点/帧`;
        }
        controls.predict.disabled = mode === 'result';
        el('solve-predict').disabled = controls.predict.disabled;
        status('预测就绪', 'ready');
      } catch (error) {
        if (ticket !== requested) continue;
        controls.predict.disabled = mode === 'result';
        el('solve-predict').disabled = controls.predict.disabled;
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
  let referenceField = volume.reference?.frames.get(frame);
  const hasReference = Boolean(referenceField);
  const showCfd = viewMode === 'reference' && hasReference;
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
  const compared = volume.reference;
  if (referenceField && averageWindow && !showCfd) {
    if (compared.average?.window.lastFrame !== frame) {
      compared.average = averageVolumeThrough(compared.frames, frame);
    }
    referenceField = compared.average.field;
  }
  const reference = viewMode === 'difference' && quantity !== 'interface' ? referenceField : undefined;
  const paired = viewMode === 'compare';
  const referenceName = volume.referenceName ?? descriptor.variants?.find(item => item.id === descriptor.reference)?.name;
  const noAi = descriptor.referenceOnly;
  const unavailable = !noAi && ((viewMode === 'reference' && !hasReference) ||
    (viewMode === 'difference' && (!hasReference || quantity === 'interface')));
  el('flow-panes').classList.toggle('paired', paired);
  el('flow-panes').classList.toggle('reference-only', Boolean(noAi));
  el('reference-pane').hidden = !paired;
  el('primary-title').textContent = noAi ? '标准参考 · ' + displayed.sourceName : viewMode === 'reference' ?
    '标准参考 · ' + (referenceName ?? 'CFD') : viewMode === 'difference' ? '差值 · AI − 参考' : 'AI 预测';
  el('reference-title').textContent = noAi ? 'AI 预测' : '标准参考' + (referenceName ? ' · ' + referenceName : '');
  el('scene').hidden = unavailable;
  el('primary-empty').hidden = !unavailable;
  el('primary-empty').textContent = quantity === 'interface' && viewMode === 'difference' ?
    '气液界面无法做逐点差值，请选择体积分数' : '当前时刻暂无可对齐的参考场';
  el('reference-empty').hidden = Boolean(referenceField && referenceRenderer && !referenceFailure);
  el('reference-empty').textContent = noAi ? '此工况暂无 AI 预测' : referenceField ?
    (referenceFailure ? '参考视口载入失败，可切换到「参考」查看' : '正在载入参考视口') :
    volume.reference ? '当前时刻超出参考序列' : '此工况暂无可对齐的参考场';
  el('reference-scene').hidden = !el('reference-empty').hidden;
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
    (showCfd ? '非稳态 CFD 参考' : '非稳态 AI 预测') + ' · ' + el('time').textContent + ' · 第 ' + frame + ' / ' + volume.latest + ' 帧';
  el('field-description').textContent = description + (averageWindow ? ' · 时间平均' : '') +
    (!volume.recorded && volume.reference && !hasReference ? ' · 超出 CFD 参考时段' : '') +
    (volume.history?.failed ? ` · 本地存储不可用，仅保留最近 ${historySize} 帧` : '');
  el('field-title').textContent = showCfd ? '三维参考流场' :
    selectedType === 'steady' ? '稳态三维流场' : '非稳态三维流场';
  el('grid-info').textContent = `${dim.join(' × ')} 网格 · ${volume.indices.length.toLocaleString('zh-CN')} 流体点`;
  let maxSpeed = 0;
  for (let offset = 0; offset < current.u.length; offset += 3) {
    maxSpeed = Math.max(maxSpeed, Math.hypot(current.u[offset], current.u[offset + 1], current.u[offset + 2]));
  }
  el('stat-time').textContent = current.timeS.toFixed(3);
  el('stat-max-speed').textContent = Number(maxSpeed.toPrecision(3)).toString();
  el('stat-slice').textContent = Number((pos * 1000).toPrecision(4)).toString();
  el('stat-latency').textContent = volume.recorded || !Number.isFinite(displayed.predictionMs) ?
    (volume.recorded ? '归档' : '—') : String(Math.round(displayed.predictionMs));
  el('stat-latency-unit').hidden = volume.recorded || !Number.isFinite(displayed.predictionMs);
  const extent = meta.dims.map((count, axisIndex) =>
    Number((count * meta.spacing_m[axisIndex] * 1000).toPrecision(4))).join(' × ') + ' mm';
  el('bc-domain').textContent = `${extent} · ${meta.dims.join(' × ')} 格`;
  el('solve-backend').textContent = volume.recorded ? '归档场 · 不执行实时推理' :
    adapterInfo ? `WebGPU · ${adapterInfo.vendor} ${adapterInfo.architecture}` : 'WebGPU · 浏览器本机';
  el('dock-result-metric').textContent = el('metric').textContent || description;
  el('dock-result-latency').textContent = volume.recorded ? '归档结果' :
    Number.isFinite(displayed.predictionMs) ? Math.round(displayed.predictionMs) + ' ms' : '—';
  el('dock-result-points').textContent = volume.indices.length.toLocaleString('zh-CN');
  el('dock-result-frames').textContent = volume.latest > firstAvailableFrame() ?
    `${volume.latest + 1} 帧 · 当前第 ${frame + 1} 帧` : '单帧';
  el('dock-result-time').textContent = current.timeS.toFixed(3) + ' s';
  el('dock-result-latest').hidden = selectedMode === 'steady' || frame === volume.latest;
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
  const options = {index, axis, quantity, ...layerOptions,
    sliceOpacity: Number(controls['slice-opacity'].value) / 100,
    lineDensity: Number(controls['line-density'].value),
    tracerSubsteps: selectedMode === 'transient' ? 4 : undefined};
  const scaleField = referenceField ?? current;
  const receipt = renderer.draw(current, {...options, reference, scaleField});
  if (paired && referenceField && !referenceFailure) {
    if (!referenceRenderer && !referenceLoading) {
      el('reference-scene').hidden = false;
      referenceLoading = createFieldScene(el('reference-scene'), null).then(scene => {
        referenceRenderer = scene;
      }).catch(() => { referenceFailure = true; }).finally(update);
    }
    if (referenceRenderer) {
      const signature = JSON.stringify(options);
      if (referenceField !== lastReference || signature !== lastReferenceOptions) {
        referenceRenderer.draw(referenceField, {...options, scaleField});
        lastReference = referenceField;
        lastReferenceOptions = signature;
        lastCamera = undefined;
      }
      syncCamera();
    }
  } else lastReference = undefined;
  const [low, high] = receipt.range;
  const pressureLabel = meta.pressure_label ?? (current.alpha ? 'Pa' : 'Cp');
  const label = {
    speed: '速度 · m/s', u: (meta.inlet_axis ? 'X 速度' : '轴向速度') + ' · m/s',
    v: (meta.inlet_axis ? 'Y 速度' : '横向速度') + ' · m/s', w: '展向速度 · m/s',
    cp: {'Pa': '静压 · Pa', 'Cp': '压力系数 · Cp'}[pressureLabel] ?? pressureLabel, omega_z: '展向涡量 · s⁻¹',
    swirl: '有符号涡核旋转强度 · s⁻¹', alpha: '水体积分数 · α', interface: '气液界面 · α = 0.5',
  }[quantity];
  el('legend-title').textContent = reference ? label + ' · AI − 参考' : label;
  el('color-ramp').classList.toggle('pressure', quantity !== 'speed' || Boolean(reference));
  el('low').textContent = Number(low.toPrecision(3)).toString();
  el('high').textContent = Number(high.toPrecision(3)).toString();
  el('legend').hidden = unavailable || quantity === 'interface';
  probeField = unavailable ? null : current;
  if (el('workspace').dataset.dock === 'post') updateProbe();
  window.cfdWorkbench = {...displayed, adapter: volume.recorded ? undefined : adapterInfo, frame, quantity,
    variant: showCfd ? (volume.recorded ? descriptor.reference : 'cfd') : (displayed.variant ?? 'ai'),
    ...(selectedMode === 'steady' && {fluxDeviation: source.fluxDeviation}),
    latestFrame: volume.latest, historyFrames: volume.latest - firstAvailableFrame() + 1, frames: volume.latest + 1,
    timeS: current.timeS, slicePositionM: pos, ...receipt, particlesAnimated: particleUpdates, playing, replaying,
    fieldMode: averageWindow ? 'average' : 'instantaneous', averageWindow, difference: Boolean(reference),
    viewMode, referenceVisible: Boolean(paired && referenceField && referenceRenderer)};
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
    if (lastReference) referenceRenderer.advanceParticles(seconds);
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

for (const group of ['mode', 'view-mode', 'axis', 'quantity']) {
  el(group).addEventListener('click', event => {
    const value = event.target.closest('button')?.dataset.value;
    if (value === undefined) return;
    if (group === 'mode') {
      if (value !== selectedType && sceneCases[value]?.some(item => item.id === selectedScene)) {
        selectType(value, selectedScene);
        const route = new URL(location.href);
        route.searchParams.set('type', value);
        history.replaceState(null, '', route);
      }
      return;
    }
    setPressed(group, value);
    if (group === 'view-mode') {
      viewMode = value;
      lastCamera = undefined;
    }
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
el('solve-predict').onclick = requestPrediction;
controls['case-select'].onchange = () => {
  const id = controls['case-select'].value;
  if (!id) return;
  selectScene(id);
  const route = new URL(location.href);
  route.searchParams.set('scene', id);
  route.searchParams.set('type', selectedType);
  history.replaceState(null, '', route);
};
controls.variant.onchange = requestPrediction;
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
el('dock-result-latest').onclick = () => {
  if (!volume) return;
  cancelSeek();
  inspectHistory = false;
  void showFrame(volume.latest);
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

const query = new URLSearchParams(location.search);
const requestedScene = query.get('scene') ?? query.get('case');
const requestedPreset = query.get('preset');
if (!requestedScene && !requestedPreset) {
  showCatalogue();
  mountCatalogue({
    groups: el('case-groups'), empty: el('no-cases'),
    search: el('case-search'), status: el('library-status'), category: el('case-category'),
  });
} else if (requestedPreset) {
  showCatalogue();
  const detail = el('catalogue').querySelector('.catalogue-hero');
  detail.hidden = true;
  el('library-status').hidden = true;
  if (!await mountPresetDetail(requestedPreset, el('case-groups'))) location.replace('/');
} else {
  showWorkspace();
  try {
    const [config, scene] = await Promise.all([
      response('/workbench.json').then(r => r.json()),
      createFieldScene(el('scene'), el('navcube')),
    ]);
    modeCases = config.cases;
    sceneCases = buildSceneCases(modeCases);
    latentModelConfig = config.latentModel;
    renderer = scene;
    renderer.onFrame(syncCamera);
    const requestedType = query.get('type') ??
      (query.get('mode') === 'steady' || query.get('mode') === 'transient' ? query.get('mode') : undefined);
    const sceneType = ['steady', 'transient'].find(type =>
      sceneCases[type].some(item => item.id === requestedScene || item.descriptor.id === requestedScene));
    const type = requestedType && sceneCases[requestedType]?.some(item => !requestedScene ||
      item.id === requestedScene || item.descriptor.id === requestedScene) ? requestedType :
      sceneType ?? (sceneCases.transient.length ? 'transient' : 'steady');
    selectType(type, requestedScene);
  } catch (error) {
    status(String(error?.message ?? error), 'error');
  }
}
