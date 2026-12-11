// @entry Inspect stored results and run optional AI inference in a common viewport.
import {createSectionView, workbenchDimension} from './section_views.mjs';
import {createLiveHistory} from './live_history.mjs';
import {loadLatentModel, openLatentCase} from './latent_live.mjs';
import {loadLiveReference, loadPrediction, openResultArchive} from './result_archive.mjs';
import {buildSceneCases} from './result_catalog.mjs';
import {companionReference, mountCatalogue, mountPreset} from './case_library.mjs';
import {averageVolumeThrough, sampleVolumeCell, streamwiseFluxDeviation} from './volume_postprocess.mjs';
import {
  bindVolume,
  commitFrame as commitFrameRecord,
  firstAvailableFrame as firstAvailableFrameOf,
  firstHotFrame as firstHotFrameOf,
  materializeResult as materializeResultVolume,
  readSurface,
  unpackFrame,
} from './volume_frames.mjs';

const el = id => document.getElementById(id);
const controls = Object.fromEntries([
  'variant', 'predict', 'play', 'replay', 'previous-frame', 'single-step', 'latest', 'frame', 'position', 'position-mm',
  'slice', 'body', 'lines', 'particles', 'grid', 'slice-opacity', 'line-density', 'time-average',
].map(id => [id, el(id)]));
const probeCoordinates = ['probe-x', 'probe-y', 'probe-z'].map(el);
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
  el('exit-immersive').hidden = !immersive;
  dispatchEvent(new Event('resize'));
}

const dockButtons = [...document.querySelectorAll('[data-dock]')];
const dockPanels = [...document.querySelectorAll('[data-dock-panel]')];

function setDock(id, open) {
  for (const panel of dockPanels) panel.hidden = !(open && panel.dataset.dockPanel === id);
  for (const button of dockButtons) {
    const group = button.dataset.dock === 'bc' && (id === 'case' || id === 'solve');
    button.setAttribute('aria-expanded', String(open && (button.dataset.dock === id || group)));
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
function placePanel(panel, area, left, top) {
  panel.dataset.positioned = '';
  const x = Math.max(6, Math.min(area.clientWidth - panel.offsetWidth - 6, left));
  const y = Math.max(6, Math.min(area.clientHeight - panel.offsetHeight - 6, top));
  panel.style.left = x + area.scrollLeft + 'px';
  panel.style.top = y + area.scrollTop + 'px';
}

const movablePanels = [...dockPanels, el('section-probe')];
const panelAreas = new Map();
const panelResize = new ResizeObserver(() => {
  for (const [panel, area] of panelAreas) {
    if (!panel.hasAttribute('data-positioned') || !panel.offsetWidth) continue;
    placePanel(panel, area, parseFloat(panel.style.left) - area.scrollLeft,
      parseFloat(panel.style.top) - area.scrollTop);
  }
});
for (const panel of movablePanels) {
  const head = panel.querySelector(':scope > header');
  const area = panel.id === 'section-probe' ? el('section-view') : el('stage');
  panelAreas.set(panel, area);
  panelResize.observe(area);
  panelResize.observe(panel);
  head.classList.add('panel-handle');
  head.tabIndex = 0;
  head.title = '拖动或用方向键移动 · 双击或按 Home 复位';
  let drag;
  const reset = () => {
    delete panel.dataset.positioned;
    panel.style.left = panel.style.top = '';
  };
  head.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0 || event.target.closest('button')) return;
    const rect = panel.getBoundingClientRect();
    drag = {pointer: event.pointerId, x: event.clientX, y: event.clientY,
      dx: event.clientX - rect.left, dy: event.clientY - rect.top};
    head.setPointerCapture(event.pointerId);
  });
  head.addEventListener('pointermove', event => {
    if (drag?.pointer !== event.pointerId) return;
    if (!head.hasAttribute('data-dragging') && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 3) return;
    head.dataset.dragging = '';
    const rect = area.getBoundingClientRect();
    placePanel(panel, area, event.clientX - rect.left - drag.dx, event.clientY - rect.top - drag.dy);
  });
  const finish = event => {
    if (drag?.pointer !== event.pointerId) return;
    drag = undefined;
    delete head.dataset.dragging;
  };
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) head.addEventListener(type, finish);
  head.addEventListener('dblclick', event => {
    if (!event.target.closest('button')) reset();
  });
  head.addEventListener('keydown', event => {
    if (event.target !== head) return;
    const offset = {ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, -8], ArrowDown: [0, 8]}[event.key];
    if (event.key === 'Home') {
      event.preventDefault();
      reset();
    } else if (offset) {
      event.preventDefault();
      const panelRect = panel.getBoundingClientRect(), areaRect = area.getBoundingClientRect();
      placePanel(panel, area, panelRect.left - areaRect.left + offset[0], panelRect.top - areaRect.top + offset[1]);
    }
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
el('exit-immersive').onclick = () => setImmersive(false);

let descriptor, renderer, adapterInfo, inferenceApi, activeRunner, activeId;
let dimension = 3, linkedCameras = true, referenceCameraActive = false, metricText = '';
const sectionView = createSectionView(el('section-canvas'), el('section-probe-chart'),
  el('section-probe-position'), el('section-probe-values'), update);
const fieldQuantity = el('field-quantity');

function setSectionProbe(open) {
  el('section-probe').hidden = !open;
  el('section-probe-toggle').hidden = open;
  el('section-probe-toggle').setAttribute('aria-expanded', String(open));
  update();
}
el('section-probe-close').onclick = () => setSectionProbe(false);
el('section-probe-toggle').onclick = () => setSectionProbe(true);
new ResizeObserver(() => { if (dimension < 3) update(); }).observe(el('section-canvas'));

async function openVolumeScene(canvas, navCube) {
  const {createFieldScene} = await import('./field_scene.mjs');
  return createFieldScene(canvas, navCube);
}

async function ensureVolumeScene() {
  if (renderer) return;
  renderer = await openVolumeScene(el('scene'), el('navcube'));
  renderer.onFrame(() => syncCamera(false));
}
let requested = 0, processed = 0, working = false, selectedMode = 'transient';
let runRequested = false;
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

async function response(path, options) {
  const result = await fetch(path, options);
  if (!result.ok) throw new Error(options?.method === 'POST' ?
    '预测结果保存失败 · ' + await result.text() : '资源加载失败 · ' + path);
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

async function openLive(ort, config) {
  if (!config.latent || !latentModelConfig) throw new Error('实时案例缺少共享高维场模型');
  latentModel ??= loadLatentModel(ort, latentModelConfig, response).catch(error => {
    latentModel = undefined;
    throw error;
  });
  return openLatentCase(ort, await latentModel, config, response, readSurface);
}

function commitFrame(run, snapshot, index) {
  return commitFrameRecord(run, snapshot, index, {historySize});
}

function materializeResult(meta, indices, read) {
  return materializeResultVolume(meta, indices, read, {historySize});
}

function firstHotFrame() {
  return volume ? firstHotFrameOf(volume) : undefined;
}

function firstAvailableFrame() {
  return volume ? firstAvailableFrameOf(volume) : 0;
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
    const pressure = (probeField.meta.pressure_available === false ? '' : ` · ${unit} ${formatSample(sample.cp)}`) +
      (sample.alpha === undefined ? '' : ` · 水 α ${formatSample(sample.alpha)}`);
    text = `中心 (${center}) m · u ${u} · v ${v} · w ${w} m/s${pressure}`;
  } else {
    text = {
      empty: '请输入 X、Y、Z', outside: '不可用 · 域外坐标',
      solid: probeField?.meta.section_outline_m ? '此处无有效实验测点' : '不可用 · 固体单元',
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

function syncCamera(fromReference = referenceCameraActive) {
  if (dimension !== 3 || !linkedCameras || fromReference !== referenceCameraActive ||
      !referenceRenderer || !lastReference || el('reference-pane').hidden) return;
  const source = fromReference ? referenceRenderer : renderer;
  const destination = fromReference ? renderer : referenceRenderer;
  const camera = source.captureCameraView();
  if (lastCamera && camera.projection === lastCamera.projection && camera.zoom === lastCamera.zoom &&
      ['position', 'rotation', 'up', 'target'].every(key => camera[key].equals(lastCamera[key]))) return;
  lastCamera = camera;
  destination.restoreCameraView(camera);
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
  controls.play.textContent = recorded ? (playing ? '暂停回放' : '播放历史') :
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

function matchesScene(scene, id) {
  return scene.id === id || scene.descriptor.id === id || scene.aliases.includes(id);
}

function selectType(type, preferredId) {
  if (!sceneCases[type]?.length) return;
  selectedType = type;
  setPressed('mode', type);
  const scene = sceneCases[type].find(item => matchesScene(item, preferredId)) ??
    sceneCases[type][0];
  selectScene(scene);
}

function selectScene(scene) {
  descriptor = scene.descriptor;
  selectedMode = scene.runtime;
  selectedScene = scene.id;
  el('case-name').textContent = descriptor.name;
  dimension = workbenchDimension(descriptor.view);
  const workspace = el('workspace');
  workspace.dataset.dimension = dimension;
  el('case-dimension').textContent = ['', '一维', '二维', '三维'][dimension];
  const details = descriptor.detail ?? descriptor.initialLabel ?? '';
  el('case-subtitle').textContent = details;
  el('case-subtitle').title = details;
  el('field-quantity').disabled = false;
  el('section-view').hidden = dimension === 3;
  el('flow-panes').hidden = dimension < 3;
  el('navcube').hidden = dimension < 3;
  el('view-hint').hidden = dimension < 3;
  el('normal').hidden = el('camera-link').hidden = dimension < 3;
  el('slice-controls').hidden = dimension < 3;
  el('layer-controls').hidden = dimension === 1;
  el('section-title').textContent = dimension === 1 ? '沿坐标的速度剖面' : 'XY 平面 · 流场对照';
  el('section-caption').textContent = dimension === 1 ?
    '拖动剖面横线查询 · 方向键微调' : '等比例显示 · 滚轮联动缩放 · 点击查询';
  el('section-probe-title').textContent = dimension === 1 ? '剖面探针' : '探针 · 横向速度';
  el('section-probe-chart').hidden = dimension === 1 || selectedType === 'steady';
  setSectionProbe(true);
  el('dock-case-name').textContent = descriptor.name;
  el('dock-case-type').textContent = selectedMode === 'result' ?
    (selectedType === 'steady' ? '稳态归档结果' : '非稳态归档回放') :
    selectedMode === 'steady' ? '稳态 AI 预测' : '非稳态 AI 预测';
  el('dock-case-source').textContent = descriptor.referenceOnly ? descriptor.variants[0].name :
    descriptor.model ?? (selectedMode === 'result' ? '归档 AI 预测与参考场' : '共享高维流场 + 条件扩散');
  el('dock-case-detail').textContent = descriptor.detail ?? descriptor.initialLabel ?? '—';
  const inletValue = descriptor.inlet ?? descriptor.view?.velocity_scale_m_s ??
    Number(descriptor.detail?.match(/([\d.]+)\s*m\/s/)?.[1]);
  el('bc-inlet').textContent = Number.isFinite(inletValue) ? inletValue + ' m/s' : '—';
  el('bc-detail').textContent = descriptor.detail ?? descriptor.initialLabel ?? '—';
  el('solve-model').textContent = el('dock-case-source').textContent;
  el('solve-backend').textContent = selectedMode !== 'result' || descriptor.runnable ?
    'WebGPU · 浏览器本机' : '归档场';
  el('solve-latent').textContent = '坐标查询 · 条件扩散修正';
  el('solve-diffusion').textContent = latentModelConfig ?
    (latentModelConfig.correctionGate ?? '条件扩散') + (Number.isFinite(latentModelConfig.gateScale) ? ' · 门控 ' + latentModelConfig.gateScale : '') : '—';
  el('solve-checkpoint').textContent = latentModelConfig?.checkpointSha256 ?
    latentModelConfig.checkpointSha256.slice(0, 16) + '…' : '—';
  el('case-name').title = descriptor.name;
  document.title = descriptor.name + ' · AI CFD';
  const referenceLink = el('reference-benchmark');
  const referenceHref = companionReference(selectedScene);
  referenceLink.hidden = !referenceHref;
  if (referenceHref) referenceLink.href = referenceHref;
  for (const button of el('mode').querySelectorAll('button')) {
    const supported = sceneCases[button.dataset.value].some(item => item.id === selectedScene);
    button.disabled = !supported;
    button.title = supported ? '' : '此案例暂无该模式';
  }
  const archived = selectedMode === 'result';
  const couldRun = Boolean(descriptor.liveCase || descriptor.predictionUrl);
  const phase = descriptor.phaseModel === 'water-air';
  const planar = descriptor.view?.planar;
  if (planar) axis = 2;
  setPressed('axis', axis);
  for (const button of el('axis').querySelectorAll('[data-value]')) button.hidden = Boolean(planar && button.dataset.value !== '2');
  const variants = (descriptor.variants ?? []).filter(item => item.id !== descriptor.reference);
  el('variant-picker').hidden = variants.length < 2;
  controls.variant.replaceChildren(...variants.map(item => new Option(item.name, item.id)));
  controls.variant.disabled = variants.length < 2;
  viewMode = descriptor.referenceOnly ? 'reference' : descriptor.sceneId && descriptor.latent &&
    !descriptor.referenceId ? 'ai' : 'compare';
  el('view-mode').hidden = Boolean(descriptor.referenceOnly);
  el('reference-only').hidden = !descriptor.referenceOnly;
  el('reference-only').textContent = dimension === 1 ? '解析参考' : '标准参考';
  setPressed('view-mode', viewMode);
  const pressureUnit = descriptor.view?.pressure_label ?? (phase ? 'Pa' : 'Cp');
  const names = {
    speed: '速度模长', u: dimension === 1 ? '流向速度 u' : descriptor.view?.inlet_axis ? '速度 X' : '轴向 u',
    v: descriptor.view?.inlet_axis ? '速度 Y' : '横向 v', w: '展向 w',
    omega_z: '涡量 ωz', swirl: '涡核旋转强度',
    cp: pressureUnit === '归一化压力' ? pressureUnit : '压力 ' + pressureUnit,
    alpha: '水体积分数 α', interface: '三维气液界面',
  };
  const keys = dimension === 1 ? ['u'] : ['speed', 'u', 'v', 'omega_z', 'swirl'];
  if (descriptor.view?.pressure_available !== false) keys.push('cp');
  if (dimension === 3) keys.splice(3, 0, 'w');
  if (phase) keys.push(...(dimension === 3 ? ['alpha', 'interface'] : ['alpha']));
  fieldQuantity.replaceChildren(...keys.map(key => new Option(names[key], key)));
  quantity = phase ? 'alpha' : dimension === 1 ? 'u' :
    dimension === 2 && selectedMode === 'transient' ? 'omega_z' : 'speed';
  chooseQuantity(quantity);
  controls.predict.textContent = couldRun ? '运行' : dimension === 1 ? 'AI 未接入' : '运行';
  el('solve-predict').textContent = selectedMode === 'transient' ? '从初态重算' : controls.predict.textContent;
  playbackControls(selectedMode === 'result');
  controls.predict.hidden = false;
  if (dimension === 2 && quantity === 'omega_z') {
    controls.lines.checked = controls.particles.checked = false;
  } else if (dimension === 3) {
    controls.lines.checked = controls.particles.checked = false;
  }
  controls.predict.title = couldRun ?
    (archived ? '运行共享模型并覆盖此案例的 AI 结果' : '运行 AI 预测') : '此案例暂无实时模型绑定';
  controls.predict.disabled = true;
  el('solve-predict').disabled = true;
  controls.play.disabled = controls.frame.disabled = controls.replay.disabled = true;
  controls.position.disabled = controls['position-mm'].disabled = true;
  controls.latest.hidden = true;
  const single = selectedType === 'steady';
  el('timeline').hidden = single;
  controls['previous-frame'].hidden = single;
  setPlaying(false);
  discardLiveHistory();
  volume = null;
  inspectedFrame = undefined;
  probeField = null;
  updateProbe();
  renderer?.clear();
  referenceRenderer?.clear();
  sectionView.clear();
  el('primary-empty').hidden = true;
  el('scene').hidden = false;
  lastReference = lastReferenceOptions = lastCamera = undefined;
  referenceCameraActive = false;
  el('reference-pane').hidden = true;
  el('flow-panes').classList.remove('paired');
  el('legend').hidden = true;
  el('field-description').textContent = '';
  metricText = '';
  requestPrediction();
}

function requestPrediction(run = false) {
  runRequested = run;
  requested++;
  cancelSeek();
  setPlaying(false);
  discardLiveHistory();
  controls['time-average'].checked = false;
  status(run ? '正在预测' : '正在读取结果', 'pending');
  controls.predict.disabled = true;
  el('solve-predict').disabled = true;
  controls.play.disabled = controls.frame.disabled = controls.replay.disabled = true;
  if (!working) void runPredictions();
  syncAverageControl();
  syncStepControl();
  update();
}

function playbackControls(recorded) {
  const live = selectedType === 'transient' && !recorded;
  el('live-transport').hidden = !live;
  el('archive-transport').hidden = live;
  el(live ? 'live-transport' : 'archive-transport').append(controls.play);
  controls.play.classList.toggle('solver-primary', live);
  controls.replay.hidden = !live;
}

async function runPredictions() {
  working = true;
  try {
    while (processed < requested) {
      const ticket = requested;
      const config = descriptor;
      const mode = selectedMode;
      const variant = controls.variant.value;
      const liveCase = config.liveCase ?? (config.predictionUrl && config);
      const overwrite = Boolean(runRequested && liveCase);
      processed = ticket;
      try {
        await inFlight;
        if (ticket !== requested) continue;
        const saved = !overwrite && liveCase ? await loadPrediction(liveCase, response, readSurface) : null;
        if (ticket !== requested) continue;
        if (!overwrite && !saved && config.sceneId && config.latent) {
          status('点击「运行」生成该模式的第一份 AI 结果', 'idle');
          continue;
        }
        const readArchive = mode === 'result' && !overwrite && !saved;
        const runnerConfig = readArchive ? config : liveCase;
        if (saved) {
          await activeRunner?.dispose();
          activeRunner = null;
          activeId = null;
        }
        if (!saved && activeId !== runnerConfig.id) {
          await activeRunner?.dispose();
          activeRunner = null;
          activeId = null;
          if (readArchive) activeRunner = await openResultArchive(config, response, readSurface);
          else {
            const ort = await loadInferenceApi();
            if (ticket !== requested) continue;
            activeRunner = await openLive(ort, runnerConfig);
          }
          activeId = runnerConfig.id;
        }
        if (ticket !== requested) continue;
        if (dimension === 3) await ensureVolumeScene();
        if (ticket !== requested) continue;
        const start = performance.now();
        if (readArchive) {
          const referenceId = config.reference;
          const [read, reference] = await Promise.all([
            activeRunner.load(variant),
            referenceId && activeRunner.load(referenceId),
          ]);
          if (ticket !== requested) continue;
          const preserve = displayed?.caseId === config.id && volume;
          const {meta, indices} = activeRunner;
          const nextVolume = materializeResult(meta, indices, read);
          if (reference) nextVolume.reference = materializeResult(meta, indices, reference);
          let referenceNote;
          if (dimension === 1 && nextVolume.latest > 0) {
            const steady = sceneCases.steady.find(item => item.id === selectedScene)?.descriptor;
            if (steady?.referenceOnly) {
              try {
                const replay = await openResultArchive(steady, response, readSurface);
                if (['dims', 'origin_m', 'spacing_m'].every(key =>
                  meta[key].every((value, i) => replay.meta[key][i] === value)) &&
                  replay.indices.length === indices.length && replay.indices.every((value, i) => value === indices[i])) {
                  const readSteady = await replay.load(steady.variants[0].id);
                  nextVolume.steadyProfile = unpackFrame(nextVolume, readSteady(0), replay.meta.times_s[0]);
                }
                replay.dispose();
              } catch (error) {
                if (ticket !== requested) continue;
                referenceNote = '稳态参考不可用 · ' + error.message;
              }
            }
          }
          if (ticket !== requested) continue;
          volume = nextVolume;
          playbackControls(true);
          if (!preserve) {
            frame = 0;
            particleUpdates = 0;
            sliceIndices = volume.dim.map(size => Math.floor(size * .5));
            index = sliceIndices[axis];
          }
          const sourceName = config.variants.find(item => item.id === variant).name;
          displayed = {mode, caseId: config.id, variant, sourceName, fluidPoints: indices.length};
          controls.play.disabled = volume.latest === 0;
          el('dock-case-detail').textContent = config.detail ?? '';
          const comparison = meta.comparison;
          metricText = comparison ?
            `速度误差 ${(100 * comparison.velocity_rmse_over_u).toFixed(1)}% 来流速度` +
              (Number.isFinite(comparison.cp_rmse) ? ` · Cp RMSE ${comparison.cp_rmse.toFixed(3)}` : '') :
            referenceNote || `${volume.latest + 1} 帧 · ${indices.length.toLocaleString('zh-CN')} 采样点/帧`;
          setPlaying(false);
          draw();
          status('结果就绪', 'ready');
          continue;
        }
        const {field, indices, fieldDecodeMs} = saved ?
          {field: saved.read(0), indices: saved.indices} : await activeRunner.predict();
        if (ticket !== requested) continue;
        const {meta} = saved ?? activeRunner;
        const referenceConfig = config.reference ? config : modeCases.result.find(result =>
          result.reference && result.id === runnerConfig.referenceId);
        let reference, referenceError;
        if (referenceConfig?.reference) {
          try {
            reference = await loadLiveReference(referenceConfig, {...runnerConfig, meta, indices}, response, readSurface);
          } catch (error) {
            referenceError = error.message;
          }
        }
        if (ticket !== requested) continue;
        let read = saved?.read;
        const keepSlice = selectedType === 'steady' && volume && displayed?.caseId === config.id;
        const displayMeta = reference ? {...meta, display_ranges: reference.meta.display_ranges} : meta;
        const finalizeVolume = nextVolume => {
          volume = nextVolume;
          if (reference) {
            volume.reference = materializeResult({...reference.meta, surface: meta.surface ?? reference.meta.surface,
              inlet_axis: meta.inlet_axis, inlet_sign: meta.inlet_sign}, indices, reference.read);
            if (selectedType === 'steady') volume.reference.fluxDeviation = streamwiseFluxDeviation(reference.read(0), indices, meta);
          }
          volume.referenceName = runnerConfig.referenceAverage && reference ? 'COMSOL 时均参考' :
            referenceConfig?.variants.find(item => item.id === referenceConfig.reference)?.name;
          if (selectedType === 'steady') {
            volume.fluxDeviation = streamwiseFluxDeviation(field, indices, meta);
          }
          if (!read && mode === 'transient') {
            volume.history = createLiveHistory(historySize);
          }
          controls.play.disabled = selectedType === 'steady';
          if (!keepSlice) sliceIndices = volume.dim.map(size => Math.floor(size * 0.5));
          index = sliceIndices[axis];
          displayed = {mode, caseId: config.id, predictionMs: saved ? undefined : performance.now() - start, fieldDecodeMs,
            checkpointSha256: latentModelConfig.checkpointSha256,
            stepSha256: latentModelConfig.stepSha256, querySha256: latentModelConfig.querySha256,
            correctionGate: latentModelConfig.correctionGate, gateScale: latentModelConfig.gateScale,
            referenceAvailable: Boolean(reference),
            ...(selectedType === 'steady' && {steadyReferenceAvailable: Boolean(reference)}),
            referenceError,
            fluidPoints: volume.indices.length,
            ...(overwrite && {overwritten: true}), persisted: Boolean(read)};
          particleUpdates = 0;
        };

        if (overwrite) {
          const fields = new Float32Array(field.length * runnerConfig.predictionFrames);
          fields.set(field);
          const nextVolume = bindVolume(displayMeta, indices);
          finalizeVolume(nextVolume);
          playbackControls(false);
          frame = 0;
          inspectHistory = false;
          inspectedFrame = undefined;
          commitFrame(volume, unpackFrame(volume, field, meta.times_s[0]), 0);
          void volume.history?.record(field);
          draw();
          status(`已预测第 1 / ${runnerConfig.predictionFrames} 帧`, 'pending');
          let pending = runnerConfig.predictionFrames > 1 ? activeRunner.advance() : null;
          for (let step = 1; step < runnerConfig.predictionFrames; step++) {
            if (ticket !== requested) break;
            const next = await pending;
            if (ticket !== requested) break;
            pending = step + 1 < runnerConfig.predictionFrames ? activeRunner.advance() : null;
            fields.set(next.field, step * field.length);
            commitFrame(volume, unpackFrame(volume, next.field, activeRunner.time(step)), step);
            void volume.history?.record(next.field);
            frame = step;
            inspectHistory = false;
            draw();
            syncStepControl();
            syncAverageControl();
            metricText = `已预测 ${step + 1} / ${runnerConfig.predictionFrames} 帧 · ${indices.length.toLocaleString('zh-CN')} 流体点/帧`;
            el('dock-result-metric').textContent = metricText;
            status(`正在预测第 ${step + 1} / ${runnerConfig.predictionFrames} 帧`, 'pending');
            await new Promise(resolve => requestAnimationFrame(() => resolve()));
          }
          if (ticket !== requested) continue;
          await response(runnerConfig.predictionUrl, {
            method: 'POST', headers: {'content-type': 'application/octet-stream'}, body: fields,
          });
          read = index => fields.subarray(index * field.length, (index + 1) * field.length);
          volume.recorded = true;
          playbackControls(true);
          displayed = {...displayed, persisted: true};
          setPlaying(false);
          metricText = `预测完成 ${runnerConfig.predictionFrames} 帧 · ${indices.length.toLocaleString('zh-CN')} 流体点/帧`;
          status('预测就绪 · 已覆盖 AI 结果', 'ready');
          draw();
          continue;
        }

        if (ticket !== requested) continue;
        const nextVolume = read ? materializeResult(displayMeta, indices, read) : bindVolume(displayMeta, indices);
        finalizeVolume(nextVolume);
        playbackControls(Boolean(read));
        frame = 0;
        inspectHistory = false;
        inspectedFrame = undefined;
        if (!read) commitFrame(volume, unpackFrame(volume, field, meta.times_s[0]), 0);
        if (!read && mode === 'transient') {
          void volume.history?.record(field);
        }
        draw();
        setPlaying(false);
        if (selectedType !== 'steady') {
          metricText = `${saved ? '上次预测' : `预测 ${Math.round(displayed.predictionMs)} ms`} · ${indices.length.toLocaleString('zh-CN')} 流体点/帧`;
        }
        status('预测就绪', 'ready');
      } catch (error) {
        if (ticket !== requested) continue;
        status(String(error?.message ?? error), 'error');
      }
    }
  } finally {
    working = false;
    controls.predict.disabled = !(descriptor.liveCase || descriptor.predictionUrl);
    el('solve-predict').disabled = controls.predict.disabled;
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
  const extent = meta.dims.map((count, axisIndex) =>
    Number((count * meta.spacing_m[axisIndex] * 1000).toPrecision(4))).join(' × ') + ' mm';
  el('bc-domain').textContent = `${extent} · ${meta.dims.join(' × ')} 格`;
  el('solve-backend').textContent = volume.recorded ? '归档场 · 不执行实时推理' :
    adapterInfo ? `WebGPU · ${adapterInfo.vendor} ${adapterInfo.architecture}` : 'WebGPU · 浏览器本机';
  el('dock-result-latency').textContent = volume.recorded ? '归档结果' :
    Number.isFinite(displayed.predictionMs) ? Math.round(displayed.predictionMs) + ' ms' : '—';
  el('dock-result-points').textContent = volume.indices.length.toLocaleString('zh-CN');
  el('dock-result-frames').textContent = volume.latest > firstAvailableFrame() ?
    `${volume.latest + 1} 帧 · 当前第 ${frame + 1} 帧` : '单帧';
  el('dock-result-time').textContent = current.timeS.toFixed(3) + ' s';
  el('dock-result-slice').parentElement.hidden = dimension !== 3;
  el('dock-result-slice').textContent = 'XYZ'[axis] + ' = ' + formatSample(pos) + ' m';
  el('dock-result-latest').hidden = selectedMode === 'steady' || frame === volume.latest;
  if (selectedType === 'steady' && (!volume.recorded || displayed.persisted)) {
    const flux = 100 * source.fluxDeviation;
    const fluxText = Number.isFinite(flux) ? (flux < .01 ? '< 0.01%' : flux.toFixed(1) + '%') : null;
    metricText = [
      Number.isFinite(displayed.predictionMs) ? `预测 ${Math.round(displayed.predictionMs)} ms` : '上次预测',
      fluxText && `当前场截面流量最大偏差 ${fluxText}`,
      displayed.referenceError,
    ].filter(Boolean).join(' · ');
  }
  el('dock-result-metric').textContent = metricText || description;
  const layerOptions = {};
  for (const key of ['slice', 'body', 'lines', 'particles', 'grid']) layerOptions[key] = controls[key].checked;
  const options = {index, axis, quantity, ...layerOptions,
    sliceOpacity: Number(controls['slice-opacity'].value) / 100,
    lineDensity: Number(controls['line-density'].value),
    tracerSubsteps: selectedMode === 'transient' ? 4 : undefined};
  const scaleField = referenceField ?? current;
  const pressureLabel = meta.pressure_label ?? (current.alpha ? 'Pa' : 'Cp');
  const label = {
    speed: '速度模长 · m/s', u: (dimension === 1 ? '流向速度 u' : meta.inlet_axis ? 'X 速度' : '轴向速度') + ' · m/s',
    v: (meta.inlet_axis ? 'Y 速度' : '横向速度') + ' · m/s', w: '展向速度 · m/s',
    cp: {'Pa': '静压 · Pa', 'Cp': '压力系数 · Cp'}[pressureLabel] ?? pressureLabel, omega_z: '展向涡量 · s⁻¹',
    swirl: '有符号涡核旋转强度 · s⁻¹', alpha: '水体积分数 · α', interface: '气液界面 · α = 0.5',
  }[quantity];
  let receipt;
  if (dimension < 3) {
    const mode = noAi || showCfd ? 'reference' : reference ? 'difference' : 'ai';
    el('section-title').textContent = dimension === 1 ?
      (quantity === 'cp' ? '沿高度的压力剖面' : '沿高度的速度剖面') : 'XY 平面';
    receipt = sectionView.draw({
      dimension, current, run: volume, frame, primary: mode,
      pair: paired ? referenceField : undefined, unavailable,
      missingPair: paired && !referenceField && !noAi,
      primaryName: mode === 'reference' ?
        (showCfd ? referenceName : displayed.sourceName) ?? '标准参考' :
        mode === 'difference' ? '差值 · AI − 参考' : 'AI 预测',
      referenceName: referenceName ? '标准参考 · ' + referenceName : '标准参考',
      steadyProfile: volume.steadyProfile, quantityLabel: label, unit: quantity === 'cp' ? pressureLabel : 'm/s',
      options: {...options, reference, scaleField},
    });
  } else {
    receipt = renderer.draw(current, {...options, reference, scaleField});
    if (paired && referenceField && !referenceFailure) {
      if (!referenceRenderer && !referenceLoading) {
        el('reference-scene').hidden = false;
        referenceLoading = openVolumeScene(el('reference-scene'), null).then(scene => {
          referenceRenderer = scene;
          scene.onFrame(() => syncCamera(true));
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
  }
  const [low, high] = receipt.range;
  el('legend-title').textContent = reference ? label + ' · AI − 参考' : label;
  const ramp = el('color-ramp');
  ramp.classList.toggle('pressure', quantity !== 'speed' || Boolean(reference));
  ramp.style.background = receipt.palette ?
    'linear-gradient(90deg,' + receipt.palette.map(color => 'rgb(' + color.join(',') + ')').join(',') + ')' : '';
  el('low').textContent = Number(low.toPrecision(3)).toString();
  el('high').textContent = Number(high.toPrecision(3)).toString();
  el('legend').hidden = dimension === 1 || unavailable || quantity === 'interface';
  probeField = unavailable ? null : current;
  if (el('workspace').dataset.dock === 'post') updateProbe();
  window.cfdWorkbench = {...displayed, adapter: volume.recorded ? undefined : adapterInfo, frame, quantity,
    variant: showCfd ? (volume.recorded ? descriptor.reference : 'cfd') : (displayed.variant ?? 'ai'),
    ...(selectedMode === 'steady' && {fluxDeviation: source.fluxDeviation}),
    latestFrame: volume.latest, historyFrames: volume.latest - firstAvailableFrame() + 1, frames: volume.latest + 1,
    timeS: current.timeS, slicePositionM: pos, ...receipt, particlesAnimated: particleUpdates, playing, replaying,
    fieldMode: averageWindow ? 'average' : 'instantaneous', averageWindow, difference: Boolean(reference),
    dimension, viewMode, referenceVisible: Boolean(paired && referenceField && (dimension === 2 || referenceRenderer))};
  syncStepControl();
}

function schedule() {
  if (
    !raf && volume && !document.hidden &&
    (dirty || playing || dimension > 1 && controls.particles.checked)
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
      metricText = '单帧 ' + total_ms.toFixed(1) + ' ms · 后处理 ' +
        postMs.toFixed(1) + ' ms · ' + run.indices.length.toLocaleString('zh-CN') + ' 流体点';
      el('dock-result-metric').textContent = metricText;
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
  const view = dimension === 3 ? renderer : sectionView;
  if (dimension > 1 && controls.particles.checked && view?.advanceParticles(seconds)) {
    if (dimension === 3 && lastReference) referenceRenderer.advanceParticles(seconds);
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

function chooseQuantity(value) {
  quantity = value;
  fieldQuantity.value = value;
  if (value === 'interface' && viewMode === 'difference') {
    viewMode = 'compare';
    setPressed('view-mode', viewMode);
  }
  syncStepControl();
  update();
}
fieldQuantity.onchange = () => chooseQuantity(fieldQuantity.value);

for (const group of ['mode', 'view-mode', 'axis']) {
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
    if (group === 'axis') {
      axis = Number(value);
      index = sliceIndices[axis];
    }
    syncStepControl();
    update();
  });
}
controls.predict.onclick = el('solve-predict').onclick = () => requestPrediction(true);
controls.variant.onchange = () => requestPrediction();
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
for (const [id, reference] of [['scene', false], ['reference-scene', true], ['navcube', false]]) {
  for (const event of ['pointerdown', 'wheel']) {
    el(id).addEventListener(event, () => {
      referenceCameraActive = reference;
      lastCamera = undefined;
    }, {passive: true, capture: true});
  }
}
el('fit').onclick = () => {
  if (dimension < 3) sectionView.resetZoom();
  else {
    referenceCameraActive = false;
    renderer?.reset();
    if (!linkedCameras) referenceRenderer?.reset();
  }
};
let narrowScene;
new ResizeObserver(() => {
  if (dimension !== 3 || !volume) return;
  const narrow = el('scene').clientWidth < 480;
  if (narrowScene !== undefined && narrowScene !== narrow) el('fit').onclick();
  narrowScene = narrow;
}).observe(el('scene'));
el('camera-link').onclick = () => {
  linkedCameras = !linkedCameras;
  el('camera-link').setAttribute('aria-pressed', String(linkedCameras));
  el('camera-link').textContent = linkedCameras ? '联动视角' : '独立视角';
  lastCamera = undefined;
  syncCamera();
};
el('normal').onclick = () => {
  referenceCameraActive = false;
  renderer?.faceSlice(axis, index);
  if (!linkedCameras) referenceRenderer?.faceSlice(axis, index);
};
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
  const presetPage = el('preset-page');
  shell.catalogue.hidden = true;
  shell.link.removeAttribute('aria-current');
  controls.predict.hidden = true;
  presetPage.hidden = false;
  if (!await mountPreset(requestedPreset, presetPage)) location.replace('/');
} else {
  showWorkspace();
  try {
    const config = await response('/workbench.json').then(r => r.json());
    modeCases = config.cases;
    sceneCases = buildSceneCases(modeCases);
    latentModelConfig = config.latentModel;
    const requestedType = query.get('type') ??
      (query.get('mode') === 'steady' || query.get('mode') === 'transient' ? query.get('mode') : undefined);
    const types = ['steady', 'transient'];
    const sceneType = types.find(type => sceneCases[type].some(item => item.descriptor.id === requestedScene)) ??
      types.find(type => sceneCases[type].some(item => matchesScene(item, requestedScene)));
    const type = requestedType && sceneCases[requestedType]?.some(item => !requestedScene ||
      matchesScene(item, requestedScene)) ? requestedType :
      sceneType ?? (sceneCases.transient.length ? 'transient' : 'steady');
    selectType(type, requestedScene);
  } catch (error) {
    status(String(error?.message ?? error), 'error');
  }
}
