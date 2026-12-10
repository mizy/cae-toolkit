import {readWorkbenchRecord,saveWorkbenchRecord} from './workbench-records.js';

const ui = id => document.getElementById(id);
const sample = path => new URL(`samples/cfd-benchmarks/${path}`, import.meta.url);
const stateName = {
  completed: '完成指定物理时间',
  settled: '达到稳态停止条件',
  budget_exhausted: '步数预算耗尽',
};
const decimal = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits: 6});
const axis = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits: 3});
const params = new URL(location.href).searchParams;
const example = params.get('example') || 'poiseuille';
const poiseuilleCases = ['poiseuille', 'poiseuille-steady'];
const poiseuilleScene = poiseuilleCases.includes(example);
const caseForMode = mode => mode === 'steady' ? 'poiseuille-steady' : 'poiseuille';
let caseId = poiseuilleScene ? caseForMode(example === 'poiseuille-steady' ? 'steady' : params.get('mode')) : example;
const reportKey = `lightweight-cfd:accuracy-report:${new URL('./', import.meta.url).pathname}`;
const palette = [[51, 72, 147], [33, 161, 164], [247, 207, 130]];
let bundledReport;
let report;
let frameView;
let playback;
let startupFrameIndex;
let stripMesh;
let stripIndex;
let busy = false;
let downloadUrl;

function numeric(value) {
  if (!Number.isFinite(value)) return '—';
  return value !== 0 && Math.abs(value) < 0.00001 ? value.toExponential(3) : decimal.format(value);
}

function quantity(value, unit) {
  return Number.isFinite(value) && unit ? `${numeric(value)} ${unit}` : numeric(value);
}

function status(value, failed = false) {
  ui('status').textContent = value;
  ui('status').toggleAttribute('data-error', failed);
}

function reportCase() {
  return report?.cases.find(item => item.id === caseId);
}

function selectedCase() {
  return frameView ?? reportCase();
}

function selectedReference(item) {
  if (item.references.length === 1) return item.references[0];
  return item.references.find(ref => ref.id === ui('reference').value);
}

function configure(select, entries, value) {
  select.replaceChildren(...entries.map(([id, label]) => new Option(label, id)));
  if (entries.some(([id]) => id === value)) select.value = value;
}

function details(target, items) {
  target.replaceChildren(...items.map(([name, value]) => {
    const group = document.createElement('div');
    const term = document.createElement('dt');
    const desc = document.createElement('dd');
    term.textContent = name;
    desc.textContent = value;
    group.append(term, desc);
    return group;
  }));
}

function showScenario(item) {
  const setup = item.setup;
  ui('scenario').hidden = item.dimension !== 1 || !setup;
  if (ui('scenario').hidden) return;
  const [nx, ny, nz] = setup.grid_cells;
  const h = setup.cell_size_m;
  ui('inlet-pressure').textContent = quantity(setup.inlet_pressure_pa, 'Pa');
  ui('outlet-pressure').textContent = quantity(setup.outlet_pressure_pa, 'Pa');
  ui('channel-height').textContent = `板间距 ${quantity(ny * h, 'm')}`;
  const conditions = [
    ['初始速度', '全域静止，u = v = w = 0 m/s'],
    ['初始表压', '沿流向由入口值线性降至出口值'],
    ['风道长度 / 展向', `${quantity(nx * h, 'm')} / ${quantity(nz * h, 'm')}（周期边界）`],
    ['流体密度 / 运动黏度', `${quantity(setup.density_kg_m3, 'kg/m³')} / ${quantity(setup.kinematic_viscosity_m2_s, 'm²/s')}`],
    ['计算时间步', quantity(setup.time_step_s * 1000, 'ms')],
  ];
  const steady = item.run?.steady;
  if (steady) {
    conditions.push(['稳态停止条件', `每窗 ${quantity(steady.effective_window_s, 's')}，连续 ${steady.policy.consecutive_windows} 窗通过`]);
  }
  details(ui('scenario-details'), conditions);
}

function metricRow(metric, target) {
  const row = document.createElement('tr');
  const name = document.createElement('th');
  name.scope = 'row';
  name.textContent = metric.label;
  row.append(name);
  const calculated = row.insertCell();
  calculated.dataset.label = '求解值';
  calculated.textContent = quantity(metric.value, metric.unit);
  const comparison = row.insertCell();
  comparison.dataset.label = '参考值';
  comparison.textContent = Array.isArray(target) ?
    `${numeric(target[0])}–${numeric(target[1])} ${metric.unit}`.trim() :
    quantity(target, metric.unit);
  const diff = row.insertCell();
  diff.dataset.label = '差异';
  diff.textContent = '—';
  if (Number.isFinite(metric.value) && Array.isArray(target)) {
    const inside = target[0] <= metric.value && metric.value <= target[1];
    diff.textContent = inside ? '区间内' : '区间外';
    diff.toggleAttribute('data-outside', !inside);
  } else if (Number.isFinite(metric.value) && Number.isFinite(target)) {
    const delta = metric.value - target;
    const signed = (v, unit) => (v > 0 ? '+' : '') + quantity(v, unit);
    diff.textContent = signed(delta, metric.unit) +
      (target ? ` (${signed(100 * delta / Math.abs(target), '')}%)` : '');
  }
  return row;
}

function selectStrip(index, {focus = false} = {}) {
  if (!stripMesh) return;
  const {points, width, start, exactSpeeds} = stripMesh;
  const cells = ui('mesh-cells').children;
  const answers = ui('mesh-reference-cells').children;
  const prior = cells[stripIndex];
  if (prior) {
    prior.setAttribute('aria-pressed', 'false');
    prior.tabIndex = -1;
  }
  answers[stripIndex]?.setAttribute('aria-pressed', 'false');
  stripIndex = Math.max(0, Math.min(index, points.length - 1));
  const active = cells[stripIndex];
  active.setAttribute('aria-pressed', 'true');
  answers[stripIndex]?.setAttribute('aria-pressed', 'true');
  active.tabIndex = 0;
  if (focus) active.focus();
  const [, u] = points[stripIndex];
  const lo = start + width * stripIndex;
  const hi = lo + width;
  const exact = exactSpeeds?.[stripIndex];
  const delta = u - exact;
  ui('mesh-readout').textContent = `第 ${stripIndex + 1} 格 · 距下壁 ${axis.format(lo * 1000)}–${axis.format(hi * 1000)} mm`;
  ui('mesh-value').textContent = quantity(u, 'm/s');
  ui('mesh-exact-value').textContent = quantity(exact, 'm/s');
  ui('mesh-delta-value').textContent = exact
    ? `${delta ? (delta > 0 ? '偏高 ' : '偏低 ') : ''}${axis.format(100 * Math.abs(delta / exact))}%`
    : '参考为 0 · 无百分比';
  ui('mesh-delta-absolute').textContent = `绝对差 ${axis.format(Math.abs(delta) * 1000)} mm/s`;
  ui('mesh-prev').setAttribute('aria-disabled', String(stripIndex === 0));
  ui('mesh-next').setAttribute('aria-disabled', String(stripIndex === points.length - 1));
}

function showStripMesh(item) {
  stripMesh = undefined;
  ui('mesh').hidden = true;
  if (item.dimension !== 1) return;
  const points = item.series.find(series => series.id === 'u')?.points;
  if (!points || points.length < 2 || points.length !== item.run.grid[1]) return;
  const width = (points.at(-1)[0] - points[0][0]) / (points.length - 1);
  const start = points[0][0] - width / 2;
  if (!(width > 0) || !points.every(([y, u], i) =>
    Number.isFinite(u) && Math.abs(y - (start + width * (i + 0.5))) < width * 1e-6)) return;
  const lower = Math.abs(start) <= width * 1e-6 ? 0 : start;
  const upper = lower + points.length * width;
  stripMesh = {points, width, start: lower, upper};
  const wall = position => `y = ${axis.format(position)} m`;
  ui('mesh-lower').textContent = `下壁 · ${wall(lower)}`;
  ui('mesh-upper').textContent = `上壁 · ${wall(upper)}`;
  ui('mesh-size').textContent = `${points.length} 格 · 每格 ${axis.format(width * 1000)} mm`;
  ui('mesh-rows').style.setProperty('--cells', points.length);
  ui('mesh').hidden = false;
}

function paintStripComparison(reference, speedBounds) {
  const {points, width} = stripMesh;
  const matching = reference?.length === points.length && reference.every(([y, u], i) =>
    Number.isFinite(u) && Math.abs(y - points[i][0]) < width * 1e-6);
  const speeds = points.map(([, u]) => u);
  const exactSpeeds = matching ? reference.map(([, u]) => u) : [];
  const [min, max] = speedBounds ?? [Math.min(0, ...speeds, ...exactSpeeds), Math.max(0, ...speeds, ...exactSpeeds)];
  const cells = values => values.map((u, i) => {
    const cell = document.createElement('button');
    const t = 2 * (u - min) / (max - min || 1);
    const band = Math.min(1, Math.floor(t));
    const color = palette[band].map((v, channel) =>
      Math.round(v + (palette[band + 1][channel] - v) * (t - band)));
    cell.type = 'button';
    cell.tabIndex = -1;
    cell.dataset.index = i;
    cell.style.setProperty('--row', values.length - i);
    cell.style.setProperty('--speed-color', `rgb(${color.join(',')})`);
    cell.setAttribute('aria-label', `第 ${i + 1} 格，格心 ${axis.format(points[i][0])} m，流向速度 ${quantity(u, 'm/s')}`);
    cell.setAttribute('aria-pressed', 'false');
    return cell;
  });
  ui('mesh-cells').replaceChildren(...cells(speeds));
  ui('mesh-reference-cells').replaceChildren(...cells(exactSpeeds));
  ui('mesh-reference-row').hidden = ui('mesh-comparison-note').hidden =
    ui('mesh-exact').hidden = ui('mesh-delta').hidden = !matching;
  stripMesh.exactSpeeds = exactSpeeds;
  if (matching) {
    const errors = speeds.map((u, i) => exactSpeeds[i] ? 100 * Math.abs((u - exactSpeeds[i]) / exactSpeeds[i]) : -1);
    const worst = errors.indexOf(Math.max(...errors));
    const jump = ui('mesh-worst');
    jump.hidden = errors[worst] < 0;
    jump.dataset.index = worst;
    jump.textContent = `最大相对误差 ${axis.format(errors[worst])}% · 第 ${worst + 1} 格`;
  }
  ui('mesh-min').textContent = axis.format(min);
  ui('mesh-max').textContent = `${axis.format(max)} m/s`;
  selectStrip(stripIndex ?? Math.floor((points.length - 1) / 2));
}

function draw() {
  const item = selectedCase();
  if (!item || item.error || ui('figure').hidden) return;
  const series = item.series.find(line => line.id === ui('series').value);
  const ref = selectedReference(item);
  const reference = ref?.series[series.id];
  const vertical = Boolean(stripMesh);
  const xTitle = vertical ? series.y : series.x;
  const yTitle = vertical ? series.x : series.y;
  const canvas = ui('plot');
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const dpr = Math.min(window.devicePixelRatio, 2);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.setAttribute('aria-label', `${series.label}，横轴 ${xTitle}，纵轴 ${yTitle}，轻量 CFD${reference ? `和${ref.title}` : ''}`);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const points = [...series.points, ...(reference ?? [])];
  const left = width < 450 ? 58 : 76;
  const right = width - 17;
  const top = 29;
  const bottom = height - 49;
  const minDomain = Math.min(...points.map(([x]) => x));
  const maxDomain = Math.max(...points.map(([x]) => x));
  const xOrder = 10 ** Math.floor(Math.log10(maxDomain - minDomain || 1));
  const tickX = xOrder / 10;
  const domainStart = stripMesh?.start ?? Math.floor(minDomain / tickX) * tickX;
  const domainEnd = stripMesh?.upper ?? Math.ceil(maxDomain / tickX) * tickX;
  const [valueMin, valueMax] = item.startup_replay?.speed_bounds_m_s ??
    [Math.min(0, ...points.map(([, y]) => y)), Math.max(0, ...points.map(([, y]) => y))];
  const valueEnd = valueMin + (valueMax - valueMin || 1) * 1.04;
  const [minX, maxX, minY, maxY] = vertical
    ? [valueMin, valueEnd, domainStart, domainEnd]
    : [domainStart, domainEnd, valueMin, valueEnd];
  const xSpace = maxX - minX || 1;
  const ySpace = maxY - minY || 1;
  const xPlot = x => left + (x - minX) / xSpace * (right - left);
  const yPlot = y => bottom - (y - minY) / ySpace * (bottom - top);
  ctx.font = '12px system-ui';
  ctx.fillStyle = '#b2c5cd';
  const plotPoint = ([a, b]) => vertical ? [xPlot(b), yPlot(a)] : [xPlot(a), yPlot(b)];
  ctx.fillText(yTitle, left, 16);
  ctx.strokeStyle = '#304852';
  for (let i = 0; i <= 4; i++) {
    const y = minY + i * ySpace / 4;
    const line = yPlot(y);
    ctx.beginPath();
    ctx.moveTo(left, line);
    ctx.lineTo(right, line);
    ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(axis.format(y), left - 7, line + 4);
    ctx.textAlign = 'center';
    const x = minX + i * xSpace / 4;
    const tick = xPlot(x);
    ctx.fillText(axis.format(x), tick, bottom + 20);
  }
  ctx.fillText(xTitle, (left + right) / 2, height - 7);
  const probe = stripMesh?.points[stripIndex];
  if (probe) {
    const [x, y] = plotPoint(probe);
    ctx.strokeStyle = '#a4bac5';
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(vertical ? left : x, vertical ? y : top);
    ctx.lineTo(vertical ? right : x, vertical ? y : bottom);
    ctx.stroke();
  }
  for (const [line, color, dash] of [
    [series.points, '#80dfcd', []], [reference, '#f6c678', [6, 4]],
  ]) {
    if (!line) continue;
    ctx.beginPath();
    line.forEach((point, i) => {
      const [x, y] = plotPoint(point);
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash(dash);
    ctx.stroke();
  }
  if (probe) {
    ctx.beginPath();
    ctx.arc(...plotPoint(probe), 4, 0, 2 * Math.PI);
    ctx.fillStyle = '#fff';
    ctx.fill();
  }
}

function showSeries(item) {
  const series = item.series.find(line => line.id === ui('series').value);
  const key = ui('reference-key');
  const ref = selectedReference(item);
  key.hidden = !ref?.series[series?.id];
  key.textContent = ref?.title ?? '';
  ui('plot-title').textContent = series?.label ?? '';
  draw();
}

function showReference(item) {
  const ref = selectedReference(item);
  ui('metrics').replaceChildren(...item.metrics.map(metric => metricRow(metric, ref?.values[metric.id])));
  const source = ui('source');
  source.replaceChildren();
  source.hidden = !ref;
  if (ref) {
    const url = new URL(ref.url);
    if (url.protocol === 'https:') {
      const link = document.createElement('a');
      link.href = url.href;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.textContent = ref.title;
      source.append(`${ref.kind} · `, link);
    }
  }
  if (ref?.sha256) source.title = `SHA-256 ${ref.sha256}`;
  else source.removeAttribute('title');
  if (stripMesh) paintStripComparison(ref?.series.u, item.startup_replay?.speed_bounds_m_s);
  showSeries(item);
}

function showCase({reference, series} = {}) {
  const item = selectedCase();
  ui('case-title').textContent = poiseuilleScene ? '1D · 平板 Poiseuille' : `${item.dimension}D · ${item.title}`;
  if (poiseuilleScene) {
    const steadyMode = caseId === 'poiseuille-steady';
    for (const tab of ui('poiseuille-modes').querySelectorAll('[role="tab"]')) {
      const active = (tab.dataset.mode === 'steady') === steadyMode;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
    }
    ui('case-panel').setAttribute('aria-labelledby', steadyMode ? 'mode-steady' : 'mode-startup');
  }
  ui('condition').textContent = item.condition;
  ui('method').textContent = item.method;
  const canRun = item.dimension === 1 && bundledReport.cases.some(c => c.id === item.id && c.run);
  const steady = item.run?.steady;
  const selectRef = !item.error && item.references.length > 1;
  ui('controls').hidden = !canRun && !selectRef;
  ui('startup-controls').hidden = !canRun;
  ui('rerun').textContent = item.id === 'poiseuille-steady' ? '运行稳态' : '运行非稳态';
  ui('reference-choice').hidden = !selectRef;
  ui('timeline').hidden = !item.startup_replay;
  ui('startup-time').textContent = canRun && item.run
    ? (steady ? `${stateName[item.run.state]} · t = ${item.run.time_s.toFixed(2)} s` : `t = ${item.run.time_s.toFixed(2)} s`) : '';
  if (item.startup_replay) ui('time-slider').setAttribute('aria-valuetext', ui('startup-time').textContent);
  ui('run-error').hidden = !item.error;
  ui('run-error').textContent = item.error || '';
  ui('result').hidden = ui('run-details').hidden = Boolean(item.error);
  showScenario(item);
  stripMesh = undefined;
  if (item.error) return;
  if (selectRef) configure(ui('reference'), [...item.references.map(ref => [ref.id, ref.title]), ['','仅显示求解结果']], reference);
  configure(ui('series'), item.series.map(line => [line.id, line.label]), series);
  ui('figure').hidden = item.series.length === 0;
  ui('series-choice').hidden = item.series.length < 2;
  ui('mesh-reference-caption').textContent = steady
    ? '解析答案是稳态抛物线，在每一格内取平均速度。'
    : '解析答案取同一物理时刻，在每一格内取平均速度。';
  showStripMesh(item);
  const run = item.run;
  const info = [
    ['求解状态', stateName[run.state] ?? run.state],
    ['物理时间 / 步数', `${quantity(run.time_s, 's')} / ${run.steps}`],
    ['求解器网格', run.grid.join(' × ')],
    [item.startup_replay ? '整段采样墙钟' : '端到端墙钟', quantity(run.wall_s, 's')],
    ['运行设备', run.device ?? '—'],
    ['求解器版本', run.revision],
  ];
  if (steady) {
    info.push(['稳态通过窗口', `${steady.passing_streak} / ${steady.policy.consecutive_windows}`]);
  }
  details(ui('run'), info);
  details(ui('checks'), run.check_metrics.map(m => [m.label, quantity(m.value, m.unit)]));
  showReference(item);
}

function isSceneItem(item) {
  return poiseuilleScene ? poiseuilleCases.includes(item.id) : item.id === caseId;
}

function install(data) {
  if (data.format !== 'lightweight-cfd-dimensional-v1' || !Array.isArray(data.cases) ||
      data.cases.length === 0 ||
      data.cases.some(c => !c.error && !(c.run && Array.isArray(c.run.check_metrics) &&
        Array.isArray(c.references) && Array.isArray(c.series) && Array.isArray(c.metrics)))) {
    throw new Error('请选择轻量 CFD 精度基准的 JSON 报告');
  }
  if (!data.cases.some(isSceneItem)) {
    throw new Error('报告里没有当前算例。请从案例库打开报告对应的算例。');
  }
  const previous = report;
  const previousFrame = frameView;
  const previousStep = ui('time-slider').value;
  const previousStartupFrame = startupFrameIndex;
  pausePlayback();
  frameView = undefined;
  startupFrameIndex = undefined;
  const missingModes = poiseuilleScene ? bundledReport.cases.filter(item =>
    isSceneItem(item) && !data.cases.some(saved => saved.id === item.id)) : [];
  report = {...data, cases:[...data.cases, ...structuredClone(missingModes)]};
  try {
    resetTimeline();
    showCase();
    ui('suite').hidden = false;
    ui('export').disabled = false;
  } catch (error) {
    report = previous;
    frameView = previousFrame;
    startupFrameIndex = previousStartupFrame;
    if (previous) {
      resetTimeline();
      ui('time-slider').value = previousStep;
      showCase();
    }
    throw error;
  }
}

function prepareDownload() {
  const json = JSON.stringify(report, null, 2) + '\n';
  const blob = new Blob([json], {type: 'application/json'});
  if (downloadUrl) URL.revokeObjectURL(downloadUrl);
  downloadUrl = URL.createObjectURL(blob);
  ui('download').href = downloadUrl;
  ui('report-json').value = json;
  ui('export-status').textContent = '';
}

async function read(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`无法读取报告或工况 (HTTP ${response.status})`);
  return response.json();
}

function resetTimeline() {
  const item = reportCase();
  const replay = item?.startup_replay;
  if (!replay) return;
  const {frames, dy_m: dy, divergence_limit_s_inv: limit, speed_bounds_m_s: bounds} = replay;
  const samples = item.references?.[0]?.startup?.samples;
  const count = item.series?.[0]?.points.length;
  const strip = values => Array.isArray(values) && values.length === count && values.every(Number.isFinite);
  if (item.id !== 'poiseuille' || !Array.isArray(frames) || !Array.isArray(samples) ||
      frames.length < 2 || frames.length !== samples.length || !Number.isFinite(dy) || dy <= 0 ||
      !Number.isFinite(limit) || limit <= 0 || !Array.isArray(bounds) || bounds.length !== 2 ||
      !bounds.every(Number.isFinite) || bounds[0] >= bounds[1] || frames[0].time_s !== 0 ||
      frames.some((frame, i) => frame.step !== samples[i]?.step || !Number.isFinite(frame.time_s) ||
        (i > 0 && frame.time_s <= frames[i - 1].time_s) || !Number.isFinite(frame.dp_pa) ||
        !Number.isFinite(frame.divergence_s_inv) || frame.divergence_s_inv < 0 || frame.divergence_s_inv > limit ||
        !strip(frame.u_m_s) || !strip(samples[i].u_m_s) ||
        [...frame.u_m_s, ...samples[i].u_m_s].some(u => u < bounds[0] || u > bounds[1]))) {
    throw new Error('非稳态报告的速度、时间或解析帧不匹配');
  }
  const slider = ui('time-slider');
  slider.max = frames.length - 1;
  slider.value = slider.max;
}

function withPoiseuilleField(item, frame, exact, dy, divergenceLimit) {
  const [trace] = item.series;
  const [ref] = item.references;
  const at = speeds => trace.points.map(([y], j) => [y, speeds[j]]);
  const sum = a => a.reduce((s, u) => s + u, 0);
  const norm2 = sum(exact.map(u => u * u));
  const err2 = sum(frame.u_m_s.map((u, j) => (u - exact[j]) ** 2));
  const check = (id, label, unit, value) => ({id, label, unit, value});
  return {
    ...item,
    run: {
      ...item.run,
      steps: frame.step,
      time_s: frame.time_s,
      check_metrics: [
        check('profile_l2', '速度剖面相对 L₂', '%', norm2 ? 100 * Math.sqrt(err2 / norm2) : null),
        check('max_div', '峰值散度', 's⁻¹', frame.divergence_s_inv),
        check('div_limit', '散度门槛', 's⁻¹', divergenceLimit),
      ],
    },
    series: [{...trace, points: at(frame.u_m_s)}],
    metrics: item.metrics.map(m => m.id === 'flow' ? {...m, value: sum(frame.u_m_s) * dy}
      : m.id === 'dp' ? {...m, value: frame.dp_pa} : m),
    references: [{
      ...ref,
      values: {...ref.values, flow: sum(exact) * dy},
      series: {u: at(exact)},
    }],
  };
}

function atFrame(item, i) {
  const replay = item.startup_replay;
  return withPoiseuilleField(item, replay.frames[i], item.references[0].startup.samples[i].u_m_s,
    replay.dy_m, replay.divergence_limit_s_inv);
}

async function poiseuilleSample(solver, caseData, step, time_s, tolerance) {
  const [nx, ny, nz] = caseData.grid_cells;
  const layer = Math.floor(nz / 2);
  const field = await solver.volume_frame();
  const divergence = field.at(-1);
  if (field.length !== 4 * nx * ny * nz + 1 || !field.every(Number.isFinite) || divergence > tolerance) {
    throw new Error(`第 ${step} 步的场长度、有限性或峰值散度检查未通过`);
  }
  const index = (x, y) => 4 * ((layer * ny + y) * nx + x);
  const u = Array.from({length: ny}, (_, y) => field[index(Math.floor(nx / 2), y)]);
  const dp = u.reduce((sum, _, y) => sum + field[index(nx / 4, y) + 3] -
    field[index(3 * nx / 4, y) + 3], 0) / ny;
  return {step, time_s, u_m_s: u, dp_pa: dp, divergence_s_inv: divergence};
}

function storeWebGpuResult(result, device, revision, started) {
  Object.assign(result.run, {
    revision, device,
    wall_s: (performance.now() - started) / 1000,
    engine: 'browser-webgpu',
    generated_utc: new Date().toISOString(),
  });
  delete result.run.replay_export_wall_s;
  result.method += ' 本次流量由中截面格心速度沿高度积分。';
  report.cases[report.cases.findIndex(item => item.id === result.id)] = result;
  const saved = {...report,cases:[result]};
  const mode = result.id === 'poiseuille-steady' ? 'steady' : 'startup';
  void saveWorkbenchRecord({kind:'report',page:'cfd-accuracy.html',example:result.id,mode,
    title:mode==='steady'?'WebGPU 稳态结果':'WebGPU 非稳态回放',step:result.run.steps,time:result.run.time_s,
    failed:result.run.state==='budget_exhausted',blob:new Blob([JSON.stringify(saved)],{type:'application/json'})})
    .catch(error => {ui('status').title='本地存档失败 · '+error.message;});
}

async function checkSteady(solver, caseData, result, started) {
  let checked = 0;
  while (solver.status() === 'running') {
    if (performance.now() - started > 60000) {
      solver.cancel();
      throw new Error('达到 60 秒浏览器预算，尚未满足稳态条件');
    }
    await solver.advance();
    const windows = solver.windows_checked();
    if (windows !== checked) {
      checked = windows;
      const w = JSON.parse(solver.last_window_json());
      if (caseId === result.id) {
        status(`检查稳态 · t = ${(w.end_step * caseData.time_step_s).toFixed(1)} s · 连续通过 ${w.passing_streak} 窗`);
      }
    }
  }
  const native = JSON.parse(solver.report_json());
  const gate = native.steady;
  if (gate.status !== 'settled' || gate.passing_streak < gate.policy.consecutive_windows) {
    throw new Error(`未达稳态 · ${gate.status} · ${native.steps} 步`);
  }
  const tolerance = gate.divergence_tolerance_s_inv;
  const frame = await poiseuilleSample(solver, caseData, native.steps, gate.time_s, tolerance);
  const exact = result.references[0].series.u.map(([, u]) => u);
  const measured = withPoiseuilleField(result, frame, exact, caseData.cell_size_m, tolerance);
  measured.run.state = gate.status;
  const {policy, passing_streak, effective_window_s, windows_checked} = gate;
  measured.run.steady = {policy, passing_streak, effective_window_s, windows_checked};
  storeWebGpuResult(measured, native.device, native.solver_revision, started);
  if (caseId === result.id) {
    frameView = undefined;
    showCase();
    status(`WebGPU 已达到稳态 · 连续 ${passing_streak} 窗通过`);
  }
}

function showTime(i) {
  startupFrameIndex = i;
  ui('time-slider').value = i;
  frameView = atFrame(reportCase(), i);
  showCase();
}

function selectPoiseuilleMode(mode) {
  const next = caseForMode(mode);
  if (!poiseuilleScene || next === caseId) return;
  pausePlayback();
  caseId = next;
  frameView = undefined;
  if (!report) return;
  status('');
  resetTimeline();
  const frames = reportCase().startup_replay?.frames;
  if (frames && startupFrameIndex !== undefined) showTime(startupFrameIndex);
  else showCase();
}

function pausePlayback() {
  clearInterval(playback);
  playback = undefined;
  ui('play').textContent = '播放';
}

function playTimeline() {
  const slider = ui('time-slider');
  if (slider.value === slider.max) showTime(0);
  ui('play').textContent = '暂停';
  const sampleTime = reportCase().startup_replay.frames;
  playback = setInterval(() => {
    const next = Number(slider.value) + 1;
    showTime(next);
    if (next === Number(slider.max)) pausePlayback();
  }, (sampleTime[1].time_s - sampleTime[0].time_s) * 1000);
}

// @entry Run the frozen Poiseuille setup with the same production MAC API as the viewer.
async function rerun() {
  let solver;
  const runId = caseId;
  busy = true;
  pausePlayback();
  ui('rerun').disabled = ui('import').disabled = ui('restore-report').disabled =
    ui('play').disabled = ui('time-slider').disabled = true;
  status('正在初始化 WebGPU');
  const started = performance.now();
  try {
    const [caseData, wasm] = await Promise.all([read(sample('poiseuille.json')), import('./pkg/lightweight_cfd.js')]);
    await wasm.default();
    const result = structuredClone(bundledReport.cases.find(item => item.id === runId));
    if (runId === 'poiseuille-steady') {
      solver = await wasm.SteadyRun.from_json(JSON.stringify(caseData), JSON.stringify(result.run.steady.policy));
      await checkSteady(solver, caseData, result, started);
      return;
    }
    solver = await wasm.Solver.from_case_json(JSON.stringify(caseData));
    const run = result.run;
    const {dt_s: dt, samples} = result.references[0].startup;
    const [, ny, nz] = caseData.grid_cells;
    const layer = Math.floor(nz / 2);
    const h = caseData.cell_size_m;
    if (run.grid.some((n, i) => n !== caseData.grid_cells[i]) ||
        Math.abs(dt - solver.time_step_s()) > 1e-10 || samples[0]?.step !== 0 ||
        samples.at(-1)?.step !== run.steps || samples.some((sample, i) =>
          sample.u_m_s.length !== ny || (i > 0 && sample.step <= samples[i - 1].step))) {
      throw new Error('解析参考与工况的网格或物理时间不一致');
    }
    const tolerance = solver.divergence_tolerance_per_s();
    const frames = [];
    let n = 0;
    for (const sample of samples) {
      for (; n < sample.step;) {
        if (performance.now() - started > 60000) throw new Error('达到 60 秒浏览器复算预算');
        const batch = Math.min(32, sample.step - n);
        await solver.frames(0, layer, false, batch);
        n += batch;
      }
      frames.push(await poiseuilleSample(solver, caseData, n, n * solver.time_step_s(), tolerance));
      if (caseId === runId && (n % 400) === 0) status(`正在采样非稳态流场 · t = ${(n * dt).toFixed(2)} s`);
    }
    const speeds = [...frames, ...samples].flatMap(frame => frame.u_m_s);
    result.startup_replay = {
      frames,
      dy_m: h,
      divergence_limit_s_inv: tolerance,
      speed_bounds_m_s: [Math.min(0, ...speeds), Math.max(0, ...speeds)],
    };
    storeWebGpuResult(atFrame(result, frames.length - 1), solver.device_description(), wasm.solver_revision(), started);
    startupFrameIndex = 0;
    if (caseId === runId) {
      resetTimeline();
      showTime(0);
      status(`已采样 ${frames.length} 帧，可拖动物理时间逐帧对照`);
      if (!matchMedia('(prefers-reduced-motion: reduce)').matches) playTimeline();
    }
  } catch (error) {
    if (caseId === runId) status(`复算失败 · ${error}`, true);
  } finally {
    solver?.free();
    busy = false;
    ui('rerun').disabled = ui('import').disabled = ui('restore-report').disabled =
      ui('play').disabled = ui('time-slider').disabled = false;
  }
}

function inspectStrip(index, focus = false) {
  selectStrip(index, {focus});
  draw();
}

ui('mesh-rows').addEventListener('click', event => {
  const index = event.target.dataset.index;
  if (index !== undefined) inspectStrip(Number(index), true);
});
ui('mesh-worst').addEventListener('click', event => inspectStrip(Number(event.currentTarget.dataset.index)));
ui('mesh-cells').addEventListener('keydown', event => {
  const indices = {ArrowDown: stripIndex - 1, ArrowUp: stripIndex + 1, Home: stripMesh.points.length - 1, End: 0};
  if (!Object.hasOwn(indices, event.key)) return;
  event.preventDefault();
  inspectStrip(indices[event.key], true);
});
if (poiseuilleScene) {
  const modes = ui('poiseuille-modes');
  modes.hidden = false;
  ui('case-panel').setAttribute('role', 'tabpanel');
  document.addEventListener('cfd:poiseuille-mode', event => selectPoiseuilleMode(event.detail));
  if (window === window.top) {
    modes.addEventListener('click', event => {
      const tab = event.target.closest('[data-mode]');
      if (!tab || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      if (tab.href !== location.href) history.pushState(null, '', tab.href);
      selectPoiseuilleMode(tab.dataset.mode);
    });
    window.addEventListener('popstate', () => selectPoiseuilleMode(
      new URL(location.href).searchParams.get('example') === 'poiseuille-steady' ? 'steady' :
        new URL(location.href).searchParams.get('mode')));
  }
  modes.addEventListener('keydown', event => {
    const mode = event.target.dataset.mode;
    const keyMode = {Home:'startup', End:'steady', ArrowLeft:mode === 'steady' ? 'startup' : 'steady',
      ArrowRight:mode === 'steady' ? 'startup' : 'steady'};
    if (!mode || !Object.hasOwn(keyMode, event.key)) return;
    event.preventDefault();
    const tab = ui(`mode-${keyMode[event.key]}`);
    tab.focus();
    tab.click();
  });
}
ui('mesh-prev').addEventListener('click', () => inspectStrip(stripIndex - 1));
ui('mesh-next').addEventListener('click', () => inspectStrip(stripIndex + 1));
ui('reference').addEventListener('change', () => showReference(selectedCase()));
ui('series').addEventListener('change', () => showSeries(selectedCase()));
ui('rerun').addEventListener('click', rerun);
ui('play').addEventListener('click', () => playback ? pausePlayback() : playTimeline());
ui('time-slider').addEventListener('input', event => {
  pausePlayback();
  showTime(Number(event.currentTarget.value));
});
ui('export').addEventListener('click', () => {
  prepareDownload();
  ui('export-dialog').showModal();
});
ui('copy').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(ui('report-json').value);
    ui('export-status').textContent = '已复制 JSON';
  } catch {
    ui('report-json').select();
    ui('export-status').textContent = '已选中 JSON，可用系统快捷键复制';
  }
});
ui('import').addEventListener('click', () => ui('report-file').click());
ui('report-file').addEventListener('change', async () => {
  const [file] = ui('report-file').files;
  if (!file || busy) return;
  try {
    const data = JSON.parse(await file.text());
    install(data);
    try { sessionStorage.setItem(reportKey, JSON.stringify({data, name: file.name})); } catch { /* View remains usable without storage. */ }
    ui('restore-report').hidden = false;
    status(`已打开报告 · ${file.name}`);
  } catch (error) {
    status(`报告无法打开 · ${error}`, true);
  } finally {
    ui('report-file').value = '';
  }
});
ui('restore-report').addEventListener('click', () => {
  try { sessionStorage.removeItem(reportKey); } catch { /* Storage is optional. */ }
  install(structuredClone(bundledReport));
  ui('restore-report').hidden = true;
  status('');
});
new ResizeObserver(draw).observe(ui('plot'));
try {
  bundledReport = await read(sample('report.json'));
  const savedId=params.get('result');
  if (savedId) {
    const saved=await readWorkbenchRecord(savedId);
    if (saved?.kind !== 'report') throw Error('此浏览器找不到精度报告');
    install(JSON.parse(await saved.blob.text()));
    status('本地存档 · '+saved.title);
  } else {
    install(structuredClone(bundledReport));
    let imported;
    try { imported = JSON.parse(sessionStorage.getItem(reportKey)); } catch { /* Ignore unavailable storage. */ }
    if (imported?.data?.cases?.some(isSceneItem)) {
      install(imported.data);
      ui('restore-report').hidden = false;
      status(`已打开报告 · ${imported.name}`);
    } else status('');
  }
} catch (error) {
  status(`报告无法加载 · ${error}`, true);
}
