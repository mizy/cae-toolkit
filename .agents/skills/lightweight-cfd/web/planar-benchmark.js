import {readWorkbenchRecord,saveWorkbenchRecord} from './workbench-records.js';
import {obstacleComparison} from './planar-obstacle-comparison.js';
import {mountPlanarControls} from './planar-workbench.js?v=4';

const obstacleNames = {ramp:'35° 折角扩张', square:'方柱绕流'};
const example = new URLSearchParams(location.search).get('example');
const obstacle = Object.hasOwn(obstacleNames, example) ? example : null;
const ui = id => document.getElementById(id);
const controls = mountPlanarControls(document.querySelector('.planar-commands'),ui('case-panel'));
const {setStatus,pause} = controls;
const format = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits: 5});
const fields = {
  u: {index:0, unit:'m/s', title:'流向速度 U'},
  v: {index:1, unit:'m/s', title:'横向速度 V'},
  p: {index:2, unit:'Pa', title:'表压 p'},
};
const palette = [[23,52,81],[37,133,153],[242,211,125]];
const signed = [[90,159,232],[21,41,54],[251,151,106]];
const panes = ['computed','analytic','error'].map(ui);
let worker;
let setup, policy, reference, grid, current, inspection;
let mode = 'startup';
let selectedCell;
let pending;
let nextRequest = 0;
const runs = {};

const number = value => !Number.isFinite(value) ? '—' :
  value && Math.abs(value) < 1e-4 ? value.toExponential(3) : format.format(value);
const quantity = (value, unit) => Number.isFinite(value) ? `${number(value)} ${unit}` : '—';

function fetchJson(path) {
  return fetch(new URL(path, import.meta.url), {cache:'no-cache'}).then(response => {
    if (!response.ok) throw new Error(`工况或参考加载失败 · HTTP ${response.status}`);
    return response.json();
  });
}

function decodeBytes(encoded) {
  return Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
}

function unpack(encoded) {
  const bytes = decodeBytes(encoded);
  const view = new DataView(bytes.buffer);
  return Float32Array.from({length:bytes.length / 4}, (_, i) => view.getFloat32(i * 4, true));
}

async function archivedStartup(replay, terminal) {
  const stream = new Blob([decodeBytes(replay.gzip_base64)]).stream();
  const frames = await new Response(stream.pipeThrough(new DecompressionStream('gzip'))).json();
  frames.push(terminal);
  const dt = setup.time_step_s;
  if (frames.length !== replay.frame_count || replay.stride_steps !== reference.stride ||
      frames.at(-1).step !== reference.finalStep ||
      frames.some((frame, i) => frame.step !== i * reference.stride ||
        !Number.isFinite(frame.time_s) || Math.abs(frame.time_s - frame.step * dt) > 1e-5 ||
        frame.solver_revision !== terminal.solver_revision || frame.device !== terminal.device ||
        !(frame.peak.max_abs_divergence_s_inv >= 0 &&
          frame.peak.max_abs_divergence_s_inv <= frame.divergence_tolerance_s_inv) ||
        !(frame.peak.momentum_transport_number >= 0 && frame.peak.momentum_transport_number <= 1) ||
        typeof frame.field_f32_base64 !== 'string' ||
        frame.field_f32_base64.length !== 4 * Math.ceil((grid.count ?? grid.nx * grid.ny) * 12 / 3))) {
    throw new Error('非稳态存档帧与当前基准不匹配');
  }
  return frames;
}

function inspect(frame) {
  if (obstacle) {
    if (mode === 'steady') {
      return grid.compare(frame, reference.steady, reference.metadata.steady_sensitivity,
        frame.steady?.status === 'settled');
    }
    const sample = reference.startup.get(frame.step);
    return grid.compare(frame, sample?.exact, sample?.sensitivity, true);
  }
  const {nx, ny, dy, pressureDrop, pout} = grid;
  const u = mode === 'steady' ? reference.steady : reference.startup.get(frame.step);
  if (!u || frame.field.length !== nx * ny * 3 || !frame.field.every(Number.isFinite)) {
    throw new Error('当前帧和解析解没有相同的有效格点或时间');
  }
  const exact = new Float64Array(frame.field.length);
  let uError = 0, uNorm = 0, pError = 0, maxV = 0, axialVariation = 0;
  for (let j = 0; j < ny; j++) {
    let rowMin = Infinity, rowMax = -Infinity;
    for (let i = 0; i < nx; i++) {
      const k = 3 * (j * nx + i);
      const p = pout + pressureDrop * (1 - (i + 0.5) / nx);
      exact[k] = u[j];
      exact[k + 2] = p;
      uError += (frame.field[k] - u[j]) ** 2;
      uNorm += u[j] ** 2;
      pError += (frame.field[k + 2] - p) ** 2;
      maxV = Math.max(maxV, Math.abs(frame.field[k + 1]));
      rowMin = Math.min(rowMin, frame.field[k]);
      rowMax = Math.max(rowMax, frame.field[k]);
    }
    axialVariation = Math.max(axialVariation, rowMax - rowMin);
  }
  const flow = dy * u.reduce((a, b) => a + b, 0);
  const relative = value => flow ? 100 * (value / flow - 1) : null;
  return {
    exact,
    metrics:{
      u_relative_l2_pct:uNorm ? 100 * Math.sqrt(uError / uNorm) : null,
      p_rms_over_drop_pct:100 * Math.sqrt(pError / (nx * ny)) / Math.abs(pressureDrop),
      max_abs_v_m_s:maxV,
      max_u_variation_along_x_m_s:axialVariation,
      exact_flow_m2_s:flow,
      inlet_flow_error_pct:relative(frame.inlet_flux_m2_s),
      outlet_flow_error_pct:relative(frame.outlet_flux_m2_s),
      peak_divergence_s_inv:frame.peak.max_abs_divergence_s_inv,
    },
  };
}

function swatch(ramp, value) {
  const scaled = 2 * Math.max(0, Math.min(value, 1));
  const i = Math.min(1, Math.floor(scaled));
  const rgb = ramp[i].map((a, c) => Math.round(a + (scaled - i) * (ramp[i + 1][c] - a)));
  return `rgb(${rgb.join(',')})`;
}

function setProbe(field = fields[ui('quantity').value]) {
  if (!inspection) return;
  const {nx, x, y, layout} = grid;
  const i = selectedCell % nx, j = Math.floor(selectedCell / nx);
  const index = layout ? layout[selectedCell] : selectedCell;
  const position = `x ${number((x[i] + x[i + 1]) / 2)} m · y ${number((y[j] + y[j + 1]) / 2)} m`;
  if (index === null) {
    ui('probe').textContent = `${position} · 实体或封闭格`;
    return;
  }
  const k = 3 * index + field.index;
  const actual = current.field[k], expected = inspection.exact?.[k];
  const diff = actual - expected;
  const relative = expected ? `（${diff > 0 ? '+' : ''}${number(100 * diff / Math.abs(expected))}%）` : '';
  const paired = Number.isFinite(expected) && (!obstacle || mode !== 'steady' || current.steady?.status === 'settled');
  ui('probe').textContent = `${position} · MAC ${quantity(actual, field.unit)} · ` +
    (paired ? `参考 ${quantity(expected, field.unit)} · 差 ${quantity(diff, field.unit)}${relative}` :
      Number.isFinite(expected) ? `FEM 稳态 ${quantity(expected, field.unit)}` : '此格未配对');
}

function draw() {
  if (!current || !inspection) return;
  const {nx, ny, pout, pressureDrop, maxSpeed, layout} = grid;
  const key = ui('quantity').value;
  const field = fields[key];
  let [low, high] = obstacle ? reference.colorLimits[key] : key === 'p' ? [pout, pout + pressureDrop] :
    key === 'v' ? [-maxSpeed / 100, maxSpeed / 100] : [0, maxSpeed];
  if (obstacle && key === 'p') {
    low = -.05;
    high = .05;
    for (const data of [current.field, inspection.exact]) {
      if (!data) continue;
      for (let i = field.index; i < data.length; i += 3) {
        if (!Number.isFinite(data[i])) continue;
        low = Math.min(low, data[i]);
        high = Math.max(high, data[i]);
      }
    }
  }
  const paired = !obstacle || (mode === 'startup' ? Boolean(inspection.exact) : current.steady?.status === 'settled');
  let maxError = 0;
  if (paired) for (let i = field.index; i < current.field.length; i += 3) {
    const diff = current.field[i] - inspection.exact[i];
    if (Number.isFinite(diff)) maxError = Math.max(maxError, Math.abs(diff));
  }
  const diverging = key === 'v' || Boolean(obstacle);
  const ramp = diverging ? signed : palette;
  const setColorbar = (name, min, mid, max, divergingBar, hidden = false) => {
    const bar = document.querySelector(`[data-colorbar="${name}"]`);
    if (!bar) return;
    bar.hidden = hidden;
    const [lowLabel, , highLabel] = bar.children;
    lowLabel.textContent = number(min);
    highLabel.textContent = Number.isFinite(max) ? quantity(max, field.unit) : '—';
    bar.querySelector('.bar').style.setProperty('background', divergingBar
      ? 'linear-gradient(90deg,#5a9fe8,#152936,#fb976a)'
      : 'linear-gradient(90deg,#173451,#258599,#f2d37d)');
    bar.title = Number.isFinite(mid) ? `中点 ${quantity(mid, field.unit)}` : '';
  };
  const middle = diverging ? 0 : (low + high) / 2;
  setColorbar('computed', low, middle, high, diverging);
  setColorbar('analytic', low, middle, high, diverging);
  setColorbar('error', -maxError, 0, maxError, true, !paired);
  panes.forEach((canvas, panel) => {
    const box = canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const dpr = Math.min(devicePixelRatio, 2);
    canvas.width = Math.round(box.width * dpr);
    canvas.height = Math.round(box.height * dpr);
    const ctx = canvas.getContext('2d');
    const w = canvas.width / nx, h = canvas.height / ny;
    const title = ['computed-title','reference-title','error-title'].map(id=>ui(id).textContent)[panel];
    canvas.setAttribute('aria-label', `${title}，${field.title}，入口在左、出口在右`);
    if (obstacle) {
      ctx.fillStyle = '#37444c';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, canvas.width, canvas.height);
      const {x0, y0, x1, y1} = grid;
      for (const points of setup.geometry.solids) {
        points.forEach(([x,y], i) => ctx[i ? 'lineTo' : 'moveTo'](
          (x - x0) / (x1 - x0) * canvas.width, (y1 - y) / (y1 - y0) * canvas.height));
        ctx.closePath();
      }
      ctx.clip('evenodd');
    }
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const index = layout ? layout[j * nx + i] : j * nx + i;
        const k = index === null ? -3 : 3 * index + field.index;
        const a = current.field[k], b = inspection.exact?.[k];
        const value = panel === 0 ? a : b;
        let t = (value - low) / (high - low);
        if (obstacle && Number.isFinite(value)) t = value < 0 ? .5 - .5 * value / low : .5 + .5 * value / high;
        ctx.fillStyle = !Number.isFinite(value) || (panel === 2 && !paired) ? '#14242d' : panel === 2
          ? swatch(signed, maxError ? .5 + (a - b) / (2 * maxError) : .5)
          : swatch(ramp, t);
        const y = ny - 1 - j;
        ctx.fillRect(Math.floor(i * w), Math.floor(y * h),
          Math.ceil((i + 1) * w) - Math.floor(i * w), Math.ceil((y + 1) * h) - Math.floor(y * h));
      }
    }
    const i = selectedCell % nx, j = Math.floor(selectedCell / nx);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = Math.max(1, dpr);
    ctx.strokeRect(i * w, (ny - 1 - j) * h, w, h);
    if (obstacle) ctx.restore();
  });
  const scale = obstacle ? `${number(low)} / 0 / ${quantity(high, field.unit)}` :
    `${number(low)}–${quantity(high, field.unit)}`;
  document.querySelector('.field-scales').hidden = true;
  ui('common-scale').textContent = `${obstacle && key === 'p' ? '当前帧' : ''}求解与参考共用 ${scale}`;
  ui('common-scale').toggleAttribute('data-diverging', diverging);
  ui('error-scale').toggleAttribute('data-unpaired', !paired);
  ui('error-scale').textContent = paired ? `误差色标 ±${quantity(maxError, field.unit)}` :
    mode === 'steady' ? '误差图需要两组稳态结果' : '该时刻没有配对参考';
  const pressureNote = ui('pressure-note');
  pressureNote.hidden = key !== 'p' || mode !== 'startup';
  if (!pressureNote.hidden) {
    const initial = runs.startup.frames[0];
    let change = 0;
    if (initial.step === 0) {
      for (let i = fields.p.index; i < current.field.length; i += 3) {
        change = Math.max(change, Math.abs(current.field[i] - initial.field[i]));
      }
    }
    const measured = initial.step === 0 ? `全场表压相对初始帧最大变化 ${quantity(change, 'Pa')}。` : '';
    const physics = obstacle ? '' : '固定两端表压下，解析表压沿风道线性下降，启动过程中速度逐渐增大。';
    pressureNote.textContent = `t = ${current.time_s.toFixed(3)} s · ${measured}${physics}`;
  }
  setProbe(field);
}

function followLatest() {
  return mode === 'startup' && pending?.mode === mode;
}

function latestPairedStartup() {
  return runs.startup.frames.findLastIndex(frame => reference.startup.has(frame.step));
}

function showFrame() {
  const run = runs[mode];
  current = run.frames[run.index];
  inspection = inspect(current);
  const source = run.source === 'native' ? '原生存档' : followLatest() ? 'WebGPU 实时' : 'WebGPU';
  controls.setTime(`${source} · ${current.time_s.toFixed(2)} s · 第 ${current.step} 步`);
  if (obstacle) {
    const steady = mode === 'steady';
    const unpaired = steady && current.steady?.status !== 'settled';
    ui('computed-title').textContent = steady ? unpaired ?
      `MAC · ${current.time_s.toFixed(2)} s 瞬时场` : 'MAC · 已达到稳态' : 'MAC · 非稳态';
    ui('reference-title').textContent = steady ? 'FEM · 定常方程参考' : 'FEM · 同时刻参考';
    ui('error-title').textContent = unpaired ? '逐格误差 · 暂无可比结果' : '逐格误差 · 独立色标';
    ui('comparison-note').hidden = !unpaired;
    ui('comparison-message').textContent =
      'MAC 末窗仍在变化。左图是最后接受的瞬时流场，中图是直接解定常方程得到的 FEM 参考。';
    if (unpaired) {
      const matched = runs.startup.frames[latestPairedStartup()];
      ui('matched-frame').hidden = !matched;
      if (matched) ui('matched-frame').textContent = `查看 ${matched.time_s.toFixed(2)} s 同时刻对照`;
    }
  }
  const m = inspection.metrics;
  const info = obstacle ? obstacleMetrics(m) : [
    ['全场 U 相对 L₂', quantity(m.u_relative_l2_pct, '%')],
    ['压力 RMS / 总压差', quantity(m.p_rms_over_drop_pct, '%')],
    ['最大 |V| · 解析值为零', quantity(m.max_abs_v_m_s, 'm/s')],
    ['同高度沿 x 的最大 U 起伏', quantity(m.max_u_variation_along_x_m_s, 'm/s')],
    ['入口 / 出口流量误差', `${quantity(m.inlet_flow_error_pct, '%')} / ${quantity(m.outlet_flow_error_pct, '%')}`],
    ['峰值散度 / 门槛', `${number(m.peak_divergence_s_inv)} / ${quantity(current.divergence_tolerance_s_inv, 's⁻¹')}`],
  ];
  if (current.steady) {
    info.push(['稳态判定', current.steady.status === 'settled' ?
      `通过 · 连续 ${current.steady.passing_streak} 窗` : '步数预算耗尽，未达到稳态']);
    if (obstacle && current.steady.windows.length) {
      const last = current.steady.windows.at(-1);
      for (const [i,label,unit] of [[0,'速度','m/s'],[1,'表压','Pa']]) {
        const [change, limit] = [last.maximum_change[i], last.allowed_change[i]];
        info.push([`末窗${label}最大变化 / 门槛`, `${number(change)} / ${quantity(limit, unit)}`]);
      }
    }
  }
  ui('metrics').replaceChildren(...info.map(([label, value]) => {
    const group = document.createElement('div');
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = label;
    dd.textContent = value;
    group.append(dt, dd);
    return group;
  }));
  draw();
}

function obstacleMetrics(m) {
  const values = [
    ['峰值散度 / 门槛', `${number(m.peak_divergence_s_inv)} / ${quantity(current.divergence_tolerance_s_inv, 's⁻¹')}`],
    ['入口 / 出口流量', `${number(m.inlet_flux_m2_s)} / ${quantity(m.outlet_flux_m2_s, 'm²/s')}`],
    ['共同取样格', `${m.support_cells} 个完整流体格`],
  ];
  if (!m.rmse) return values;
  const label = ['流向 U', '横向 V', '表压 p'];
  const formatErrors = (data, unit) => data.map(value => quantity(value, unit)).join(' / ');
  const fieldErrors = m.rmse.map((error, i) => [`${label[i]} RMSE`,
    `${quantity(m.normalized_rmse_pct[i], '%')} · ${quantity(error, i === 2 ? 'Pa' : 'm/s')}`]);
  return [...fieldErrors, ...values,
    ['回流面积 MAC / FEM', `${number(m.backflow_mac_m2)} / ${quantity(m.backflow_fem_m2, 'm²')}`],
    ['回流区域重叠 IoU', quantity(m.backflow_iou === null ? null : 100 * m.backflow_iou, '%')],
    ['FEM 网格与步长敏感性 U / V / p', formatErrors(m.fem_coarse_fine_rmse_pct, '%')],
  ];
}

function syncTimeline() {
  const run = runs[mode];
  controls.setPlayback({
    frameCount:mode === 'startup' ? run.frames.length : 0,
    index:run.index,
    disabled:followLatest(),
    delay:Math.max(120, 1000 * setup.time_step_s * reference.stride),
    onSeek:index => {
      run.index = index;
      showFrame();
    },
  });
}

function switchMode(next) {
  mode = next;
  const run = runs[mode];
  const steady = mode === 'steady';
  pause();
  controls.selectMode(mode);
  ui('run').textContent = '运行';
  ui('run').disabled = Boolean(pending);
  syncTimeline();
  const link = document.createElement('a');
  link.href = obstacle ? grid.referenceMethod : steady ? 'https://mfix.netl.doe.gov/doc/vvuq-manual/main/html/fluid/fld-01.html'
    : 'https://doi.org/10.1093/MNRAS/STS015';
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  link.textContent = obstacle ? 'NGSolve 贴体 FEM 方法' : steady ? '稳态抛物线参考' : '同一时刻的启动解析解';
  const note = obstacle ? ' · 本案例独立 CFD 对照。FEM 使用零自然牵引出口，MAC 固定出口表压并外推速度。斜切格只显示 MAC 场。' : '';
  ui('reference-source').replaceChildren(
    `${run.deviceLabel} · ${number(run.wall_s)} s 墙钟 · `, link, note);
  setStatus(run.message ?? '', run.failed);
  showFrame();
}

function start() {
  if (pending) return;
  pause();
  pending = {id:++nextRequest, mode, started:performance.now(), frames:[]};
  ui('run').disabled = true;
  runs[mode].message = '正在初始化 WebGPU';
  runs[mode].failed = false;
  syncTimeline();
  setStatus(runs[mode].message);
  if (!worker) {
    worker = new Worker(new URL('./planar-worker.js?v=planar-runtime-2', import.meta.url), {type:'module'});
    worker.onmessage = receiveWorker;
    worker.onerror = workerFailed;
  }
  worker.postMessage({id:pending.id, action:`benchmark-${mode}`, json:JSON.stringify(setup),
    steps:reference.finalStep, sampleStride:reference.stride, settings:policy});
}

function receivedFrame(data, failed, message) {
  pending.frames.push(data);
  runs[pending.mode] = {
    frames:pending.frames,
    index:pending.frames.length - 1,
    failed,
    message,
    deviceLabel:data.device,
    source:'webgpu',
    wall_s:(performance.now() - pending.started) / 1000,
  };
}

function receiveWorker({data:message}) {
  if (message.id !== pending?.id) return;
  const {data, type} = message;
  const activeRun = runs[pending.mode];
  if (obstacle && data?.layout && (data.layout.length !== grid.layout.length ||
      !data.layout.every((index,i) => index === grid.layout[i]))) {
    workerFailed('WebGPU 的格点顺序与参考不一致，保留最后已配对的流场');
    return;
  }
  if (type === 'benchmark-sample') {
    const progress = `正在推进 · 第 ${data.step} / ${reference.finalStep} 步`;
    receivedFrame(data, false, progress);
    if (mode === pending.mode) {
      setStatus(progress);
      syncTimeline();
      showFrame();
    }
    return;
  }
  if (type === 'steady-progress') {
    activeRun.message = `检查稳态 · 第 ${data.step} 步 · 连续通过 ${data.passing_streak} 窗`;
    if (mode === pending.mode) setStatus(activeRun.message);
    return;
  }
  if (type === 'benchmark-result') {
    const failed = pending.mode === 'steady' && data.steady?.status !== 'settled';
    const result = failed ? '未达到稳态停止条件，显示最后接受的流场'
      : pending.mode === 'steady' ? `达到稳态 · 连续 ${data.steady.passing_streak} 窗通过`
        : `已完成 ${data.step} 步 · 可回放 ${pending.frames.length + 1} 帧`;
    receivedFrame(data, failed, result);
  } else if (type === 'failure') {
    activeRun.failed = true;
    const retained = pending.frames.length ? ` · 保留第 ${pending.frames.at(-1).step} 步的已接受场` : '';
    activeRun.message = `求解失败 · ${message.message}${retained}`;
  } else return;
  const same = mode === pending.mode;
  const completed = runs[pending.mode];
  if (pending.frames.length) {
    const selected=pending.mode, frame=completed.frames.at(-1);
    void saveWorkbenchRecord({kind:'planar-benchmark',page:'planar-benchmark.html',example:obstacle,
      title:selected==='steady'?'二维稳态结果':'二维非稳态回放',step:frame.step,time:frame.time_s,failed:completed.failed,
      blob:new Blob([JSON.stringify({mode:selected,run:completed})],{type:'application/json'})})
      .catch(error=>{ui('status').title='本地存档失败 · '+error.message;});
  }
  pending = undefined;
  if (same) switchMode(mode);
  else ui('run').disabled = false;
}

function workerFailed(reason) {
  const message = typeof reason === 'string' ? reason : 'WebGPU 工作线程失败，保留最后显示的结果';
  worker?.terminate();
  worker = undefined;
  const run = runs[pending?.mode ?? mode];
  if (run) {
    run.failed = true;
    run.message = message;
  }
  pending = undefined;
  ui('run').disabled = false;
  syncTimeline();
  setStatus(message, true);
}

controls.setModes([['startup','非稳态'],['steady','稳态']],switchMode);
panes.forEach((canvas, panel) => canvas.addEventListener('pointermove', event => {
  if (!current || !inspection) return;
  const b = canvas.getBoundingClientRect();
  const i = Math.max(0, Math.min(grid.nx - 1, Math.floor((event.clientX - b.left) / b.width * grid.nx)));
  const j = Math.max(0, Math.min(grid.ny - 1, grid.ny - 1 - Math.floor((event.clientY - b.top) / b.height * grid.ny)));
  const cell = j * grid.nx + i;
  const index = grid.layout ? grid.layout[cell] : cell;
  const k = index === null ? -3 : 3 * index + fields[ui('quantity').value].index;
  const actual = current.field[k];
  const expected = inspection.exact?.[k];
  const tooltip = ui('field-tooltip');
  const title = ['computed-title','reference-title','error-title'].map(id=>ui(id).textContent)[panel];
  const pos = `x ${number((grid.x[i]+grid.x[i+1])/2)} m · y ${number((grid.y[j]+grid.y[j+1])/2)} m`;
  tooltip.innerHTML = `<strong>${title}</strong><div><span>坐标</span><b>${pos}</b></div>` +
    `<div><span>MAC</span><b>${quantity(actual, fields[ui('quantity').value].unit)}</b></div>` +
    (Number.isFinite(expected) ? `<div><span>参考</span><b>${quantity(expected, fields[ui('quantity').value].unit)}</b></div>` +
      `<div><span>差值</span><b>${quantity(actual-expected, fields[ui('quantity').value].unit)}</b></div>` : '') +
    (index === null ? '<div><span>状态</span><b>实体或封闭格</b></div>' : '');
  tooltip.hidden = false;
  tooltip.style.setProperty('left', `${Math.min(event.clientX + 14, window.innerWidth - 270)}px`);
  tooltip.style.setProperty('top', `${Math.min(event.clientY + 14, window.innerHeight - 120)}px`);
}));
panes.forEach(canvas => canvas.addEventListener('pointerleave', () => { ui('field-tooltip').hidden = true; }));
panes.forEach(canvas => canvas.addEventListener('click', event => {
  const b = canvas.getBoundingClientRect();
  const i = Math.max(0, Math.min(grid.nx - 1, Math.floor((event.clientX - b.left) / b.width * grid.nx)));
  const j = Math.max(0, Math.min(grid.ny - 1, grid.ny - 1 - Math.floor((event.clientY - b.top) / b.height * grid.ny)));
  selectedCell = j * grid.nx + i;
  draw();
}));
controls.setQuantities(Object.entries(fields).map(([key,field])=>[key,field.title]),draw);
controls.setRun('运行',start);
ui('matched-frame').onclick = () => {
  const index = latestPairedStartup();
  if (index < 0) return;
  runs.startup.index = index;
  switchMode('startup');
  ui('mode-startup').focus();
};
ui('export').onclick = () => {
  const {field, layout, ...record} = current;
  ui('report-json').value = JSON.stringify({case:setup, mode, ...record, wall_s:runs[mode].wall_s,
    reference:obstacle ? {method:'NGSolve P2/P1',
      fine:reference.metadata.fine, coarse:reference.metadata.coarse,
      backflow_start_x_m:reference.backflowStart, backflow_threshold_u_over_inlet:reference.backflowThreshold} : undefined,
    metrics:inspection.metrics}, null, 2);
  ui('copy-status').textContent = '';
  ui('report').showModal();
};
ui('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(ui('report-json').value);
    ui('copy-status').textContent = '已复制';
  } catch {
    ui('report-json').select();
    ui('copy-status').textContent = '已选中，可用系统快捷键复制';
  }
};
new ResizeObserver(draw).observe(panes[0]);

async function loadPoiseuille() {
  const [input, settings, archive, suite] = await Promise.all([
    fetchJson('samples/planar-poiseuille.json'), fetchJson('samples/planar-poiseuille-steady.json'),
    fetchJson('samples/planar-poiseuille-results.json'), fetchJson('samples/cfd-benchmarks/report.json'),
  ]);
  setup = input;
  policy = settings;
  const transient = suite.cases.find(c => c.id === 'poiseuille');
  const exactSteady = suite.cases.find(c => c.id === 'poiseuille-steady');
  const wall = transient.setup;
  const [nx, ny] = input.grid.cells;
  const [length, height] = input.geometry.bounds_m[1];
  const bc = input.boundary_conditions;
  const native = archive.case;
  const close = (a,b) => Number.isFinite(a) && Math.abs(a-b) <= 1e-7 * Math.max(1e-20, Math.abs(b));
  if (archive.format !== 'lightweight-cfd-planar-poiseuille-v1' ||
      native.physics !== input.physics || native.grid.cells[0] !== nx || native.grid.cells[1] !== ny ||
      !native.geometry.bounds_m.flat().every((v,i) => close(v,input.geometry.bounds_m.flat()[i])) ||
      !close(native.boundary_conditions.inlet_pressure_pa,bc.inlet_pressure_pa) ||
      !close(native.boundary_conditions.outlet_pressure_pa,bc.outlet_pressure_pa) ||
      native.boundary_conditions.bottom !== bc.bottom || native.boundary_conditions.top !== bc.top ||
      !close(native.max_fractional_volume_imbalance_per_step,input.max_fractional_volume_imbalance_per_step) ||
      !close(native.fluid.density_kg_m3,input.fluid.density_kg_m3) ||
      !close(native.fluid.kinematic_viscosity_m2_s,input.fluid.kinematic_viscosity_m2_s) ||
      !close(native.time_step_s,input.time_step_s) ||
      length !== wall.grid_cells[0] * wall.cell_size_m || height !== wall.grid_cells[1] * wall.cell_size_m ||
      ny !== wall.grid_cells[1] || bc.bottom !== 'no_slip' || bc.top !== 'no_slip' ||
      bc.inlet_pressure_pa !== wall.inlet_pressure_pa || bc.outlet_pressure_pa !== wall.outlet_pressure_pa ||
      input.fluid.density_kg_m3 !== wall.density_kg_m3 ||
      input.fluid.kinematic_viscosity_m2_s !== wall.kinematic_viscosity_m2_s ||
      input.time_step_s !== wall.time_step_s) {
    throw new Error('原生场、二维工况和解析参考需要使用同一物理设置');
  }
  const series = transient.references[0].startup.samples;
  reference = {
    startup:new Map(series.map(s => [s.step,s.u_m_s])),
    steady:exactSteady.references[0].series.u.map(([, u]) => u),
    finalStep:series.at(-1).step,
    stride:series[1].step,
  };
  grid = {nx, ny, dy:height/ny, x:Array.from({length:nx+1},(_,i)=>i*length/nx),
    y:Array.from({length:ny+1},(_,j)=>j*height/ny), pout:bc.outlet_pressure_pa,
    pressureDrop:bc.inlet_pressure_pa-bc.outlet_pressure_pa, maxSpeed:Math.max(...reference.steady)};
  selectedCell = Math.floor((ny - 1) / 2) * nx + Math.floor(nx / 2);
  for (const name of ['startup','steady']) {
    const terminal = archive.frames[name];
    let records = [terminal];
    let message, failed;
    if (name === 'startup' && archive.startup_replay) {
      try {
        records = await archivedStartup(archive.startup_replay, terminal);
        message = `已有 ${records.length} 帧非稳态结果，可直接播放`;
      } catch (error) {
        message = `回放存档读取失败，已载入末帧 · ${error.message}`;
        failed = true;
      }
    }
    const frames = records.map(({field_f32_base64:packed,...record}) => ({...record,field:unpack(packed)}));
    runs[name] = {frames,index:frames.length - 1,source:'native',deviceLabel:terminal.device,
      wall_s:terminal.wall_s,message,failed};
  }
  ui('inlet').textContent = quantity(bc.inlet_pressure_pa,'Pa');
  ui('outlet').textContent = quantity(bc.outlet_pressure_pa,'Pa');
  ui('dimensions').textContent = `${length} × ${height} m · ${nx} × ${ny} 格`;
  ui('setup').textContent = `初始全域静止，表压沿流向线性降低 · ρ ${input.fluid.density_kg_m3} kg/m³ · ν ${input.fluid.kinematic_viscosity_m2_s} m²/s · 步长 ${input.time_step_s * 1000} ms`;
  ui('title').textContent = '二维 MAC · 平板 Poiseuille';
}

async function loadObstacle() {
  const [input, archive] = await Promise.all([
    fetchJson(`samples/planar-${obstacle}.json`), fetchJson(`samples/planar-${obstacle}-results.json`),
  ]);
  setup = input;
  policy = archive.policy;
  const matches = (a,b) => typeof a === 'number' ?
    Number.isFinite(b) && Math.abs(a - b) <= 1e-7 * Math.max(1e-20, Math.abs(a)) :
    a && typeof a === 'object' ? b && typeof b === 'object' && Object.keys(a).every(k => matches(a[k],b[k])) : a === b;
  if (archive.format !== 'lightweight-cfd-planar-obstacle-v1' || archive.case_id !== obstacle || !matches(input,archive.case)) {
    throw new Error('MAC 存档与案例物理配置不匹配');
  }
  grid = obstacleComparison(archive, input, unpack);
  const {nx, ny, x0, y0, x1, y1, layout} = grid;
  const middle = Math.floor(ny / 2) * nx + Math.floor(nx * .65);
  selectedCell = layout[middle] === null ? layout.findIndex(i => i !== null) : middle;
  reference = {
    finalStep:archive.frames.startup.step, stride:archive.startup_replay.stride_steps,
    startup:new Map(), steady:grid.decode(archive.frames.steady.reference_f32_base64),
    metadata:archive.reference, backflowStart:archive.backflow_start_x_m,
    backflowThreshold:archive.backflow_threshold_u_over_inlet,
  };
  const records = await archivedStartup(archive.startup_replay, archive.frames.startup);
  const colorLimits = {u:[-.15,1], v:[-.1,.1], p:[-.05,.05]};
  function addToScale(values) {
    for (const [key,{index}] of Object.entries(fields)) {
      const bounds = colorLimits[key];
      for (let i = index; i < values.length; i += 3) {
        if (!Number.isFinite(values[i])) continue;
        bounds[0] = Math.min(bounds[0],values[i]);
        bounds[1] = Math.max(bounds[1],values[i]);
      }
    }
  }
  const decodeRecords = entries => entries.map(({field_f32_base64:packed, reference_f32_base64, ...frame}) => {
    const field = unpack(packed);
    addToScale(field);
    return {...frame, field};
  });
  records.forEach((record,i) => {
    const exact = grid.decode(record.reference_f32_base64);
    addToScale(exact);
    reference.startup.set(record.step, {exact,sensitivity:archive.reference.startup_sensitivity[i]});
  });
  addToScale(reference.steady);
  for (const [name, entries] of [['startup',records], ['steady',[archive.frames.steady]]]) {
    const frames = decodeRecords(entries);
    const end = entries.at(-1);
    const failed = name === 'steady' && end.steady?.status !== 'settled';
    const message = name === 'startup' ? `已有 ${frames.length} 帧非稳态结果，可直接播放` :
      failed ? '已用完稳态步数预算，左图为最后接受场，中央为 FEM 稳态参考' : '已载入经过稳态检查的原生结果';
    runs[name] = {frames,index:frames.length - 1,source:'native',deviceLabel:end.device,wall_s:end.wall_s,message,failed};
  }
  reference.colorLimits = colorLimits;
  const bc = input.boundary_conditions;
  ui('title').textContent = `二维 MAC · ${obstacleNames[obstacle]}`;
  ui('reference-title').textContent = '独立 FEM 参考';
  ui('inlet-label').textContent = '入口目标速度';
  ui('inlet').textContent = quantity(bc.inlet_speed_m_s,'m/s');
  ui('outlet').textContent = quantity(bc.outlet_pressure_pa,'Pa');
  const wall = value => value === 'no_slip' ? '固定无滑移' : '滑移';
  ui('top-wall').textContent = `上壁 · ${wall(bc.top)}`;
  ui('bottom-wall').textContent = `下壁 · ${wall(bc.bottom)}`;
  ui('dimensions').textContent = `${number(x1-x0)} × ${number(y1-y0)} m · ${nx} × ${ny} 格`;
  panes.forEach(canvas => canvas.style.setProperty('--field-ratio', (x1 - x0) / (y1 - y0)));
  const tolerance = input.max_fractional_volume_imbalance_per_step / input.time_step_s;
  ui('setup').textContent = `初始全域静止、表压为零。入口在 ${number(bc.inlet_ramp_steps * input.time_step_s)} s 内升到目标速度，实体无滑移。ρ ${input.fluid.density_kg_m3} kg/m³ · ν ${input.fluid.kinematic_viscosity_m2_s} m²/s · 步长 ${input.time_step_s*1000} ms · 每步散度门槛 ${quantity(tolerance,'s⁻¹')}。`;
  ui('scenario-note').textContent = `回流在 x ≥ ${quantity(reference.backflowStart,'m')} 按 U < ${quantity(grid.threshold,'m/s')} 统计。U、V 的 RMSE 以入口目标速度归一化，p 以入口动压归一化。参考和误差只显示完整流体格。`;
  ui('mesh-tools').querySelector('a').href = `planar.html?example=${obstacle}`;
  ui('mesh-tools').hidden = false;
}

try {
  if (obstacle) await loadObstacle();
  else await loadPoiseuille();
  const savedId=new URLSearchParams(location.search).get('result');
  if (savedId) {
    const saved=await readWorkbenchRecord(savedId);
    if (saved?.kind !== 'planar-benchmark') throw Error('此浏览器找不到该二维结果');
    const record=JSON.parse(await saved.blob.text());
    const expected=runs[record.mode]?.frames[0]?.field.length;
    const frames=record.run?.frames;
    if (expected && frames?.length && frames.every(frame => frame.field?.length === expected)) {
      runs[record.mode]=record.run;
      mode=record.mode;
    } else {
      setStatus('本地存档与当前网格不匹配，已载入内置参考；可点击运行重新计算。', true);
    }
  }
  document.title = ui('title').textContent;
  ui('benchmark').hidden = false;
  ui('export').disabled = false;
  switchMode(mode);
} catch (error) {
  setStatus(String(error), true);
}
