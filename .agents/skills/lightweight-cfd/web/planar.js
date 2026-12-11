import {loadLocalInput,readWorkbenchRecord,saveWorkbenchConfig,saveWorkbenchRecord} from './workbench-records.js';
import {mountPlanarControls} from './planar-workbench.js?v=4';

const presets = {
  channel: {title: '平直风道', steps: 300},
  ramp: {title: '35° 折角扩张风道', steps: 1600},
  square: {title: '方柱绕流', steps: 640},
};
const quantity = {
  speed: ['速度 · m/s', v => Math.hypot(v[0], v[1])],
  u: ['流向速度 · m/s', v => v[0]],
  v: ['横向速度 · m/s', v => v[1]],
  pressure: ['压力 · Pa', v => v[2]],
  divergence: ['散度 · s⁻¹', (_, i, solver) => solver.divergence[i]],
};
const unsigned = ['#173451', '#236a94', '#31a599', '#f2d47d'];
const signed = ['#4f96dc', '#162e3c', '#f8aa73'];
const get = id => document.getElementById(id);
const workbench = mountPlanarControls(document.querySelector('.planar-commands'),get('editor-result'));
const {setStatus:statusText} = workbench;
const canvas = get('flow-field');
const ctx = canvas.getContext('2d');
const json = get('case-json');
const steps = get('steps');
const run = get('run');
const apply = get('apply');
const restore = get('restore');
const download = get('download');
const choice = new URLSearchParams(location.search).get('example');
const example = Object.hasOwn(presets, choice) ? choice : 'channel';
const {title, steps: initialSteps} = presets[example];
const worker = new Worker(new URL('./planar-worker.js?v=planar-runtime-2', import.meta.url), {type: 'module'});
let presetJson, packet, result, submitted, accepted, request = 0;
let busy = true;
let changedGrid = false;
steps.value = initialSteps;
get('case-title').textContent = title;
document.title = title + ' · 二维 MAC';

function controls(next) {
  busy = next;
  json.readOnly = busy;
  steps.disabled = busy;
  run.disabled = busy || !presetJson;
  apply.disabled = busy || !presetJson;
  restore.disabled = busy || !presetJson;
  download.disabled = busy || !result;
}

function start(action) {
  if (busy) return;
  if (action === 'run' && !steps.reportValidity()) return;
  const count = Number(steps.value);
  if (action === 'run' && (!Number.isInteger(count) || count < 1)) {
    statusText('输入大于零的整数步数', true);
    return;
  }
  changedGrid = action === 'mesh' && presetJson !== undefined && accepted !== undefined && json.value !== accepted;
  submitted = json.value;
  controls(true);
  statusText(action === 'mesh' ? '正在检查网格' : '正在初始化 WebGPU');
  worker.postMessage({id: ++request, action, json: submitted, steps: count});
}

function loadPacket(data) {
  packet = data;
  result = data.cell_field ? data : undefined;
  if (result?.face_field) {
    result.divergence = new Float64Array(result.cell_field.length);
    for (const [i, face] of data.grid.faces.entries()) {
      if (face.negative_cell !== null) result.divergence[face.negative_cell] += data.face_field[i][1];
      if (face.positive_cell !== null) result.divergence[face.positive_cell] -= data.face_field[i][1];
    }
    for (const cell of data.grid.cells) {
      if (cell.value_index === null) continue;
      const [a, b] = cell.bounds_m;
      result.divergence[cell.value_index] /= (b[0] - a[0]) * (b[1] - a[1]) * cell.fluid_fraction;
    }
  }
  accepted = submitted;
  get('mesh-summary').textContent = data.grid.fluid_cells + ' / ' + data.grid.cut_cells;
  workbench.setTime(result ? `${result.time_s.toFixed(3)} s · 第 ${result.step} 步` : '');
  get('flow-rate').textContent = result ? result.inlet_flux_m2_s.toFixed(4) + ' / ' + result.outlet_flux_m2_s.toFixed(4) + ' m²/s' : '—';
  get('divergence').textContent = result ? result.peak.max_abs_divergence_s_inv.toPrecision(3) + ' s⁻¹' : '—';
  draw();
}

function receive({data: message}) {
  if (message.id !== request) return;
  if (message.type === 'run-frame') {
    loadPacket(message.data);
    statusText('实时推进 · 已接受 ' + message.data.step + ' / ' + steps.value + ' 步');
    return;
  }
  if (message.data) loadPacket(message.data);
  if (message.data?.cell_field) {
    const step=message.data.step;
    const record={format:'lightweight-cfd-planar-field-v1',case:JSON.parse(submitted), field:message.data};
    void saveWorkbenchRecord({kind:'planar-field',page:'planar.html',configure:'planar.html',
      title:'二维场快照 · 第 '+step+' 步',step,time:message.data.time_s,failed:message.type==='failure',
      blob:new Blob([JSON.stringify(record)],{type:'application/json'})})
      .catch(error=>{status.title='本地存档失败 · '+error.message;});
  }
  if (message.type === 'failure') {
    const last = message.data ? '。已保留第 ' + message.data.step + ' 步' : '';
    statusText(message.message + last, true);
  } else if (result) {
    statusText('已完成 ' + result.step + ' 步');
  } else {
    statusText('网格就绪');
    if (changedGrid) void saveWorkbenchConfig(JSON.parse(submitted))
      .catch(error=>statusText('网格已生成，本地工况保存失败 · '+error.message,true));
  }
  changedGrid=false;
  controls(false);
}

function interpColor(palette, position) {
  const index = Math.min(Math.max(position, 0), 1) * (palette.length - 1);
  const a = palette[Math.floor(index)], b = palette[Math.ceil(index)];
  const t = index - Math.floor(index);
  const rgb = [1, 3, 5].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - t) + parseInt(b.slice(i, i + 2), 16) * t));
  return 'rgb(' + rgb.join(',') + ')';
}

function draw() {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!(width > 0 && height > 0)) return;
  const dpr = Math.min(2, devicePixelRatio);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#091820';
  ctx.fillRect(0, 0, width, height);
  get('legend').hidden = !result;
  if (!packet) return;

  const {geometry: {bounds_m: [lo, hi], solids}} = packet.case;
  const extent = [hi[0] - lo[0], hi[1] - lo[1]];
  const scale = Math.min((width - 34) / extent[0], (height - 36) / extent[1]);
  const left = (width - extent[0] * scale) / 2;
  const bottom = (height + extent[1] * scale) / 2;
  const x = p => left + (p - lo[0]) * scale;
  const y = p => bottom - (p - lo[1]) * scale;
  const selected = get('quantity').value;
  const [unit, inspect] = quantity[selected];
  let values, low = 0, high = 1, palette = unsigned;
  if (result) {
    values = result.cell_field.map((v, i) => inspect(v, i, result));
    low = Infinity;
    high = -Infinity;
    for (const v of values) { low = Math.min(low, v); high = Math.max(high, v); }
    if (low < 0 && high > 0 && selected !== 'speed') {
      high = Math.max(-low, high);
      low = -high;
      palette = signed;
    }
    canvas.setAttribute('aria-label', `${title}，${unit}，物理时间 ${result.time_s.toFixed(3)} s`);
    get('unit').textContent = unit;
    get('low').textContent = low.toPrecision(3);
    get('high').textContent = high.toPrecision(3);
    get('scale').style.background = 'linear-gradient(90deg,' + palette.join(',') + ')';
  }
  for (const cell of packet.grid.cells) {
    const [a, b] = cell.bounds_m;
    const i = cell.value_index;
    ctx.fillStyle = i === null ? '#26353c' : values ? interpColor(palette, (values[i] - low) / (high - low || 1)) : '#204352';
    ctx.fillRect(x(a[0]), y(b[1]), (b[0] - a[0]) * scale + 0.25, (b[1] - a[1]) * scale + 0.25);
    if (get('grid').checked && i !== null) {
      ctx.strokeStyle = '#081d278a';
      ctx.lineWidth = 0.55;
      ctx.strokeRect(x(a[0]), y(b[1]), (b[0] - a[0]) * scale, (b[1] - a[1]) * scale);
    }
  }
  for (const solid of solids) {
    ctx.beginPath();
    for (const [i, p] of solid.entries()) {
      if (!i) ctx.moveTo(x(p[0]), y(p[1]));
      else ctx.lineTo(x(p[0]), y(p[1]));
    }
    ctx.closePath();
    ctx.fillStyle = '#26353c';
    ctx.strokeStyle = '#d6e1db';
    ctx.lineWidth = 1;
    ctx.fill();
    ctx.stroke();
  }
  ctx.strokeStyle = '#92aebb';
  ctx.lineWidth = 1;
  ctx.strokeRect(left, y(hi[1]), extent[0] * scale, extent[1] * scale);
}

worker.addEventListener('message', receive);
worker.addEventListener('error', event => {
  statusText(event.message || '求解器加载失败', true);
  controls(false);
});
workbench.setRun('运行',() => start('run'));
run.disabled = true;
apply.onclick = () => start('mesh');
restore.onclick = () => { json.value = presetJson; start('mesh'); };
download.onclick = () => {
  if (!result) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(result)], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'planar-mac-' + result.step + '.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
json.addEventListener('input', () => {
  if (!busy && json.value !== accepted) statusText('JSON 已修改，更新网格或计算后应用');
});
workbench.setQuantities([
  ['speed','速度大小'], ['u','流向速度 U'], ['v','横向速度 V'], ['pressure','表压 p'], ['divergence','散度'],
],draw);
get('grid').onchange = draw;
new ResizeObserver(draw).observe(canvas);
try {
  const params=new URLSearchParams(location.search);
  const saved=params.has('result') ? await readWorkbenchRecord(params.get('result')) : await loadLocalInput();
  if (saved) {
    const record=JSON.parse(await saved.blob.text());
    presetJson=JSON.stringify(saved.kind==='planar-field'?record.case:record,null,2);
    json.value=presetJson;
    controls(false);
    if (params.has('result')) {
      if (saved.kind!=='planar-field' || !record.field?.cell_field) throw Error('缺少保存的二维流场');
      submitted=presetJson;
      loadPacket(record.field);
      statusText(saved.failed?'已中断 · 最后接受场':'已保存场 · 第 '+record.field.step+' 步',Boolean(saved.failed));
      controls(false);
    } else start('mesh');
  } else {
    const response = await fetch('samples/planar-' + example + '.json');
    if (!response.ok) throw Error('无法载入二维算例');
    presetJson = await response.text();
    json.value = presetJson;
    controls(false);
    start('mesh');
  }
} catch (error) {
  statusText(String(error), true);
  controls(false);
}
