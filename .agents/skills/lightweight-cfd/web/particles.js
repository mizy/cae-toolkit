import init, {dispersed_run_json} from './pkg/lightweight_cfd.js';
import {downloadJson} from './case-form.js';

const el = id => document.getElementById(id);
const colors = ['#83ddc5','#8cc2ff','#ffba75','#cba4ff'];
const statusIds = ['suspended','outlet','deposited','upstream'];
let report, animation, inputRun, embeddedCloud, busy = false;
let readingRun = false, ready = false;

function stop() {
  cancelAnimationFrame(animation);
  animation = null;
  el('animate').textContent = '播放轨迹';
}

function draw() {
  if (!report) return;
  const index = Number(el('frame').value), frame = report.snapshots[index];
  const counts = [0,0,0,0];
  let peak = 0;
  for (const row of frame.particles) {
    counts[row[3]]++;
    peak = Math.max(peak,row[7]);
  }
  statusIds.forEach((id,i) => { el(id).textContent = counts[i]; });
  const config = report.carrier_run.case;
  el('time').textContent = (frame.step*config.time_step_s).toFixed(4)+' s · 第 '+frame.step+' 步';
  const canvas = el('tracks'), ctx = canvas.getContext('2d');
  const width = canvas.clientWidth, height = width*40/96;
  canvas.width = Math.round(width*devicePixelRatio);
  canvas.height = Math.round(height*devicePixelRatio);
  ctx.scale(canvas.width/width,canvas.height/height);
  const [nx,ny] = report.grid, dx = config.cell_size_m;
  const left = 39, right = width-15, top = 10, bottom = height-24;
  const x = value => left+(right-left)*value/(nx*dx);
  const y = value => bottom-(bottom-top)*value/(ny*dx);
  ctx.fillStyle = '#0c1922'; ctx.fillRect(0,0,width,height);
  ctx.font = '11px monospace';ctx.fillStyle = '#adc4c6';ctx.strokeStyle = '#304650';
  for (let j=0;j<=2;j++) {
    const metres = ny*dx*j/2;
    ctx.beginPath();ctx.moveTo(left,y(metres));ctx.lineTo(right,y(metres));ctx.stroke();
    ctx.fillText(metres.toFixed(2),2,y(metres)+4);
  }
  ctx.fillText('0',left,bottom+16);ctx.textAlign = 'right';
  ctx.fillText((nx*dx).toPrecision(3)+' m',right,bottom+16);ctx.textAlign = 'left';
  ctx.fillStyle = '#4a6269';
  for (const i of report.projected_solid_cells) {
    ctx.fillRect(x((i%nx)*dx),y((Math.floor(i/nx)+1)*dx),(right-left)/nx+.3,(bottom-top)/ny+.3);
  }
  const stride = Math.ceil(frame.particles.length/240);
  const timeStride = Math.max(1,Math.ceil(index/1500));
  ctx.lineWidth = 1.3;
  for (let seed=0;seed<frame.particles.length;seed+=stride) {
    const now = frame.particles[seed];
    ctx.strokeStyle = ctx.fillStyle = colors[now[3]];
    ctx.globalAlpha = .72;ctx.beginPath();
    for (let i=0;i<index;i+=timeStride) {
      const pt = report.snapshots[i].particles[seed];
      if (i===0) ctx.moveTo(x(pt[0]),y(pt[1]));
      else ctx.lineTo(x(pt[0]),y(pt[1]));
      if (pt[3]!==0) break;
    }
    if (index>0) ctx.lineTo(x(now[0]),y(now[1]));
    ctx.stroke();ctx.globalAlpha = 1;ctx.beginPath();ctx.arc(x(now[0]),y(now[1]),2.7,0,2*Math.PI);ctx.fill();
  }
  const detail = stride===1?'':' · 图中每 '+stride+' 颗绘制一条，计数包含全部颗粒';
  el('diagnostics').textContent = '粒径 '+(report.cloud.diameter_m*1e6).toPrecision(4)+' μm · 密度 '+Number(report.cloud.density_kg_m3.toPrecision(5))+' kg/m³ · 颗粒响应时间 '+
    (report.response_time_s*1000).toPrecision(4)+' ms · 截至此时最大相对雷诺数 '+peak.toPrecision(3)+detail;
}

el('frame').oninput = () => {stop();draw();};
el('animate').onclick = () => {
  if (animation!=null) {stop();return;}
  if (!report || report.snapshots.length<2) return;
  const slider = el('frame');
  if (slider.value===slider.max) slider.value=0;
  let index = Number(slider.value);
  const dt = report.carrier_run.case.time_step_s, firstStep = report.snapshots[index].step, start = performance.now();
  el('animate').textContent = '暂停轨迹';
  function tick(now) {
    const step = firstStep+(now-start)/(1000*dt);
    while (index+1<report.snapshots.length && report.snapshots[index+1].step<=step) index++;
    if (slider.value!==String(index)) {slider.value=index;draw();}
    if (index+1<report.snapshots.length) animation = requestAnimationFrame(tick); else stop();
  }
  draw();animation = requestAnimationFrame(tick);
};
function lock(locked) {
  for (const input of el('setup').querySelectorAll('input,button')) input.disabled = locked;
  if (!locked) {
    const custom = Boolean(el('cloud-file').files.length || embeddedCloud);
    el('compute').disabled = !ready || readingRun;
    el('density').disabled = el('diameter').disabled = custom;
    el('save').disabled = !report;
  }
}
el('setup').oninput = () => {
  stop();report=null;el('output').hidden=true;el('status').textContent='';lock(false);
};
el('run-file').onchange = async () => {
  const file = el('run-file').files[0];
  inputRun=null;embeddedCloud=null;readingRun=Boolean(file);lock(false);
  if (!file) return;
  try {
    const input=JSON.parse(await file.text());
    if (el('run-file').files[0]!==file) return;
    if (input.format==='lightweight-cfd-stokes-cloud-v1') {
      if (!input.cloud || !input.carrier_run) throw Error('轨迹文件缺少释放条件或流场运行');
      inputRun=JSON.stringify(input.carrier_run);
      embeddedCloud=JSON.stringify(input.cloud);
      el('status').textContent='已载入轨迹记录中的流场和颗粒配置';
    } else {
      inputRun=JSON.stringify(input);
    }
  } catch (e) {
    if (el('run-file').files[0]===file) el('status').textContent='读取失败 · '+(e.message||e);
  } finally {
    if (el('run-file').files[0]===file) {
      readingRun=false;lock(false);
    }
  }
};
el('setup').onsubmit = async event => {
  event.preventDefault();if (busy) return;
  busy=true;stop();lock(true);report=null;el('output').hidden=true;
  el('status').textContent='正在重算流场并跟踪颗粒…';
  try {
    const runFile = el('run-file').files[0], cloudFile = el('cloud-file').files[0];
    if (runFile && !inputRun) throw Error('请选择有效的运行或轨迹 JSON');
    const carrier = runFile ? inputRun : await fetch('./samples/square-particle-run.json').then(r=>{
      if (!r.ok) throw Error('方柱示例读取失败');
      return r.text();
    });
    let cloud;
    if (cloudFile) cloud = await cloudFile.text();
    else if (embeddedCloud) cloud = embeddedCloud;
    else {
      const response = await fetch('./samples/particle-cloud.json');
      if (!response.ok) throw Error('示例颗粒文件读取失败');
      const sample = await response.json();
      sample.diameter_m = el('diameter').valueAsNumber*1e-6;
      sample.density_kg_m3 = el('density').valueAsNumber;
      cloud = JSON.stringify(sample);
    }
    report = JSON.parse(await dispersed_run_json(carrier,cloud));
    const max = report.snapshots.length-1;
    el('frame').max=max;el('frame').value=max;el('animate').disabled=max===0;
    el('output').hidden=false;draw();
    const previous=report.carrier_run.solver_revision;
    el('status').textContent='计算完成 · '+report.cloud.seeds.length+' 颗 · '+report.snapshots.length+' 帧'+
      (previous && previous!==report.solver_revision?' · 已用当前求解器版本复算':'');
  } catch (e) {report=null;el('output').hidden=true;el('status').textContent='计算停止 · '+(e.message||e);}
  finally {busy=false;lock(false);}
};
el('save').onclick = () => downloadJson('particle-trajectories.json',[JSON.stringify(report)]);
window.addEventListener('resize',draw);
init().then(()=>{ready=true;lock(false);}).catch(e=>{el('status').textContent='初始化失败 · '+e;});
