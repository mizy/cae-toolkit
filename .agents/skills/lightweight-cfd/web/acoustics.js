import init,{axial_sound_json,stl_raster_json} from './pkg/lightweight_cfd.js';
import {setupMicrophones} from './microphones.js';
import {defaultCase,downloadJson} from './case-form.js';
const el=id=>document.getElementById(id);
let report,cached,busy=false;
function plot(id,data,start,spacing,xLabel,comparison){
  const canvas=el(id),ctx=canvas.getContext('2d'),dpr=devicePixelRatio;
  const w=canvas.clientWidth,h=Math.max(170,Math.round(w*.48));
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);canvas.style.height=h+'px';ctx.scale(dpr,dpr);
  const left=66,right=w-14,top=12,bottom=h-35;
  let lo=0,hi=0;for(const v of data){lo=Math.min(lo,v);hi=Math.max(hi,v);}
  if(comparison)for(const v of comparison){lo=Math.min(lo,v);hi=Math.max(hi,v);}
  if(hi===lo)hi=lo+1;
  ctx.font='11px monospace';ctx.fillStyle='#b0c5c5';
  for(let j=0;j<=3;j++){
    const y=top+(bottom-top)*j/3;ctx.strokeStyle='#304650';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();
    ctx.fillText((hi-(hi-lo)*j/3).toExponential(1),1,y+4);
  }
  function line(values,color){
    ctx.strokeStyle=color;ctx.lineWidth=1.6;ctx.beginPath();
    values.forEach((v,i)=>{
      const x=left+(right-left)*i/(values.length-1),y=bottom-(bottom-top)*(v-lo)/(hi-lo);
      if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
    });ctx.stroke();
  }
  line(data,'#89e0c6');if(comparison)line(comparison,'#eea370');
  ctx.fillText(start.toFixed(3),left,bottom+20);ctx.textAlign='center';ctx.fillText(xLabel,(left+right)/2,bottom+20);
  ctx.textAlign='right';ctx.fillText((start+spacing*(data.length-1)).toFixed(3),right,bottom+20);
}
function draw(){
  if(!report)return;
  const s=report.signal;
  plot('wave',s.pressure_pa,s.receiver_first_time_s,s.sample_interval_s,'到达时间 (s)');
  plot('spectrum',s.spectrum.hann_psd_pa2_per_hz,0,s.spectrum.bin_width_hz,'频率 (Hz)');
}
async function sampleRun(steps){
  const response=await fetch('./samples/tapered-block-mm.stl');
  if(!response.ok)throw Error('三维 STL 示例读取失败');
  const r=JSON.parse(stl_raster_json(new Uint8Array(await response.arrayBuffer()),.01,.001));
  const resolved=el('source-projection').value==='resolved';
  return JSON.stringify({format:'lightweight-cfd-run-v1',steps,case:{...defaultCase,span:'full',
    pressure:resolved?'learned':'baseline',max_fractional_volume_imbalance_per_step:resolved?2e-6:defaultCase.max_fractional_volume_imbalance_per_step,geometry:{type:'voxel_body',solid_runs:r.solid_runs}}});
}
const exampleDescription=el('source').textContent;
el('source-projection').onchange=()=>{cached=null;};
el('file').onchange=()=>{
  const file=el('file').files[0];cached=null;
  el('source-projection').disabled=Boolean(file);
  el('source').textContent=file?file.name+' · 使用文件中的压力设置':exampleDescription;
};
el('form').oninput=()=>{report=null;el('output').hidden=true;el('save').disabled=true;};
el('form').onsubmit=async event=>{
  event.preventDefault();if(busy)return;busy=true;
  const controls=[...el('form').querySelectorAll('input,select,button')];controls.forEach(c=>c.disabled=true);
  report=null;el('output').hidden=true;el('status').textContent='正在按记录重算受力并处理声压时序';
  try{
    const observer={axial_offset_m:el('offset').valueAsNumber,sound_speed_m_s:el('sound-speed').valueAsNumber,
      reference_pressure_pa:el('ref').valueAsNumber,first_step:el('first').valueAsNumber,band_hz:[el('low').valueAsNumber,el('high').valueAsNumber],samples:Number(el('samples').value)};
    const file=el('file').files[0];
    const inCache=cached&&observer.first_step-2>=cached.force_first_step&&
      observer.first_step+observer.samples+1<cached.force_first_step+cached.streamwise_drag_n.length;
    if(inCache)el('status').textContent='正在复用载荷计算接收点声压';
    const run=inCache?JSON.stringify(cached):(file?await file.text():await sampleRun(observer.first_step+observer.samples+1));
    report=JSON.parse(await axial_sound_json(run,JSON.stringify(observer)));
    if(!inCache)cached=report;
    const s=report.signal, peak=s.spectrum.peak_bin_hz;
    el('delay').textContent=s.travel_time_s.toPrecision(4)+' s';el('rms').textContent=s.ac_rms_pa.toExponential(3)+' Pa';
    el('spl').textContent=s.ac_spl_db===null?'零脉动':s.ac_spl_db.toFixed(2)+' dB';el('peak').textContent=peak===null?'无谱峰':peak.toPrecision(4)+' Hz';
    const band=report.band;
    el('band-result').textContent=band.limits_hz.join('–')+' Hz 频带 · Hann 谱积分 RMS '+band.hann_band_rms_pa.toExponential(3)+' Pa · '+
      (band.hann_band_spl_db===null?'零脉动':band.hann_band_spl_db.toFixed(2)+' dB')+' · 频带内谱峰 '+(band.peak_bin_hz?.toFixed(3)??'—')+' Hz';
    el('resolution').textContent='采样率 '+(1/s.sample_interval_s).toPrecision(5)+' Hz · 频率间隔 '+s.spectrum.bin_width_hz.toPrecision(4)+' Hz · 周期 Hann 窗'+(peak===null?'':' · 峰频处差分幅值响应 '+(100*report.peak_derivative_amplitude_ratio).toFixed(1)+'%');
    if(peak===s.spectrum.bin_width_hz)el('resolution').textContent+=' · 主峰位于首个非零频点，当前记录无法分辨更低的峰频';
    const peakInfo=peak===null?'':('；峰频处 kD = '+report.peak_k_times_diagonal.toPrecision(3)+'，kR = '+report.peak_k_times_distance.toPrecision(3));
    el('validity').textContent='接收距离与源尺度之比 R/D = '+report.receiver_distance_over_diagonal.toPrecision(3)+peakInfo+'。适用频段需同时满足 kD ≪ 1、kR ≫ 1 和 R/D ≫ 1。';
    const check=report.source_projection;
    el('load-quality').textContent=check?'声源已核对至第 '+check.checked_through_step+' 步 · 全程最大散度 '+
      check.peak_divergence_per_s.toPrecision(4)+' s⁻¹ · 容差 '+check.tolerance_per_s.toPrecision(4)+' s⁻¹':
      '此载荷记录未保存逐步投影检查的峰值。';
    el('output').hidden=false;draw();
    const previous=report.source_run.solver_revision;
    el('status').textContent=previous&&previous!==report.force_solver_revision?'计算完成 · 源记录与本次求解器版本不同':(report.load_origin==='stored-force-window'?'计算完成 · 复用了载荷窗口':'计算完成 · 已重算载荷');
  }catch(e){el('status').textContent='分析停止 · '+(e.message||e);}
  finally{busy=false;controls.forEach(c=>c.disabled=false);el('source-projection').disabled=Boolean(el('file').files[0]);el('save').disabled=!report;}
};
el('save').onclick=()=>downloadJson('axial-dipole.json',[JSON.stringify(report)]);
window.addEventListener('resize',draw);
init().then(()=>{el('analyze').disabled=false;return setupMicrophones(plot);}).catch(e=>{el('mic-status').textContent='加载失败 · '+String(e);if(el('analyze').disabled)el('status').textContent=String(e);});
