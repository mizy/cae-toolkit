import {FRAME_STRIDE,recordBatch} from './run-history.js';
import {showSectionProfiles} from './sections.js';
import {columnsFor,thermalColumns,thermalSummary} from './thermal.js';
import init,{Solver,solver_revision,compare_rasters_json} from './pkg/lightweight_cfd.js';
import {defaultCase,downloadJson} from './case-form.js';

const el=id=>document.getElementById(id);
const rotation=Math.PI/12;
const rotatedSquare=[[-.04,-.04],[.04,-.04],[.04,.04],[-.04,.04]].map(([x,y])=>[
  .26+x*Math.cos(rotation)-y*Math.sin(rotation), .21+x*Math.sin(rotation)+y*Math.cos(rotation)
]);
let defaults=[defaultCase,{...defaultCase,geometry:{type:'polygon',vertices_m:rotatedSquare}}];
const files=['case-a','case-b'].map(el);
let cancelled=false,report;
const example=new URLSearchParams(location.search).get('example');
const heatExample=example==='heat'||example==='phase-store';
let defaultLabels=['默认方柱 · 0°','同一方柱 · 旋转 15°'];
let splitterReference;
let presetDescription=el('comparison-description').textContent;
const ready=(async()=>{
  await init();
  if(example==='splitter'||example==='pressure-splitter'){
    const ports=example==='pressure-splitter';
    const response=await fetch(ports?'./samples/pressure-splitter.json':'./samples/splitter-channel.json');
    if(!response.ok)throw Error('分流风道示例读取失败');
    const a=await response.json(),b=structuredClone(a);
    b.geometry.y_min_m=.06;b.geometry.y_max_m=.36;
    defaults=[a,b];defaultLabels=['A · 对称分流','B · 分流体上移 10 mm'];
    document.querySelector('h1').textContent=ports?'定压差风道比较':'分流风道比较';el('compare-inputs').open=false;
    el('label-a').textContent=defaultLabels[0];el('label-b').textContent=defaultLabels[1];
    el('comparison-description').textContent='同一入口下，将分流体上移 10 mm，下支路间隙从 50 增至 60 mm，上支路从 50 减至 40 mm。';
    if(ports)el('comparison-description').textContent='两个风道均施加 0.18 Pa 端面静压差。将分流体上移 10 mm，比较实算总流量和两支路的分配。';
    el('measure-sections').checked=true;el('end').value=4;el('window').value=.8;
    splitterReference=await fetch(ports?'./samples/pressure-splitter-refinement.json':'./samples/splitter-refinement.json')
      .then(r=>r.ok?r.json():null).catch(()=>null);
  }
  if(heatExample){
    const response=await fetch(example==='phase-store'?'./samples/phase-store.json':'./samples/heated-block.json');
    if(!response.ok)throw Error('受热方柱示例载入失败 · HTTP '+response.status);
    const a=await response.json();
    const k=a.thermal.solid_conductivity_w_m_k;
    defaults=[a,{...a,thermal:{...a.thermal,solid_conductivity_w_m_k:2*k}}];
    defaultLabels=['A · 固体导热系数 '+k+' W/(m·K)','B · 固体导热系数 '+(2*k)+' W/(m·K)'];
    el('comparison-description').textContent='同一受热方柱的固体导热系数在 B 中加倍。两组采用相同的初温、热源、入口和结束时间。';
    if(example==='phase-store'){
      const sensible=structuredClone(a);delete sensible.thermal.melting;
      defaults=[sensible,a];defaultLabels=['A · 仅显热','B · 显热和相变潜热'];
      el('comparison-description').textContent='同一封装材料和体积热源。在 B 中开启焓法相变，比较相同时刻的温度和潜热储存率。';
    }
    el('label-a').textContent=defaultLabels[0];el('label-b').textContent=defaultLabels[1];
  }
  presetDescription=el('comparison-description').textContent;
})();

function clearReport(){
  report=undefined;el('pressure-comparison').hidden=true;el('splitter-reference').hidden=true;el('raster-comparison').hidden=true;el('section-results').hidden=true;el('section-results').replaceChildren();el('comparison-output').hidden=true;el('download').disabled=true;
}
files.forEach((input,i)=>input.onchange=()=>{
  el(i?'label-b':'label-a').textContent=input.files[0]?.name || defaultLabels[i];
  const uploaded=files.some(control=>control.files.length);
  if(example==='splitter'||example==='pressure-splitter')document.querySelector('h1').textContent=uploaded?'比较两个工况':example==='splitter'?'分流风道比较':'定压差风道比较';
  el('comparison-description').textContent=uploaded?'按载入的工况比较相同物理时刻的结果。':presetDescription;
  clearReport();
});
el('comparison').oninput=clearReport;

function resolveCase(c,end){
  const config=JSON.parse(Solver.validate_case_json(JSON.stringify(c)));
  const steps=Math.round(end/config.time_step_s);
  // Ignore JSON/FP32 representation differences in dt, but require a common step endpoint.
  if(!Number.isSafeInteger(steps)||steps<1||steps>0xffffffff ||
     Math.abs(end-steps*config.time_step_s)>Math.min(config.time_step_s*.01,1e-6*end)){
    throw Error('结束时间必须是两个工况时间步的整数倍');
  }
  return {config,steps};
}
async function simulate({config,steps},tail,label,measureSections){
  const t0=performance.now();
  const s=await Solver.from_case_json(JSON.stringify(config));
  const device=s.gpu_device();
  try{
    const setupMs=performance.now()-t0;
    const dt=config.time_step_s, end=steps*dt;
    const learned=config.pressure!=='baseline',speed=config.inlet_speed_m_s;
    const batches=[];
    let completed=0,integral=0,low=Infinity,high=-Infinity,worst=0,force=0,lift=0;
    while(completed<steps){
      if(cancelled)throw Error('比较已停止');
      const n=Math.min(16,steps-completed);
      const frames=await s.frames(speed,4,learned,n);
      if(measureSections)recordBatch(batches,n);
      for(let i=0;i<n;i++){
        const m=FRAME_STRIDE*i;force=frames[m];lift=frames[m+7];worst=Math.max(worst,frames[m+4]);
        const time=(++completed)*dt;
        const overlap=Math.min(dt,Math.max(0,time-(end-tail)));
        if(overlap>0){integral+=force*overlap;low=Math.min(low,force);high=Math.max(high,force);}
      }
      el('progress').textContent='正在计算 '+label+' · '+completed+' / '+steps+' 步';
    }
    if(cancelled)throw Error('比较已停止');
    const [dp,qin,qout]=s.flow_metrics();
    const span=8*config.cell_size_m;
    const total=config.geometry.type==='voxel_body'?{span_length_m:span,drag_n:force*span,lift_n:lift*span,mean_drag_n:integral/tail*span,drag_range_n:(high-low)*span,inlet_flow_m3_s:qin*span,outlet_flow_m3_s:qout*span}:{};
    if(config.inlet==='pressure'){
      Object.assign(total,{inlet_flow_m3_s:qin*span,outlet_flow_m3_s:qout*span,
        prescribed_pressure_drop_pa:config.inlet_pressure_pa-config.outlet_pressure_pa,momentum_transport_number:s.momentum_transport_number()});
    }
    let heat={};
    if(config.thermal){
      const metrics=s.thermal_metrics();
      if(metrics.length!==columnsFor(config).length)throw new Error('最终热收支数据不完整');
      heat={final_thermal:thermalSummary(metrics,config)};
    }
    let measured={};
    if(measureSections){
      const run={format:'lightweight-cfd-run-v1',case:config,steps,batches};
      const t=performance.now();
      measured={section_run:JSON.parse(await s.export_flow_sections(JSON.stringify(run))),section_measurement_ms:performance.now()-t};
    }
    return {...total,...heat,...measured,case:config,steps,initial_condition:config.initial_flow?'streamfunction_seed':config.wake_pulse?'wake_pulse':'rest',inlet_ramp_steps:config.inlet==='pressure'?0:60,time_s:end,drag_n_per_m:force,lift_n_per_m:lift,mean_drag_n_per_m:integral/tail,
      drag_range_n_per_m:high-low,pressure_drop_pa:dp,inlet_flow_m2_s:qin,outlet_flow_m2_s:qout,
      flow_imbalance_m2_s:qout-qin,max_divergence_s_inv:worst,tolerance_s_inv:s.divergence_tolerance_per_s(),
      pressure_path:s.pressure_path(learned),raster:JSON.parse(Solver.raster_info_json(JSON.stringify(config))),
      setup_ms:setupMs,elapsed_ms:performance.now()-t0,device:s.device_description()};
  }finally{s.free();device.destroy();}
}
const rows=[
  ['末段平均阻力 (N/m)','mean_drag_n_per_m'],['末段阻力极差 (N/m)','drag_range_n_per_m'],
  ['最终瞬时阻力 (N/m)','drag_n_per_m'],['最终瞬时升力 (+y, N/m)','lift_n_per_m'],['最终截面静压差 (Pa)','pressure_drop_pa'],
  ['入口流量 (m²/s)','inlet_flow_m2_s'],['出口流量 (m²/s)','outlet_flow_m2_s'],
  ['出口减入口流量 (m²/s)','flow_imbalance_m2_s'],['最大散度 (s⁻¹)','max_divergence_s_inv'],['散度容差 (s⁻¹)','tolerance_s_inv'],
['含初始化耗时 (ms)','elapsed_ms']
];
function showReport(a,b){
  const body=el('measurements');body.replaceChildren();
  const compared=[...rows];
  const volumeA=a.case.geometry.type==='voxel_body',volumeB=b.case.geometry.type==='voxel_body';
  if(a.case.inlet==='pressure'||b.case.inlet==='pressure'){
    compared.unshift(['给定端面静压差 (Pa)',r=>r.prescribed_pressure_drop_pa??null]);
    if(!(volumeA&&volumeB))compared.unshift(['入口体积流量 (m³/s)',r=>r.inlet_flow_m2_s*8*r.case.cell_size_m],
      ['出口体积流量 (m³/s)',r=>r.outlet_flow_m2_s*8*r.case.cell_size_m]);
  }
  if(!volumeA||!volumeB)compared.push(['截面积误差 (%)',r=>Number.isFinite(r.raster.area_error_fraction)?100*r.raster.area_error_fraction:null]);
  if(volumeA||volumeB){
    compared.unshift(['末段平均总阻力 (N)',r=>r.mean_drag_n??null],['最终总阻力 (N)',r=>r.drag_n??null],['最终总升力 (+y, N)',r=>r.lift_n??null],
      ['入口体积流量 (m³/s)',r=>r.inlet_flow_m3_s??null],['出口体积流量 (m³/s)',r=>r.outlet_flow_m3_s??null]);
    compared.push(['体积误差 (%)',r=>Number.isFinite(r.raster.volume_error_fraction)?100*r.raster.volume_error_fraction:null]);
  }
  if(a.final_thermal||b.final_thermal){
    const q=(index,scale=1)=>r=>r.final_thermal?
      r.final_thermal[thermalColumns[index]]*(scale==='span'?r.span_length_m:1):null;
    compared.push(['最高温度 (K)',q(1)],['出口混合温度 (K)',q(2)],
      ['出口减入口温度 (K)',r=>r.final_thermal?r.final_thermal.outlet_bulk_temperature_k-r.case.thermal.inlet_temperature_k:null]);
    const powers=['固体热源','边界净导热输入','对流净流出','储热率','能量收支误差','固体传给流体','固体储热率'];
    powers.forEach((name,k)=>{
      compared.push([name+' (W/m)',q(3+k)]);
      if(volumeA&&volumeB)compared.push([name+' (W)',q(3+k,'span')]);
    });
  }
  if(a.case.thermal?.melting||b.case.thermal?.melting){
    compared.push(['平均液相分数 (%)',r=>r.case.thermal?.melting?100*r.final_thermal.liquid_fraction_mean:null],
      ['潜热储存率 (W/m)',r=>r.final_thermal?.latent_storage_rate_w_per_m??null]);
  }
  for(const [label,key] of compared){
    const get=typeof key==='function'?key:r=>r[key], av=get(a),bv=get(b);
    const row=body.insertRow();
    for(const value of [label,av??'—',bv??'—',av===null||bv===null?'—':bv-av]){
      row.insertCell().textContent=typeof value==='number'?Number(value.toPrecision(6)).toString():value;
    }
  }
  if(a.prescribed_pressure_drop_pa!==undefined && a.prescribed_pressure_drop_pa===b.prescribed_pressure_drop_pa){
    const note=el('pressure-comparison');note.hidden=false;
    let change='';
    if(a.outlet_flow_m3_s>0 && b.outlet_flow_m3_s>=0){
      const percent=100*(b.outlet_flow_m3_s/a.outlet_flow_m3_s-1);
      change='（'+percent.toLocaleString('zh-CN',{signDisplay:'exceptZero',minimumFractionDigits:2,maximumFractionDigits:2})+'%）';
    }
    note.textContent='同一端面压差 '+Number(a.prescribed_pressure_drop_pa.toPrecision(5))+' Pa · 出口流量 A '+
      Number((1000*a.outlet_flow_m3_s).toPrecision(5))+' → B '+Number((1000*b.outlet_flow_m3_s).toPrecision(5))+' L/s '+change;
  }
  const grid=report.raster_comparison,note=el('raster-comparison');
  note.hidden=grid.same_physical_lattice && !grid.input_geometry_differs;
  note.textContent=!grid.same_physical_lattice?'两种几何使用不同网格间距，无法逐格对照。':
    grid.changed_solid_cells===0?'两组几何输入在当前网格上得到完全相同的固体掩码，这一级网格无法分辨该改型。':
    '两组几何在同一物理网格上有 '+grid.changed_solid_cells+' 个体元的流固分类不同。';
  el('comparison-output').hidden=false;el('download').disabled=false;
}
el('cancel').onclick=()=>{cancelled=true;};
el('download').onclick=()=>downloadJson('flow-comparison.json',[JSON.stringify(report,null,2)]);
el('comparison').onsubmit=async event=>{
  event.preventDefault();clearReport();cancelled=false;
  const inputs=[...files,el('end'),el('window'),el('compare'),el('measure-sections')];
  inputs.forEach(x=>x.disabled=true); el('cancel').disabled=false;
  el('progress').textContent='正在校验工况';
  try{
    await ready;
    const start=performance.now();
    const end=el('end').valueAsNumber,tail=el('window').valueAsNumber;
    if(!(end>0&&tail>0&&tail<=end))throw Error('末段统计时长必须大于零，且不超过结束时间');
    const cases=await Promise.all(files.map(async (input,i)=>{
      const f=input.files[0];return resolveCase(f?JSON.parse(await f.text()):defaults[i],end);
    }));
    const measure=el('measure-sections').checked;
    const a=await simulate(cases[0],tail,'A',measure), b=await simulate(cases[1],tail,'B',measure);
    if(cancelled)throw Error('比较已停止');
    const rasterComparison=JSON.parse(compare_rasters_json(JSON.stringify(a.case),JSON.stringify(b.case)));
    report={raster_comparison:rasterComparison,comparison_elapsed_ms:performance.now()-start,format:'lightweight-cfd-comparison-v1',solver_revision:solver_revision(),end_time_s:end,
      window_s:tail,initial_condition:a.initial_condition===b.initial_condition?a.initial_condition:'per_case',ramp_steps:a.inlet_ramp_steps===b.inlet_ramp_steps?a.inlet_ramp_steps:null,max_batch:16,a,b};
    showReport(a,b);
    if(measure){
      showSectionProfiles(el('section-results'),[a.section_run,b.section_run],[el('label-a').textContent,el('label-b').textContent]);
    }
    if(measure && splitterReference && !files.some(input=>input.files.length) && end===splitterReference.time_s){
      report.splitter_reference=splitterReference;
      const evidence=el('splitter-reference');evidence.hidden=false;
      if(example==='pressure-splitter'){
        evidence.textContent='独立加密对照 · B 在 '+end+' s 的出口流量分别为 '+
          splitterReference.results.map(row=>1000*row.cell_size_m+' mm 网格 '+(1000*row.outlet_b_m3_s).toFixed(4)+' L/s').join('，')+'。';
      }else evidence.textContent='独立加密对照 · B 的下开口在 x = '+splitterReference.x_m+' m、t = '+end+' s 的正向占比分别为 '+
        splitterReference.results.map(row=>1000*row.cell_size_m+' mm 网格 '+(100*row.lower_forward_fraction).toFixed(2)+'%').join('，')+'。';
    }
    el('progress').textContent='完成 · A '+a.pressure_path+' / B '+b.pressure_path;
  }catch(e){el('progress').textContent=String(e?.message||e);}
  finally{inputs.forEach(x=>x.disabled=false);el('cancel').disabled=true;}
};
ready.then(()=>{el('compare').disabled=false;if(heatExample||example==='splitter'||example==='pressure-splitter')el('comparison').requestSubmit();}).catch(error=>{
  el('progress').textContent='求解器加载失败 · '+(error.message||error);
});
