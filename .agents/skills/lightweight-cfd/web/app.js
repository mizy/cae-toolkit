import {createThermalForm} from './thermal.js';
import init,{Solver,ReplayCursor,solver_revision,stl_raster_json} from './pkg/lightweight_cfd.js';
import * as wasm from './pkg/lightweight_cfd.js';
import {fieldViews,dragChart} from './render.js';
import {defaultCase,downloadFile,isDefaultBlock,readCaseForm,showCaseForm,showInletInputs,showGeometryInputs,showDomainSize,setVoxelDraft} from './case-form.js';
import {FRAME_STRIDE,RunHistory} from './run-history.js';
import {showSectionProfiles} from './sections.js';
import {loadLocalInput,readFieldManifest,saveWorkbenchConfig,saveWorkbenchRecord} from './workbench-records.js';

const el = id => document.getElementById(id);
let solver,device,render,history,replay=null;
let replayFinished=false,stlRequest=0,layer=4;
let playing=false,busy=false,ready=false,retry=false,starting=false,exporting=false,wasmReady=false;
let scheduled=0,stepMs=0.8,activeSpeed=1;
const embedded = Boolean(window.frameElement?.hasAttribute('data-cfd-workbench-frame'));
let importedStl, archivedHistory, archivedStep, savingSnapshot=false;
let samples=[],vmax=1,pmax=1,temperatures=[0,1];
function drawFields(){
  const phase=Boolean(history.config.thermal?.melting)&&el('thermal-view').value==='fraction';
  render(vmax,pmax,history.config.outlet_pressure_pa,temperatures,phase);
  if(history.config.thermal){
    el('tmin').textContent=phase?'0 %':temperatures[0].toFixed(3);
    el('tmax').textContent=phase?'100 %':temperatures[1].toFixed(3);
  }
}

function unschedule(){cancelAnimationFrame(scheduled);scheduled=0;}
function controls(){
  const locked=starting||exporting;
  el('play').disabled=!ready||locked;
  el('single').disabled=!ready||playing||busy||locked;
  el('reset').disabled=(!ready&&!retry)||locked;
  el('span').disabled=!ready||locked||Boolean(replay)||history?.config.geometry.type==='voxel_body';
  el('layer').disabled=!ready||locked;
  el('stl-settings').disabled=!wasmReady||locked;
  el('mode').disabled=!ready||locked||Boolean(replay);
  el('speed').disabled=!ready||locked||Boolean(replay)||history?.config.inlet==='pressure';
  el('import-case').disabled=!wasmReady||locked;
  el('apply-case').disabled=!wasmReady||locked;
  el('save-case').disabled=!history||locked;
  el('save-results').disabled=!history||locked;
  el('save-field').disabled=el('measure-sections').disabled=!ready||locked;
  el('play').textContent=playing?'暂停':history?.steps?'继续求解':'开始求解';
  el('single').textContent=replay?'下一批':'单步';
  el('reset').textContent=replay?'从头重放':'重置';
}
function status(text){el('status').textContent=text;}
function runStatus(){
  if(replay)return (playing?'重放中':'重放已暂停')+' · '+history.steps+' / '+replay.plan.steps+' 步';
  if(replayFinished)return '重放完成 · '+history.steps+' 步';
  return playing?'求解中':'已暂停';
}
function clearReplay(){
  replay?.cursor.free();
  replay=null;
}
function caseError(message){
  el('case-error').hidden=!message;
  el('case-error').textContent=message;
}
function fail(error){
  ready=false;playing=false;retry=Boolean(navigator.gpu);
  unschedule();controls();status('求解停止 · '+(error?.message||error));
  void archiveField(true);
}
async function archiveField(failed = false) {
  if (!embedded || !history || savingSnapshot || exporting) return;
  const snapshotHistory = history;
  savingSnapshot = true;
  let ownsExport = false;
  try {
    while (busy && history === snapshotHistory) await new Promise(resolve=>setTimeout(resolve,10));
    if (history !== snapshotHistory || !history.steps || playing || starting ||
        (archivedHistory === history && archivedStep === history.steps)) return;
    const input = history.replayInputs();
    const time = input.steps*input.case.time_step_s;
    ownsExport = true;
    exporting=true;controls();
    const blob=new Blob([await solver.export_field_vti(JSON.stringify(input))],{type:'application/xml'});
    await saveWorkbenchRecord({kind:'field',page:'volume-preview.html',replay:true,failed,
      title:failed?'最后接受场':'运行快照 · '+time.toFixed(3)+' s',step:input.steps,time,blob});
    archivedHistory = snapshotHistory;
    archivedStep = input.steps;
  } catch (error) {
    el('archive-warning').textContent = '本地结果保存失败 · '+(error?.message ?? error);
    el('archive-warning').hidden = false;
  } finally {
    if (ownsExport) {exporting=false;controls();}
    savingSnapshot = false;
  }
}
function schedule(){
  if(playing&&!scheduled)scheduled=requestAnimationFrame(()=>{scheduled=0;if(playing)tick();});
}

async function tick(){
  if(!ready||busy||starting)return;
  busy=true;controls();
  try{
    const t0=performance.now();
    let mode=el('mode').value,speed=activeSpeed;
    let count=playing?Math.min(32,Math.max(1,Math.round(6/stepMs))):1;
    replayFinished=false;
    if(replay){
      count=replay.cursor.next_count();
      if(!count)throw new Error('运行记录提前结束');
      speed=replay.cursor.speed();mode=replay.cursor.mode();
      activeSpeed=speed;el('speed').value=speed;el('mode').value=mode;
      if(history.config.inlet!=='pressure')el('draft-speed').value=speed;
    }
    solver.use_rbf(mode==='rbf');
    const frameLayer=layer;
    const frames=await solver.frames(speed,frameLayer,mode!=='baseline',count);
    const section=solver.flow_metrics();
    const thermal=history.config.thermal?solver.thermal_metrics():[];
    const dtMs=(performance.now()-t0)/count;
    stepMs=0.7*stepMs+0.3*Math.max(0.05,dtMs);
    const start=history.steps;
    const pressurePath=solver.pressure_path(mode!=='baseline');
    await history.append(frames,speed,mode,pressurePath,section,thermal,history.config.inlet==='pressure'?solver.momentum_transport_number():null);
    el('archive-warning').hidden=!history.truncated;
    const volumeBody=history.config.geometry.type==='voxel_body';
    const forceScale=volumeBody?8*history.config.cell_size_m:1;
    for(let i=0;i<count;i++)samples.push({time:(start+i+1)*history.config.time_step_s,force:frames[i*FRAME_STRIDE]*forceScale});
    const [force,minP,maxP,maxV,div,sweeps,inlet,lift]=frames.subarray(frames.length-FRAME_STRIDE);
    const reference=history.config.outlet_pressure_pa;
    vmax=Math.max(.01,maxV);pmax=Math.max(.001,Math.abs(minP-reference),Math.abs(maxP-reference));
    if(layer!==frameLayer)solver.select_slice(layer);
    if(thermal.length){
      const pcm=Boolean(history.config.thermal.melting);
      el('melt-row').hidden=!pcm;el('latent-row').hidden=!pcm;
      if(pcm){
        el('liquid-fraction').textContent=(100*thermal[10]).toFixed(2)+'%';
        const full=history.config.geometry.type==='voxel_body';
        el('latent-rate').textContent=(thermal[11]*(full?8*history.config.cell_size_m:1)).toPrecision(4)+(full?' W':' W/m');
      }
      temperatures=thermal;

      el('tout').textContent=thermal[2].toFixed(3)+' K';
      const budgetScale=Math.max(Math.abs(thermal[3]),Math.abs(thermal[4]),Math.abs(thermal[5]),Math.abs(thermal[6]));
      el('heat-closure-note').textContent=budgetScale>0?
        '收支误差占最大功率项 '+(100*Math.abs(thermal[7])/budgetScale).toPrecision(3)+'%':'当前各功率项均为零';
      const buoyancy=history.config.thermal.buoyancy;
      if(buoyancy){
        const maximum=buoyancy.expansion_per_k*Math.max(Math.abs(thermal[0]-buoyancy.reference_temperature_k),Math.abs(thermal[1]-buoyancy.reference_temperature_k));
        el('buoyancy-range').textContent='全域温度给出的 |βΔT| 上界 '+(100*maximum).toPrecision(3)+'%；小密度变化近似要求 |βΔT| ≪ 1。';
      }
      ['heat-source','heat-cond','heat-adv','heat-storage','heat-error','heat-interface','solid-storage'].forEach((id,k)=>{
        el(id).textContent=Number((thermal[k+3]*forceScale).toPrecision(5)).toString();
      });
    }
    drawFields();
    if(samples.length>1200)samples.splice(0,samples.length-1200);
    dragChart(samples);
    el('time').textContent=(history.steps*history.config.time_step_s).toFixed(4)+' s';
    el('inlet').textContent=(history.config.inlet==='pressure'?Number(inlet.toPrecision(5)):inlet.toFixed(3))+' m/s';
    el('drag').textContent=(force*forceScale).toFixed(4)+(volumeBody?' N':' N/m');el('div').textContent=div.toFixed(4)+' s⁻¹';
    el('lift').textContent=(lift*forceScale).toFixed(4)+(volumeBody?' N':' N/m');
    el('dp').textContent=section[0].toFixed(4)+' Pa';
    const volumeFlow=volumeBody || history.config.inlet==='pressure', flowScale=volumeFlow?8*history.config.cell_size_m:1;
    el('qin').textContent=Number((section[1]*flowScale).toPrecision(5))+(volumeFlow?' m³/s':' m²/s');
    el('qout').textContent=Number((section[2]*flowScale).toPrecision(5))+(volumeFlow?' m³/s':' m²/s');
    if(history.config.inlet==='pressure')el('transport-number').textContent=solver.momentum_transport_number().toPrecision(3);
    el('pmin').textContent=(reference-pmax).toFixed(3);el('pmax').textContent=(reference+pmax).toFixed(3);el('vmax').textContent=vmax.toFixed(3);
    el('iters').textContent='第 '+history.steps+' 步 · '+(pressurePath==='quiescent-conduction'?'静止导热 · ':'')+sweeps+' 次细层松弛 · '+dtMs.toFixed(1)+' ms/步';
    if(replay&&history.steps===replay.plan.steps){
      clearReplay();playing=false;replayFinished=true;
      void archiveField();
    }
    status(runStatus());
  }catch(e){fail(e);}finally{busy=false;controls();}
  schedule();
}
function currentCase(){
  return {...(history?.config??defaultCase),inlet_speed_m_s:el('speed').valueAsNumber,pressure:el('mode').value};
}
function configureView(config,raster,rbfAllowed){
  const voxel=config.geometry.type==='voxel_body';
  const isSquare=isDefaultBlock(config.geometry,config.cell_size_m);
  const plane=config.span==='plane';
  el('mode').options[1].disabled=!rbfAllowed;
  const ports=config.inlet==='pressure';
  el('port-pressure-result').hidden=!ports;el('live-speed-label').hidden=ports;
  el('inlet-label').textContent=ports?'实算入口平均速度':'入口速度';
  if(ports){
    el('port-dp').textContent=Number((config.inlet_pressure_pa-config.outlet_pressure_pa).toPrecision(5))+' Pa';
    el('transport-number').textContent='—';
  }
  const path=solver.pressure_path(true);
  const names={'pressure-ports-coarse-inverse':'双压力端面粗层修正','pressure-invariant-channel':'压差驱动直通道','empty-channel-spectral':'空通道谱投影','volume-coarse-inverse':'三维粗层直接修正','axial-section-flux-with-pcg-fallback':'轴向通量校正，必要时用 PCG','volume-coarse-inverse-with-pcg-fallback':'三维粗层修正，必要时用 PCG','quiescent-conduction':'自动 · 静止导热','learned-square-lift':'谱投影＋学习壁面修正','rbf-square-lift':'谱投影＋学习壁面修正','learned-coarse-iterative':'学习型粗层修正','numerical-iterative':'自动 · 数值迭代','raster-green-spectral':'随形壁面谱投影（数值）'};
  el('mode').options[0].textContent=names[path]||path;
  el('raster').hidden=false;
  el('raster').textContent='已应用网格 · 固体 '+raster.solid_cells+' 格，流体 '+raster.fluid_cells+' 格'+
    (raster.area_m2>0?' · 截面积 '+Number(raster.area_m2.toPrecision(5))+' m² · 栅格面积误差 '+(100*raster.area_error_fraction).toFixed(1)+'%':'');
  if(voxel){
    el('raster').textContent+=' · 体素体积 '+Number(raster.raster_volume_m3.toPrecision(5))+' m³'+
      (Number.isFinite(raster.volume_error_fraction)?' · 体积误差 '+(100*raster.volume_error_fraction).toFixed(1)+'%':'');
  }
  el('drag-label').textContent=voxel?'总阻力':'单位展长阻力';
  el('lift-label').textContent=voxel?'总升力 (+y)':'单位展长升力 (+y)';
  el('drag-unit').textContent='压力与黏性贡献 · '+(voxel?'N':'N/m');
  el('slice-control').hidden=plane;
  setLayer(plane?4:layer);
  const inletFront=config.geometry.type==='empty' && config.thermal && config.thermal.inlet_temperature_k!==config.thermal.initial_temperature_k;
  const heatFirst=Boolean(config.thermal && (inletFront || config.thermal.melting || !ports&&config.inlet_speed_m_s===0));
  if(heatFirst)el('flow-fields').before(el('thermal-results'));
  else el('flow-fields').after(el('thermal-results'));
  if(config.thermal?.melting)el('case-title').textContent='封装材料蓄热';
  else if(inletFront)el('case-title').textContent='风道入口温度前沿';
  else if(heatFirst)el('case-title').textContent=config.thermal.buoyancy?'热浮力对流':'静止流固导热';
  else el('case-title').textContent=ports?'压差驱动风道':voxel?'三维实体绕流':config.geometry.type==='empty'?'通道流动':isSquare?'方柱绕流':'柱体绕流';
  el('case-subtitle').textContent='MAC 交错网格 · 96 × 40 · '+(plane?'展向对称单层':'展向周期 8 层');
  el('case-summary').textContent='密度 '+config.density_kg_m3+' kg/m³ · 运动黏度 '+config.kinematic_viscosity_m2_s+' m²/s · 出口 '+config.outlet_pressure_pa+' Pa'+(config.initial_flow?' · 流函数速度初场':'');
}

function setLayer(value){
  layer=value;el('layer').value=value;
  if(history)el('z-position').textContent='第 '+value+' 层 · z = '+Number(((value+.5)*history.config.cell_size_m).toPrecision(5))+' m';
}

async function start(raw, importedReplay=null, autoplay=true){
  if(starting||exporting){importedReplay?.cursor.free();return;}
  let config,raster,rbfAllowed;
  try{
    config=JSON.parse(Solver.validate_case_json(JSON.stringify(raw)));
    raster=JSON.parse(Solver.raster_info_json(JSON.stringify(config)));
    try{Solver.validate_case_json(JSON.stringify({...config,pressure:'rbf'}));rbfAllowed=true;}
    catch{rbfAllowed=false;}
  }catch(error){
    importedReplay?.cursor.free();
    caseError('工况无效 · '+(error?.message||error));
    if(history)el('span').value=history.config.span;
    else{retry=Boolean(navigator.gpu);controls();status('工况初始化失败');}
    return;
  }
  starting=true;caseError('');
  const wasPlaying=playing;
  unschedule();playing=false;controls();
  while(busy)await new Promise(resolve=>setTimeout(resolve,10));
  status('正在初始化 GPU');
  let next;
  try{
    next=await Solver.from_case_json(JSON.stringify(config));
    const nextDevice=next.gpu_device();
    const nextRender=fieldViews(nextDevice,next.slice_buffer(),config.thermal?next.thermal_slice_buffer():null);
    const old=solver,oldDevice=device,oldHistory=history;
    solver=next;device=nextDevice;render=nextRender;
    old?.free();oldDevice?.destroy();
    device.addEventListener('uncapturederror',e=>{if(device===nextDevice)fail(e.error);});
    nextDevice.lost.then(info=>{if(device===nextDevice&&info.reason!=='destroyed')fail(info.message||'GPU 设备连接中断');});
    ++stlRequest;clearReplay();replay=importedReplay;replayFinished=false;
    history=new RunHistory(config,raster,solver.divergence_tolerance_per_s(),solver_revision(),solver.device_description());samples=[];stepMs=0.8;ready=true;retry=false;
    el('div-limit').textContent='容差 '+history.tolerance.toPrecision(3)+' s⁻¹';
    el('section-results').hidden=true;el('section-results').replaceChildren();
    const fluidInitial=config.thermal?.initial_temperature_k??0;
    const solidInitial=config.thermal?.solid_initial_temperature_k??fluidInitial;
    temperatures=[Math.min(fluidInitial,solidInitial),Math.max(fluidInitial,solidInitial)];
    el('thermal-results').hidden=!config.thermal;
    el('thermal-view-control').hidden=!config.thermal?.melting;
    el('thermal-view').value='temperature';setThermalViewLabels();
    el('buoyancy-range').hidden=!config.thermal?.buoyancy;el('buoyancy-range').textContent='';
    el('heat-unit').textContent=config.geometry.type==='voxel_body'?'W':'W/m';
    activeSpeed=config.inlet_speed_m_s;showCaseForm(config);configureView(config,raster,rbfAllowed);
    el('archive-warning').hidden=true;
    const recorded=replay?.plan.solver_revision;
    el('replay-revision').hidden=!recorded||recorded===solver_revision();
    el('replay-revision').textContent=recorded?'记录使用 '+recorded+'，当前版本 '+solver_revision():'';
    el('time').textContent='0.0000 s';el('heat-closure-note').textContent='';
    for(const id of ['inlet','drag','lift','div','dp','qin','qout','pmin','pmax','vmax','tmin','tmax','tout','heat-source','heat-cond','heat-adv','heat-storage','heat-error','heat-interface','solid-storage'])el(id).textContent='—';
    el('iters').textContent='第 0 步';
    dragChart([]);
    if(replay?.plan.steps===0){
      solver.select_slice(layer);drawFields();

      clearReplay();replayFinished=true;
    }
    playing=autoplay&&!replayFinished;
    if(!playing){solver.select_slice(layer);drawFields();}
    status(!playing&&!replayFinished?'已就绪 · 等待开始求解':runStatus());
    if(oldHistory) {
      try{await oldHistory.dispose();}
      catch(err){caseError('旧工况临时记录清理失败 · '+(err?.message||err));}
    }
  }catch(error){
    if(importedReplay&&importedReplay!==replay)importedReplay.cursor.free();
    if(next&&next!==solver){next.gpu_device().destroy();next.free();}
    if(ready){
      playing=wasPlaying;status(runStatus());caseError('工况启动失败 · '+(error?.message||error));
      el('span').value=history.config.span;
    }else fail(error);
  }finally{starting=false;controls();}
  schedule();
  return next && solver===next ? config : undefined;
}

function setThermalViewLabels(){
  const phase=el('thermal-view').value==='fraction';
  el('thermal-title').textContent=phase?'材料液相分数':'流固温度';
  el('thermal-unit').textContent=phase?'%':'K';
  el('temperature').setAttribute('aria-label',phase?'XY 材料液相分数':'XY 温度云图');
  el('thermal-legend').className=phase?'melt':'temp';
}
el('thermal-view').onchange=()=>{setThermalViewLabels();if(ready)drawFields();};
el('play').onclick=()=>{
  unschedule();playing=!playing;replayFinished=false;controls();status(runStatus());schedule();
  if(!playing)void archiveField();
};
el('single').onclick=tick;
el('reset').onclick=()=>{
  if(replay){
    const cursor=ReplayCursor.from_json(JSON.stringify(replay.plan));
    start(replay.plan.case,{cursor,plan:replay.plan});
  }else if(!history){startSelectedExample(!embedded).catch(fail);}
  else start(currentCase(),null,!embedded);
};
el('span').onchange=()=>{
  const config={...currentCase(),span:el('span').value};
  if(config.span==='full'&&config.pressure==='rbf')config.pressure='learned';
  start(config,null,!embedded);
};
el('geometry').onchange=()=>{++stlRequest;showGeometryInputs();};
el('stl-settings').onclick=()=>{
  el('case-editor').open=true;el('geometry').value='voxel_body';showGeometryInputs();el('stl-units').focus();
};
el('stl-units').onchange=()=>{++stlRequest;showGeometryInputs();};
el('stl-placement').onchange=()=>{++stlRequest;};
function rasterizeStl(bytes,dx,scale,placement){
  const voxelize=placement==='center'?wasm.stl_raster_centered_json:stl_raster_json;
  const diagnostics=JSON.parse(voxelize(bytes,dx,scale));
  const {source_fnv1a64,triangle_count,bounds_m,mesh_volume_m3,cell_size_m,scale_to_m,
    translation_m,original_bounds_m,raster_fnv1a64}=diagnostics;
  return {geometry:{type:'voxel_body',solid_runs:diagnostics.solid_runs},
    source:{source_fnv1a64,triangle_count,bounds_m,mesh_volume_m3,cell_size_m,scale_to_m,
      translation_m,original_bounds_m,raster_fnv1a64},diagnostics};
}

async function startSelectedExample(autoplay = true){
  const example=new URLSearchParams(location.search).get('example');
  if(['heated-block','warm-front','phase-store','stationary','natural','pressure-splitter','laminar-gap'].includes(example)){
    const file=['stationary','natural'].includes(example)?'stationary-conjugate':example;
    const response=await fetch('./samples/'+file+'.json');
    if(!response.ok)throw new Error('示例工况载入失败 · HTTP '+response.status);
    const config=await response.json();
    if(example==='natural'){
      config.thermal.buoyancy={expansion_per_k:0.003,reference_temperature_k:300,gravity_m_s2:[0,-9.81,0]};
    }
    await start(config,null,autoplay);return;
  }
  if(example!=='tapered-block'){
    await start(defaultCase,null,autoplay);return;
  }
  const response=await fetch('./samples/tapered-block-mm.stl');
  if(!response.ok)throw new Error('STL 示例载入失败 · HTTP '+response.status);
  const bytes=new Uint8Array(await response.arrayBuffer());
  const {geometry,source}=rasterizeStl(bytes,defaultCase.cell_size_m,0.001,'original');
  await start({...defaultCase,geometry,source_mesh:source,span:'full'},null,autoplay);
}

async function readGeometryFile(file,name) {
  const token=++stlRequest;
  if(!file)return;
  const dx=el('dx').valueAsNumber, scale=Number(el('stl-units').value);
  try{
    if(!(dx>0&&scale>0))throw new Error('请选择 STL 的长度单位并设置正的网格间距。');
    const buffer=await file.arrayBuffer();
    if(token!==stlRequest)return;
    const placement=el('stl-placement').value;
    const {geometry,source,diagnostics:d}=rasterizeStl(new Uint8Array(buffer),dx,scale,placement);
    setVoxelDraft(geometry,source,name,placement);
    el('stl-info').textContent+=' · '+d.shell_count+' 个壳体 · '+d.solid_cells+' 个固体格 · 体积误差 '+(100*d.volume_error_fraction).toFixed(1)+'%';
    caseError('');
  }catch(err){if(token===stlRequest)caseError('STL 导入失败 · '+(err?.message||err));}
  finally{if(token===stlRequest)el('stl-file').value='';}
}
el('stl-file').onchange=()=>readGeometryFile(el('stl-file').files[0],el('stl-file').files[0]?.name);
el('apply-imported-stl').onclick=()=>readGeometryFile(importedStl.blob,importedStl.name);
el('layer').oninput=()=>{
  setLayer(Number(el('layer').value));
  if(ready&&!starting&&!busy){
    try{solver.select_slice(layer);drawFields();}
    catch(error){caseError('切片失败 · '+(error?.message||error));}
  }
};
el('dx').oninput=showDomainSize;
el('inlet-profile').onchange=showInletInputs;
el('speed').onchange=()=>{
  try{
    const config=JSON.parse(Solver.validate_case_json(JSON.stringify(currentCase())));
    activeSpeed=config.inlet_speed_m_s;el('draft-speed').value=activeSpeed;el('thermal-rest').checked=Boolean(config.thermal)&&activeSpeed===0;
    caseError('');
  }catch(error){el('speed').value=activeSpeed;caseError('入口速度无效 · '+(error?.message||error));}
};
el('case-form').onsubmit=async e=>{
  e.preventDefault();
  try {
    const changed=await start(readCaseForm(),null,!embedded);
    if (changed && embedded) await saveWorkbenchConfig(changed);
  } catch(err){caseError(err?.message||String(err));}
};
el('import-case').onclick=()=>el('case-file').click();
el('case-file').onchange=async()=>{
  const file=el('case-file').files[0];
  if(!file)return;
  try{
    const text=await file.text();
    if(text.trimStart().startsWith('{') && JSON.parse(text).physics==='vof'){
      sessionStorage.setItem('lightweight-cfd.vof-case',text);
      location.assign('./vof.html');
      return;
    }
    let raw;
    try{raw=JSON.parse(Solver.validate_case_json(text));}
    catch(caseFailure){
      let cursor;
      try{cursor=ReplayCursor.from_json(text);}
      catch(replayFailure){throw new Error('工况校验 · '+caseFailure+'。重放校验 · '+replayFailure);}
      const plan=JSON.parse(cursor.canonical_json());
      await start(plan.case,{cursor,plan});
      return;
    }
    await start(raw);
  }
  catch(err){caseError('导入失败 · '+(err?.message||err));}
  finally{el('case-file').value='';}
};
el('save-case').onclick=()=>downloadFile('flow-case.json',[JSON.stringify(currentCase(),null,2)]);
async function exportResult(kind){
  if(!history||starting||exporting)return;
  const resume=playing;
  unschedule();playing=false;exporting=true;controls();
  try{
    while(busy)await new Promise(resolve=>setTimeout(resolve,10));
    status(kind==='sections'?'正在测量截面流量':'正在导出计算结果');
    if(kind==='sections'){
      const measured=JSON.parse(await solver.export_flow_sections(JSON.stringify(history.replayInputs())));
      showSectionProfiles(el('section-results'),[measured],['工况快照']);
      el('section-results').scrollIntoView({block:'nearest'});
    }else if(kind==='field'){
      const vti=await solver.export_field_vti(JSON.stringify(history.replayInputs()));
      downloadFile('flow-field-step-'+history.steps+'.vti',[vti],'application/xml');
    }else{
      downloadFile('flow-run.json',await history.jsonParts());
    }
  }catch(error){caseError('导出失败 · '+(error?.message||error));}
  finally{
    exporting=false;playing=ready&&resume&&!replayFinished;controls();
    if(ready)status(runStatus());
    schedule();
  }
}
el('save-results').onclick=()=>exportResult('history');
el('save-field').onclick=()=>exportResult('field');
el('measure-sections').onclick=()=>exportResult('sections');
window.addEventListener('resize',()=>{if(ready&&!starting){drawFields();dragChart(samples);}});
try{
  createThermalForm();
  if(embedded)el('apply-case').textContent='应用工况';
  controls();
  if(!navigator.gpu)throw new Error('请通过 localhost 或 HTTPS 在支持 WebGPU 的浏览器中打开。');
  await init();wasmReady=true;controls();
  const imported = await loadLocalInput();
  if (imported?.kind === 'stl') {
    importedStl=imported;
    showCaseForm(defaultCase);el('geometry').value='voxel_body';showGeometryInputs();
    el('apply-imported-stl').hidden=false;
    el('apply-imported-stl').textContent='载入 '+imported.name;
    status('待配置 · 选择 STL 单位，然后载入几何');
    document.body.dataset.openWorkbenchTool='setup';
    document.dispatchEvent(new CustomEvent('cfd:open-tool',{detail:'setup'}));
  }else if(imported){
    let config, plan;
    if(imported.kind==='field') plan=(await readFieldManifest(imported.blob)).run;
    else if(['run','steady-run'].includes(imported.kind)) plan=JSON.parse(await imported.blob.text());
    else config=JSON.parse(await imported.blob.text());
    if(plan){
      const cursor=ReplayCursor.from_json(JSON.stringify(plan));
      const canonical=JSON.parse(cursor.canonical_json());
      await start(canonical.case,{cursor,plan:canonical},false);
    }else await start(config,null,false);
  }else await startSelectedExample(!embedded);
}catch(e){fail(e);}
