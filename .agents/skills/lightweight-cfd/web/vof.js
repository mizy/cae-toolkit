import {loadLocalInput,saveWorkbenchConfig,saveWorkbenchRecord} from './workbench-records.js';
import {bindViewportTheme} from './workbench-tools.js?v=8';
// @entry Run accepted two-phase MAC states in the browser and display their fields.
import init,{VofTank} from './pkg-vof/lightweight_cfd_vof.js';
import {createVolumeScene} from './vendor/mz-3d-viewer/scene.js';
import {downloadFile} from './case-form.js';
import {volumeMesh} from './vof-surface.js';
import {createWaterTracers} from './vof-tracers.js';
const el=id=>document.getElementById(id);
let gasOutline,cloud,markedSpeed,scene,tank,config,customCase,activeName,field,history=[],running=false,busy=false,runId=0;
function controls(){
  for(const id of ['case','momentum-scheme','file','reset','single','save','save-field','apply-baffle','baffle-x','baffle-h'])el(id).disabled=busy||running||!tank;
  el('play').disabled=!tank||(busy&&!running);el('play').textContent=running?'暂停':'开始求解';
}
function message(text){el('status').textContent=text;}
function fail(e){running=false;message(e?.message||String(e));}
function draw(){
  if(!scene||!field)return;
  const q=el('quantity').value,layer=Number(el('layer').value);
  const visible=el('tracers').checked;
  const mesh=volumeMesh(config,field,q,layer,visible);
  scene.display(mesh);
  scene.streamlines(q==='surface'?gasOutline:null,()=>'#e1c684','gas-monitor');
  if(cloud)scene.updateParticles(cloud,(_,i)=>traceColor(cloud.speed[i]),visible && cloud.active>0);
  el('trace-scale').hidden=!visible;
  el('trace-scale').textContent='0 – '+markedSpeed.toFixed(1)+'+ m/s';
  el('scene').dataset.waterTracers=String(visible ? cloud?.active || 0 : 0);
  el('layer-row').hidden=q==='surface'||q==='contact';el('view-label').textContent=el('quantity').selectedOptions[0].text;
  const unit={pressure:' Pa',speed:' m/s',alpha:'',gas:''}[q];
  el('range').textContent=q==='contact'?'蓝色 · 接水面积 '+mesh.wetArea.toFixed(2)+' m²':q==='surface'?'':q==='gas'?'0 液体 — 1 空气':mesh.range.map(v=>Number(v.toPrecision(3))).join(' – ')+unit;
}
const palette=['#a4f0cc','#d2edab','#ffe68c','#ffc26a','#ffa14e','#ff7a3a'];
function traceColor(speed){
  return palette[Math.min(palette.length-1,Math.floor(speed/markedSpeed*palette.length))];
}
function chart(){
  const canvas=el('chart'),w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!history.length)return;
  const ctx=canvas.getContext('2d'),dpr=Math.min(2,devicePixelRatio);
  canvas.width=w*dpr;canvas.height=h*dpr;ctx.scale(dpr,dpr);
  const curve=el('curve').value;
  const sensor=Number(curve.slice(1))-1;
  const gasZone=config.entrainment && config.size_m[0]*config.size_m[2]*config.entrainment.monitor_height_m;
  const value=m=>curve==='gasVolume'?m.lower_gas_m3*1e6:curve==='void'?100*m.lower_gas_m3/gasZone:curve==='force'?m.force_x_n:curve==='p1'?m.front_pressure_pa:curve==='wheel'?m.front_wheel_water_depth_m:curve==='balance'?100*m.water_relative_error:m.heights_m[sensor];
  const title=curve==='gasVolume'?'监测区气量':curve==='void'?'监测区平均含气率':curve==='force'?(config.vehicle?'车身与车轮压力合力':'挡板压力合力'):curve==='wheel'?'前轮前方水深':curve==='p1'?'迎风面压力':curve==='balance'?'水量收支误差':'水位 '+curve;
  el('plot-title').textContent=title;el('plot-units').textContent=curve==='gasVolume'?'mL':curve==='void'?'%':curve==='force'?'N':curve==='p1'?'Pa':curve==='balance'?'%':'m';
  let low=0,high=curve==='force'||curve==='p1'?1:.000001;
  for(const m of history){low=Math.min(low,value(m));high=Math.max(high,value(m));}
  const end=history.at(-1).time_s||config.dt_s,points=history.filter((v,i)=>i%Math.max(1,Math.floor(history.length/(2*w)))===0||i===history.length-1);
  const pad=42,usable=w-pad-8,dh=h-25;
  ctx.strokeStyle='#e0e8e6';ctx.fillStyle='#597176';ctx.font='11px system-ui';
  for(let i=0;i<=2;i++){const y=6+i*dh/2;ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(w-3,y);ctx.stroke();ctx.fillText(Number((high-(high-low)*i/2).toPrecision(3)),0,y+4);}
  ctx.fillText('0 s',pad,h-1);ctx.fillText(end.toFixed(3)+' s',Math.max(pad,w-51),h-1);
  ctx.strokeStyle='#177684';ctx.lineWidth=2;ctx.beginPath();
  points.forEach((m,i)=>{const x=pad+usable*m.time_s/end,y=6+dh*(high-value(m))/(high-low);if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);});ctx.stroke();
}
function show(){
  const m=history.at(-1);
  el('time').textContent=m.time_s.toFixed(4)+' s';el('grid').textContent=config.grid.join(' × ');
  el('volume').textContent=(1000*m.water_m3).toFixed(4)+' L';
  el('balance').textContent=Number((100*m.water_relative_error).toPrecision(3))+'%';
  if(config.entrainment)el('lower-gas').textContent=(m.lower_gas_m3*1e6).toFixed(1)+' mL';
  el('div').textContent=m.max_div_dt.toExponential(2);
  el('force').textContent=(config.obstacle_m||config.vehicle)?m.force_x_n.toFixed(2)+' N':'—';
  el('impulse').textContent=(config.obstacle_m||config.vehicle)?m.pressure_impulse_ns.toFixed(3)+' N·s':'—';
  el('scene').dataset.step=String(m.step);draw();chart();
  message('已接受 '+m.step+' 步 · '+m.pressure_sweeps+' 次压力迭代');
}
async function load(name,custom,saveConfig=false){
  if(busy||running)return;
  busy=true;controls();message('正在初始化水箱');
  let replacement;
  try{
    let cfg=custom;
    if(!cfg){const r=await fetch('./samples/vof-'+name+'.json');if(!r.ok)throw Error('工况读取失败 '+r.status);cfg=await r.json();}
    replacement=await VofTank.from_json(JSON.stringify(cfg));
    const values=await replacement.volume_field(),initial=JSON.parse(replacement.metrics_json());
    cfg=JSON.parse(replacement.case_json());
    tank?.free();tank=replacement;replacement=null;config=cfg;field=values;history=[initial];
    if(saveConfig)void saveWorkbenchConfig(config).catch(error=>{el('status').title='本地工况保存失败 · '+error.message;});
    activeName=name;
    el('momentum-scheme').value=cfg.momentum_scheme;
    if(name==='custom'){customCase=cfg;if(!el('case').querySelector('[value=custom]'))el('case').add(new Option('导入的水箱','custom'));el('case').value='custom';}
    else el('case').value=name;
    const contact=el('quantity').querySelector('option[value=contact]');
    contact.hidden=contact.disabled=!cfg.vehicle;
    if(!cfg.vehicle && el('quantity').value==='contact')el('quantity').value='surface';
    el('quantity').querySelector('[value=surface]').textContent=cfg.entrainment?'气液界面':'液面';
    el('degas-note').hidden=!cfg.entrainment;
    gasOutline=null;
    if(cfg.entrainment){
      el('degas-note').textContent='以水代冷却液，观察夹带空气在静置储罐中上浮。橙色包住独立气团，蓝色界面连着顶部空气。虚线以下为气量监测区。';
      const [x,,z]=cfg.size_m,y=cfg.entrainment.monitor_height_m;
      const corners=[[0,y,0],[x,y,0],[x,y,z],[0,y,z]];
      gasOutline=[];
      for(let i=0;i<4;i++){
        const from=corners[i],to=corners[(i+1)%4];
        const at=t=>from.map((v,a)=>v+(to[a]-v)*t);
        for(let j=0;j<12;j++)gasOutline.push({pts:[at(j/12),at((j+.55)/12)],cell:0});
      }
      el('lower-gas-label').textContent='底部 '+Number((cfg.entrainment.monitor_height_m*100).toPrecision(4))+' cm 内的气量';
    }
    el('lower-gas-row').hidden=!cfg.entrainment;
    for(const id of ['force','impulse'])el(id).parentElement.hidden=!!cfg.entrainment;
    el('heading').textContent=cfg.entrainment?'冷却液储罐 · 气液分离':cfg.vehicle?'汽车涉水':'自由液面水箱';
    el('car-note').hidden=!cfg.vehicle;
    el('force-label').textContent=cfg.vehicle?'车身与车轮压力合力 · X':'挡板压力合力 · X';
    el('baffle').hidden=!cfg.obstacle_m;
    el('tracers').checked=!!cfg.vehicle;
    if(cloud)scene.updateParticles(cloud,()=>'',false);
    cloud=cfg.vehicle?createWaterTracers(cfg,values):null;
    markedSpeed=Math.max(.1,Math.sqrt(2*Math.abs(cfg.gravity_y)*(cfg.water_box_m[1][1]-cfg.water_box_m[0][1])), Math.hypot(...cfg.initial_velocity));
    if(cfg.obstacle_m){el('baffle-x').value=cfg.obstacle_m[0][0];el('baffle-h').value=Number((cfg.obstacle_m[1][1]-cfg.obstacle_m[0][1]).toPrecision(5));}
    for(const o of el('curve').options){
      if(['gasVolume','void'].includes(o.value))o.hidden=!cfg.entrainment;
      else if(cfg.entrainment)o.hidden=o.value!=='balance';
      else o.hidden=o.value==='wheel'?!cfg.vehicle:!!cfg.vehicle && (o.value==='p1' || o.value.startsWith('H'));
      o.disabled=o.hidden || (o.value==='force' && !cfg.vehicle && !cfg.obstacle_m) || (o.value==='p1' && !cfg.obstacle_m);
      if(o.value==='force')o.textContent=cfg.vehicle?'整车压力合力':'挡板力';
    }
    el('curve').value=cfg.entrainment?'gasVolume':cfg.vehicle?'wheel':cfg.obstacle_m?'force':'H4';
    el('layer').max=cfg.grid[2]-1;el('layer').value=Math.floor(cfg.grid[2]/2);show();
  }catch(e){replacement?.free();if(activeName){el('case').value=activeName;el('momentum-scheme').value=config.momentum_scheme;}fail(e);}
  finally{busy=false;controls();}
}
async function step(count){
  if(busy||!tank)return;
  busy=true;controls();
  try{
    const start=history.at(-1);
    const samples=JSON.parse(await tank.advance_json(count)), next=await tank.volume_field();
    if(cloud && el('tracers').checked)cloud.advance(field,next,samples.at(-1).time_s-start.time_s,
      Math.max(start.max_face_speed_m_s,...samples.map(m=>m.max_face_speed_m_s)));
    history.push(...samples);field=next;show();
  }catch(e){fail(e);}
  finally{busy=false;controls();}
}
async function loop(id){
  while(running && id===runId){await step(4);await new Promise(requestAnimationFrame);}
}
el('play').onclick=()=>{
  if(running){running=false;controls();void saveRun();}
  else{running=true;controls();void loop(++runId);}
};
el('single').onclick=()=>step(1);
el('reset').onclick=()=>load(activeName,config);
el('momentum-scheme').onchange=()=>load(activeName,{...config,momentum_scheme:el('momentum-scheme').value},true);
el('case').onchange=()=>load(el('case').value,el('case').value==='custom'?customCase:null);
el('curve').onchange=chart;
el('baffle-form').onsubmit=e=>{
  e.preventDefault();
  if(busy||running||!config?.obstacle_m)return;
  const next=structuredClone(config),[lo,hi]=next.obstacle_m;
  const width=hi[0]-lo[0];lo[0]=el('baffle-x').valueAsNumber;hi[0]=lo[0]+width;
  hi[1]=lo[1]+el('baffle-h').valueAsNumber;
  void load('custom',next,true);
};
el('tracers').onchange=()=>{
  if(!field)return;
  if(el('tracers').checked)cloud=createWaterTracers(config,field);
  draw();
};
el('quantity').onchange=draw;el('layer').oninput=draw;
function runJson() {
  return JSON.stringify({format:'lightweight-cfd-vof-run-v1',revision:tank.revision(),
    gpu_buffer_bytes:tank.allocated_bytes(),case:config,history});
}
el('save').onclick=()=>downloadFile('vof-tank-run.json',[runJson()]);
async function saveRun() {
  if (!window.frameElement?.hasAttribute('data-cfd-workbench-frame')) return;
  const active = tank;
  while (busy && tank === active) await new Promise(resolve=>setTimeout(resolve,10));
  if (!tank || tank !== active || running || history.length < 2) return;
  const last = history.at(-1);
  try {
    await saveWorkbenchRecord({kind:'metrics',page:'workbench-result.html',configure:'vof.html',
      title:'多相流指标 · '+last.time_s.toFixed(3)+' s',step:last.step,time:last.time_s,
      blob:new Blob([runJson()],{type:'application/json'})});
  }catch(error){el('status').title='本地存档失败 · '+error.message;}
}
el('save-field').onclick=()=>downloadFile('vof-step-'+history.at(-1).step+'.f32',[field],'application/octet-stream');
el('file').onchange=async()=>{
  try{const f=el('file').files[0];if(f)await load('custom',JSON.parse(await f.text()));}
  catch(e){fail(e);}finally{el('file').value='';}
};
new ResizeObserver(chart).observe(el('chart'));
try{
  if(!navigator.gpu)throw Error('需要支持 WebGPU 的浏览器，请通过 localhost 或 HTTPS 打开。');
  await init();scene=await createVolumeScene(el('scene'),{cameraDirection:[.33,.62,1.15]});
  if(window.frameElement?.hasAttribute('data-cfd-workbench-frame'))bindViewportTheme(scene);
  const saved=await loadLocalInput();
  const imported=saved ? await saved.blob.text() : sessionStorage.getItem('lightweight-cfd.vof-case');
  sessionStorage.removeItem('lightweight-cfd.vof-case');
  const example=new URLSearchParams(location.search).get('example');
  if(imported){const data=JSON.parse(imported);await load('custom',saved?.kind==='metrics'?data.case:data);}
  else await load(['car','degas','rest','transport'].includes(example)?example:'dam');
  if(tank && !imported && ['car','degas'].includes(example) && new URLSearchParams(location.search).get('play')==='1' && !matchMedia('(prefers-reduced-motion: reduce)').matches)el('play').click();
}catch(e){fail(e);controls();}
