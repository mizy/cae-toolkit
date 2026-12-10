import {saveWorkbenchRecord} from './workbench-records.js';
import init,{SteadyRun,Solver,parse_replay_json} from './pkg/lightweight_cfd.js';
import {defaultCase,downloadJson} from './case-form.js';

const el=id=>document.getElementById(id);
const names={face_velocity:'面速度',fluid_pressure:'流体压力',thermal_state_over_cp:'热状态',body_drag:'总阻力',body_lift:'总升力 (+y)',
  section_pressure_drop:'截面压差',inlet_flow:'入口净流量',outlet_flow:'出口净流量',max_speed:'最高速度',velocity_envelope:'全场面速度',thermal_envelope:'全场热状态',
  thermal_state_max:'最高热状态',thermal_state_min:'最低热状态'};
const states={flat:'变化低于读数分辨率',nonmonotonic:'未见持续同向变化',decaying:'同向衰减',persistent_drift:'同向漂移未衰减',envelope_only:'五窗累计',envelope_decay:'五窗累计及衰减'};
const statuses={settled:'已满足稳态判据',budget_exhausted:'达到步数上限，尚未满足稳态判据',failed:'求解失败',cancelled:'已停止，保留已接受步'};
const policyInputs={window_s:'window',max_steps:'budget',consecutive_windows:'confirm',relative_change:'relative',rate_fraction:'decay',
  velocity_absolute_m_s:'uabs',pressure_absolute_pa:'pabs',thermal_state_absolute_k:'tabs',drag_absolute_n:'fabs',flow_absolute_m3_s:'qabs'};
let imported=null,importedB=null,reports=[],seeds=[],busy=false,cancelled=false,ready=false;
const loading=new Set();
const percent=k=>k==='relative_change'||k==='rate_fraction';
const fmt=v=>v==null?'—':Number(v.toPrecision(5)).toString();
function policy(){
  return Object.fromEntries(Object.entries(policyInputs).map(([k,id])=>[k,el(id).valueAsNumber/(percent(k)?100:1)]));
}
function setPolicy(settings){
  for(const [key,id] of Object.entries(policyInputs)){
    el(id).value=settings && Object.hasOwn(settings,key)?Number((settings[key]*(percent(key)?100:1)).toPrecision(9)):el(id).defaultValue;
  }
}
function lock(){
  for(const input of el('form').querySelectorAll('select,input,button'))input.disabled=busy;
  el('sample').disabled=busy||Boolean(el('file').files.length);
  el('solve').disabled=!ready||busy||loading.size>0||Boolean(el('file').files.length&&!imported)||Boolean(el('file-b').files.length&&!importedB);
  el('cancel').disabled=!busy||cancelled;
  el('save').disabled=busy||!reports[0];
  el('save').textContent=reports.length>1?'保存 A 运行记录':'保存可复算记录';
  el('save-b').hidden=!reports[1];el('save-b').disabled=busy;
  el('seed-a').hidden=busy||!seeds[0];el('seed-b').hidden=busy||!seeds[1];
}
function clear(){reports=[];seeds=[];el('inspect-label').hidden=true;el('comparison').hidden=true;el('thermal-result').hidden=true;el('output').hidden=true;el('status').textContent='';lock();}
async function sample(){
  const type=el('sample').value;
  if(type==='wake')return defaultCase;
  const file={pair:'pressure-splitter',splitter:'pressure-splitter',walls:'stationary-conjugate',slow:'pressure-splitter',heat:'stationary-conjugate',pcm:'phase-store'}[type];
  const r=await fetch('./samples/'+file+'.json');if(!r.ok)throw Error('示例工况读取失败');
  const c=await r.json();
  if(type==='slow'){c.geometry={type:'empty'};c.inlet_pressure_pa=.00216;}
  if(type==='walls')Object.assign(c.thermal,{lower_wall_temperature_k:300,upper_wall_temperature_k:300});
  if(type==='pcm')Object.assign(c.thermal.melting,{solidus_k:299,liquidus_k:299});
  return c;
}
el('form').oninput=clear;
function describe(){
  const generic='在固定边界条件下，从工况初值推进，观察场量与工程量何时同时满足停止条件。';
  const descriptions={pair:'两组均施加 0.18 Pa 压差。A 的分流体居中，B 上移 10 mm，分别求至同一稳态判据后比较交付流量。',
    pcm:'材料初温等于熔点。温度保持在熔点期间，检查潜热储存是否还在改变。',
    walls:'将 315 K 的固体置于 300 K 的流体中，上下壁保持 300 K，检查冷却至平衡的过程。'};
  el('description').textContent=el('file').files.length||el('file-b').files.length?generic:(descriptions[el('sample').value]||generic);
}
el('sample').onchange=()=>{
  describe();
  setPolicy(null);
  if(el('sample').value==='slow'){el('window').value=.25;el('budget').value=32000;}
  if(el('sample').value==='pcm'){el('window').value=.02;el('budget').value=160;}
  if(el('sample').value==='walls'){el('window').value=2;el('budget').value=100000;}
  if(el('sample').value==='heat')el('budget').value=24000;
};
for(const id of ['file','file-b']){
  el(id).onchange=async()=>{
    const file=el(id).files[0],first=id==='file';describe();
    if(first)imported=null;else importedB=null;
    loading.delete(id);
    if(!file){if(first)el('sample').onchange();lock();return;}
    loading.add(id);lock();
    try{
      const raw=JSON.parse(await file.text());
      if(el(id).files[0]!==file)return;
      let config;
      if(raw.format){
        const run=JSON.parse(parse_replay_json(JSON.stringify(raw)));
        if(run.changes.length)throw Error('稳态运行需要固定边界和压力方法，请导入一个固定工况');
        config=run.case;if(first)setPolicy(raw.steady?.policy);
      }else config=JSON.parse(Solver.validate_case_json(JSON.stringify(raw)));
      if(first)imported=config;else importedB=config;
      el('status').textContent='已载入 '+file.name+(config.wake_pulse?' · 从指定尾迹扰动开始':config.initial_flow?' · 使用已保存速度初场':' · 从静止开始');
    }catch(e){if(el(id).files[0]===file)el('status').textContent='读取失败 · '+(e.message||e);}
    finally{if(el(id).files[0]===file){loading.delete(id);lock();}}
  };
}
function row(body,values){
  const tr=body.insertRow();for(const v of values)tr.insertCell().textContent=v;
}
let graph=null;
function drawGraph(windows,dt){
  graph={windows,dt};
  const canvas=el('variation'),ctx=canvas.getContext('2d'),w=canvas.clientWidth,h=150;
  if(w<1)return;
  canvas.width=Math.round(w*devicePixelRatio);canvas.height=Math.round(h*devicePixelRatio);
  ctx.scale(canvas.width/w,canvas.height/h);
  const samples=windows.filter(row=>row.complete).map(row=>{
    const ratios=row.checks.map(c=>{
      const limit=Math.min(c.allowed,c.decay_allowed??Infinity);
      return limit>0?c.max_departure/limit:0;
    });
    return {t:row.end_step*dt,r:Math.max(...ratios)};
  });
  const l=44,r=w-14,t=12,b=h-29;
  ctx.fillStyle='#adbfbd';ctx.font='11px system-ui';
  if(!samples.length){ctx.fillText('等待完整时窗',l,b/2);return;}
  const hi=Math.max(1,Math.ceil(Math.log10(Math.max(1,...samples.map(p=>p.r)))));
  const lo=-2, start=samples[0].t, end=samples.at(-1).t;
  const y=log=>b-(log-lo)/(hi-lo)*(b-t), x=time=>l+(time-start)/(end-start||1)*(r-l);
  for(const log of [...new Set([lo,0,hi])]){
    ctx.strokeStyle=log===0?'#efbd77':'#345057';ctx.beginPath();ctx.moveTo(l,y(log));ctx.lineTo(r,y(log));ctx.stroke();
    ctx.fillStyle='#b8cbc8';ctx.fillText(log===lo?'≤0.01':log===0?'1':'10^'+log,2,y(log)+4);
  }
  ctx.strokeStyle=ctx.fillStyle='#83dfc5';ctx.lineWidth=1.7;ctx.beginPath();
  samples.forEach((p,i)=>{const yy=y(Math.log10(Math.max(.01,p.r)));if(!i)ctx.moveTo(x(p.t),yy);else ctx.lineTo(x(p.t),yy);});ctx.stroke();
  const last=samples.at(-1);ctx.beginPath();ctx.arc(x(last.t),y(Math.log10(Math.max(.01,last.r))),3,0,2*Math.PI);ctx.fill();
  ctx.fillStyle='#aac2bf';ctx.fillText(fmt(start)+' s',l,h-5);
  if(end!==start){ctx.textAlign='right';ctx.fillText(fmt(end)+' s',r,h-5);}
}
window.addEventListener('resize',()=>{if(graph && !el('output').hidden)drawGraph(graph.windows,graph.dt);});
function showWindow(w){
  el('checks').replaceChildren();el('trends').replaceChildren();
  el('interval').textContent=w?'第 '+w.start_step+'–'+w.end_step+' 步':'等待首个观察窗';
  el('trend-table').hidden=!w?.trend_ready;
  el('trend-status').textContent=w?.trend_ready?'已比较五个窗末值':'等待固定工况下的五个完整时窗';
  if(!w)return;
  for(const c of w.checks){
    row(el('checks'),[names[c.quantity]+' ('+c.unit+')',fmt(c.max_departure),fmt(c.allowed),fmt(c.decay_allowed),c.passed?'通过':'变化中']);
  }
  for(const t of w.trends){
    row(el('trends'),[names[t.quantity]+' ('+t.unit+')',states[t.state],fmt(t.five_window_bound),fmt(t.estimated_remaining),fmt(t.allowed),t.passed?'通过':'变化中']);
  }
}
function showResult(data){
  const s=data.steady;
  el('output').hidden=false;el('time').textContent=fmt(s.time_s)+' s';
  el('flow').textContent=(s.final_flow?fmt(1000*s.final_flow.outlet_flow_m3_s):'—')+' L/s';
  el('drop').textContent=fmt(s.final_flow?.section_pressure_drop_pa)+' Pa';
  el('streak').textContent=s.passing_streak+' / '+s.policy.consecutive_windows;
  const heat=el('thermal-result');heat.hidden=s.temperature_max_k==null;
  heat.textContent='最高温度 '+fmt(s.temperature_max_k)+' K'+(s.material_liquid_fraction==null?'':' · 平均材料液相分数 '+fmt(100*s.material_liquid_fraction)+'%');
  showWindow(s.windows.at(-1));drawGraph(s.windows,data.case.time_step_s);
}
el('cancel').onclick=()=>{cancelled=true;lock();el('status').textContent='正在完成当前批次';};
async function solveCase(c,settings,label){
  el('status').textContent=label+'正在初始化 GPU';
  el('thermal-result').hidden=true;el('output').hidden=true;graph=null;
  const run=await SteadyRun.from_json(JSON.stringify(c),JSON.stringify(settings));
  try{
    let lastCount=0,lastPaint=0;
    const recent=[];
    while(run.status()==='running'){
      if(cancelled){run.cancel();break;}
      try{await run.advance();}catch(e){if(run.status()!=='failed')throw e;}
      const count=run.windows_checked();
      if(count!==lastCount){
        const w=JSON.parse(run.last_window_json());lastCount=count;
        recent.push(w);if(recent.length>64)recent.shift();
        if(performance.now()-lastPaint<120)continue;
        el('output').hidden=false;el('time').textContent=fmt(w.end_step*c.time_step_s)+' s';
        el('flow').textContent=fmt(1000*w.outlet_flow_m3_s)+' L/s';el('drop').textContent=fmt(w.section_pressure_drop_pa)+' Pa';
        el('streak').textContent=w.passing_streak+' / '+settings.consecutive_windows;
        showWindow(w);drawGraph(recent,c.time_step_s);lastPaint=performance.now();
      }
      el('status').textContent=label+'计算中 · '+run.accepted_steps()+' / '+settings.max_steps+' 步';
    }
    const report=JSON.parse(run.report_json());
    if(el('capture-seed').checked && report.steady.status==='settled' && c.inlet==='pressure' && c.span==='plane'){
      try{seeds[reports.length]=JSON.parse(await run.seed_case_json());}
      catch(e){report.steady.seed_export_error=e.message||String(e);}
    }
    return report;
  }finally{run.free();}
}
function compare(){
  const [a,b]=reports.map(r=>r.steady);
  el('comparison').hidden=false;el('inspect-label').hidden=false;el('inspect-case').value='1';el('designs').replaceChildren();
  [a,b].forEach((s,i)=>row(el('designs'),[i?'B':'A',statuses[s.status],fmt(s.time_s),
    s.final_flow?fmt(1000*s.final_flow.outlet_flow_m3_s):'—',fmt(s.final_flow?.section_pressure_drop_pa)]));
  if(a.status==='settled' && b.status==='settled'){
    const qa=a.final_flow.outlet_flow_m3_s,qb=b.final_flow.outlet_flow_m3_s;
    el('decision').textContent='两组均满足同一停止条件。B − A 的出口流量差为 '+fmt(1000*(qb-qa))+' L/s'+
      (qa>0 && qb>=0?'（'+(100*(qb/qa-1)).toFixed(2)+'%）':'')+'。下表中每组取各自停止时刻。';
  }else el('decision').textContent='至少一组尚未通过稳态判据，本次仅展示各自最后接受的瞬时结果。';
}
el('inspect-case').onchange=()=>{const r=reports[Number(el('inspect-case').value)];if(r)showResult(r);};
el('form').onsubmit=async event=>{
  event.preventDefault();if(busy||loading.size)return;clear();busy=true;cancelled=false;lock();
  try{
    const a=el('file').files.length?imported:await sample();
    if(!a||el('file-b').files.length&&!importedB)throw Error('请选择有效的固定工况');
    const settings=policy();
    let b=importedB;
    if(!b && !imported && el('sample').value==='pair'){
      b=structuredClone(a);Object.assign(b.geometry,{y_min_m:.06,y_max_m:.36});
    }
    for(const [i,c] of (b?[a,b]:[a]).entries()){
      if(cancelled && i)break;
      const report=await solveCase(c,settings,b?(i?'B · ':'A · '):'');
      reports.push(report);showResult(report);
      void saveWorkbenchRecord({kind:'steady-run',page:'workbench-result.html',replay:true,
        title:(b?(i?'B · ':'A · '):'')+'稳态记录 · '+statuses[report.steady.status],step:report.steps,
        time:report.steady.time_s,failed:report.steady.status!=='settled',
        blob:new Blob([JSON.stringify(report)],{type:'application/json'})})
        .catch(error=>{el('status').title='本地存档失败 · '+error.message;});
    }
    if(reports.length===2)compare();
    el('status').textContent=reports.map((r,i)=>(b?(i?'B · ':'A · '):'')+statuses[r.steady.status]+' · '+r.steps+' 步'+
      (r.steady.error?' · '+r.steady.error:'')+(r.steady.seed_export_error?' · 样本导出失败 '+r.steady.seed_export_error:'')).join(' / ')+(cancelled && b && reports.length===1?' / B 尚未运行':'');
  }catch(e){el('status').textContent='求解停止 · '+(e.message||e);}
  finally{busy=false;lock();}
};
el('save').onclick=()=>downloadJson('steady-run.json',[JSON.stringify(reports[0])]);
el('save-b').onclick=()=>downloadJson('steady-run-b.json',[JSON.stringify(reports[1])]);
el('seed-a').onclick=()=>downloadJson('steady-seed-a.json',[JSON.stringify(seeds[0])]);
el('seed-b').onclick=()=>downloadJson('steady-seed-b.json',[JSON.stringify(seeds[1])]);
init().then(()=>{
  ready=true;lock();el('status').textContent='就绪';
  const key=new URLSearchParams(location.search).get('example');
  if(['splitter','pair','slow','heat','walls','pcm','wake'].includes(key)){
    el('sample').value=key;el('sample').onchange();el('form').requestSubmit();
  }
}).catch(e=>{el('status').textContent='初始化失败 · '+e;});
