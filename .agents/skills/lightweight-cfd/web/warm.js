import init,{SteadyRun,Solver,warm_case_json} from './pkg/lightweight_cfd.js';
import {downloadJson} from './case-form.js';
const el=id=>document.getElementById(id);
const labels={settled:'已满足',budget_exhausted:'预算耗尽',failed:'求解失败',cancelled:'已停止'};
const fmt=x=>x==null?'—':Number(x.toPrecision(5)).toString();
let ready=false,busy=false,cancel=false,reports={},preview=null,generation=0,round=0,reading=false,inputValid=true;
function controls(){
  for(const input of el('form').querySelectorAll('input,select,button'))input.disabled=busy;
  el('run').disabled=!ready||busy||reading||!inputValid;el('cancel').disabled=!busy||cancel;
  el('save-cold').disabled=!reports.cold;el('save-warm').disabled=!reports.warm;
}
function reset(){
  reports={};preview=null;el('preview').hidden=true;el('output').hidden=true;el('status').textContent='';controls();
}
async function jsonFile(file,sample){
  if(file)return JSON.parse(await file.text());
  const response=await fetch('./samples/'+sample+'.json');
  if(!response.ok)throw Error('读取 '+sample+' 失败');
  return response.json();
}
async function physicalCase(){
  const c=await jsonFile(el('case').files[0],'pressure-splitter');
  if(c.format)throw Error('目标文件需要是独立的物理工况 JSON');
  const target={...c};delete target.initial_flow;
  return JSON.parse(Solver.validate_case_json(JSON.stringify(target)));
}
function draw(c){
  if(!c)return;
  const nx=96,ny=40,h=c.cell_size_m,bytes=Uint8Array.from(atob(c.initial_flow.streamfunction_m2_s_f32le),x=>x.charCodeAt(0));
  const view=new DataView(bytes.buffer),psi=(x,y)=>view.getFloat32(4*(x+(nx+1)*y),true);
  const field=[];
  let maximum=0;
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
    const u=((psi(i,j+1)-psi(i,j))+(psi(i+1,j+1)-psi(i+1,j)))/(2*h);
    const v=((psi(i,j)-psi(i+1,j))+(psi(i,j+1)-psi(i+1,j+1)))/(2*h);
    const speed=Math.hypot(u,v);field.push(speed);maximum=Math.max(maximum,speed);
  }
  const canvas=el('field'),ctx=canvas.getContext('2d'),w=canvas.clientWidth,height=w*ny/nx;
  if(!w)return;
  canvas.width=Math.round(w*devicePixelRatio);canvas.height=Math.round(height*devicePixelRatio);
  canvas.style.height=height+'px';ctx.scale(canvas.width/nx,canvas.height/ny);
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
    const t=maximum?field[i+nx*j]/maximum:0;
    ctx.fillStyle='rgb('+Math.round(21+158*t**2)+','+Math.round(39+183*t)+','+Math.round(58+108*t)+')';
    ctx.fillRect(i,ny-j-1,1.02,1.02);
  }
  const g=c.geometry;
  const points=g.type==='block'?[[g.x_min_m,g.y_min_m],[g.x_max_m,g.y_min_m],[g.x_max_m,g.y_max_m],[g.x_min_m,g.y_max_m]]:g.type==='polygon'?g.vertices_m:[];
  if(points.length){
    ctx.beginPath();points.forEach(([x,y],i)=>{if(i)ctx.lineTo(x/h,ny-y/h);else ctx.moveTo(x/h,ny-y/h);});
    ctx.closePath();ctx.strokeStyle='#bdc5c6';ctx.lineWidth=nx/w;ctx.stroke();
  }
  el('legend').textContent='深色 0 → 浅色 '+fmt(maximum)+' m/s · 灰线为输入几何轮廓';
}
window.addEventListener('resize',()=>draw(preview));
el('case').onchange=async()=>{
  const token=++generation;reading=true;inputValid=false;controls();
  try{
    const c=await physicalCase();if(token!==generation)return;
    if(c.inlet!=='pressure'||c.span!=='plane')throw Error('目标需要采用压力端面的单层工况');
    el('head').value=Number((c.inlet_pressure_pa-c.outlet_pressure_pa).toPrecision(8));inputValid=true;
  }catch(e){if(token===generation)el('status').textContent='读取失败 · '+(e.message||e);}
  finally{if(token===generation){reading=false;controls();}}
};
el('form').oninput=reset;
el('cancel').onclick=()=>{cancel=true;controls();};
async function solve(c,label){
  const start=performance.now();
  const run=await SteadyRun.from_json(JSON.stringify(c),'{}');
  try{
    while(run.status()==='running'){
      if(cancel){run.cancel();break;}
      try{await run.advance();}catch(e){if(run.status()!=='failed')throw e;}
      el('status').textContent=label+' · '+run.accepted_steps()+' 步';
    }
    return {report:JSON.parse(run.report_json()),ms:performance.now()-start};
  }finally{run.free();}
}
el('form').onsubmit=async event=>{
  event.preventDefault();if(busy||reading||!inputValid)return;reset();busy=true;cancel=false;controls();
  const table=el('rows');table.replaceChildren();
  try{
    const c=await physicalCase(),method=el('method').value;
    if(c.inlet!=='pressure'||c.span!=='plane')throw Error('此对照需要采用压力端面的单层工况');
    c.inlet_pressure_pa=c.outlet_pressure_pa+el('head').valueAsNumber;
    let warm=null,reason='';
    const t=performance.now();
    try{
      const files=[...el('sources').files];
      const sources=files.length?(await Promise.all(files.map(file=>jsonFile(file)))).flat():await jsonFile(null,'splitter-velocity-bank');
      warm=JSON.parse(warm_case_json(JSON.stringify(c),JSON.stringify(sources),method));
    }catch(e){reason=e.message||String(e);}
    const prepare=performance.now()-t;
    if(warm){preview=warm;el('preview').hidden=false;draw(warm);}
    const times={};
    for(const kind of (round++%2&&warm?['warm','cold']:['cold',...(warm?['warm']:[])])){
      if(cancel)break;
      const label=kind==='warm'?'速度初场':'静止起步';
      let measured;
      try{measured=await solve(kind==='warm'?warm:c,label);}
      catch(e){if(kind==='cold')throw e;reason=e.message||String(e);continue;}
      const r=measured.report,s=r.steady;
      times[kind]=measured.ms+(kind==='warm'?prepare:0);reports[kind]=r;
      const row=table.insertRow();
      for(const value of [label,labels[s.status],r.steps,times[kind].toFixed(1),s.final_flow?fmt(1000*s.final_flow.outlet_flow_m3_s):'—',fmt(s.final_flow?.section_pressure_drop_pa)])row.insertCell().textContent=value;
      el('output').hidden=false;
    }
    const a=reports.cold?.steady,b=reports.warm?.steady;
    if(a?.status==='settled'&&b?.status==='settled'){
      const delta=Math.abs(b.final_flow.outlet_flow_m3_s-a.final_flow.outlet_flow_m3_s)*1000;
      const checks=[['inlet_flow_m3_s','flow_absolute_m3_s'],['outlet_flow_m3_s','flow_absolute_m3_s'],
        ['drag_n','drag_absolute_n'],['section_pressure_drop_pa','pressure_absolute_pa']];
      const agree=checks.every(([key,limit])=>{
        const x=a.final_flow[key],y=b.final_flow[key];
        return Math.abs(x-y)<=a.policy[limit]+a.policy.relative_change*Math.max(Math.abs(x),Math.abs(y));
      });
      el('result').textContent=(agree?'两次均通过停止判据，末态流量、压差和阻力通过数值对照 · 静止 / 热启动耗时比 '+
        (times.cold/times.warm).toFixed(2)+'×':'两次均停止，但末态工程量超出对照容差')+' · 出口流量差 '+fmt(delta)+' L/s';
    }else el('result').textContent=reason?'已用静止初场求解 · 速度初场未采用 · '+reason:'比较尚未齐备 · '+([a?.error,b?.error].filter(Boolean).join(' / ')||'请查看停止状态');
    const audit=b?.initial_flow_audit;
    el('audit').textContent=audit?'读取样本、推断与流场构造 '+prepare.toFixed(1)+' ms · 初场最大散度 '+fmt(audit.max_divergence_per_s)+' s⁻¹ · 容差 '+fmt(audit.tolerance_per_s)+' s⁻¹ · 输运数 '+fmt(audit.momentum_transport_number):'';
    el('status').textContent=cancel?'已停止':'完成';
  }catch(e){el('status').textContent='比较停止 · '+(e.message||e);}
  finally{busy=false;controls();}
};
el('save-cold').onclick=()=>downloadJson('cold-steady-run.json',[JSON.stringify(reports.cold)]);
el('save-warm').onclick=()=>downloadJson('warm-steady-run.json',[JSON.stringify(reports.warm)]);
init().then(()=>{ready=true;controls();el('status').textContent='就绪';}).catch(e=>{el('status').textContent='初始化失败 · '+e;});
