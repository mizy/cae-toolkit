import {saveWorkbenchRecord} from './workbench-records.js';
import {FRAME_STRIDE} from './run-history.js';
import {caseById} from './cases.js';
import {applyCaseChrome,fillCaseSelector} from './case-chrome.js';
import {mountStaticCase} from './static-case.js';

// @entry Independent transient and steady runs on the selected physical lattice.
export async function mountWorkbench({readVti,summarize,reframe,selectView,scene,surfaceHash}) {
  const el=id=>document.getElementById(id);
  const embedded=Boolean(window.frameElement?.hasAttribute('data-cfd-workbench-frame'));
  const params=new URLSearchParams(location.search);
  const def=caseById(params.get('case'))??caseById(params.has('grid')?'tapered':'ahmed');
  const example=def.id;
  const wind=example==='wind-tunnel', les=example==='ahmed-les', ahmed=def.family==='ahmed';
  fillCaseSelector(el('example'),example);
  el('example').onchange=()=>{const url=new URL(location.href);url.searchParams.set('case',el('example').value);location.assign(url);};
  applyCaseChrome(def,el,selectView);
  if(def.kind==='static'){
    await mountStaticCase(def,{el,summarize,reframe,scene});
    return;
  }
  if(wind){
    if(!navigator.gpu)throw Error('数值风洞需要 WebGPU。请在支持 WebGPU 的浏览器打开。');
    el('tunnel-wall-label').hidden=false;
    const walls=el('tunnel-walls');
    const selected=params.get('walls');
    if([...walls.options].some(option=>option.value===selected))walls.value=selected;
    walls.onchange=()=>{const url=new URL(location.href);url.searchParams.set('walls',walls.value);location.assign(url);};
  }
  const fine=params.get('grid')!=='10';
  const resolution=fine?'5':'10';
  const sample=def.sample??example+(fine?'-refined':'-preview');
  const sampleUrl='./samples/'+sample;
  let history, native, liveStart;
  let rev='';
  if(!wind){
    const historyResponse=await fetch(sampleUrl+'-drag.json',{cache:'no-store'});
    if(!historyResponse.ok)throw Error('无法读取配套升阻力记录');
    history=await historyResponse.json();
    rev='?rev='+encodeURIComponent(history.solver_revision);
  }
  const pkg=wind?'pkg-tunnel':ahmed?'pkg-ahmed':fine?'pkg-refined':'pkg';
  const mod=await import('./'+pkg+'/lightweight_cfd.js'+rev);
  if(wind){
    const [response]=await Promise.all([fetch(sampleUrl+'.json',{cache:'no-store'}),mod.default()]);
    if(!response.ok)throw Error('无法读取风洞算例');
    const input=await response.json(), walls=el('tunnel-walls').value;
    input.wind_tunnel={floor:'no_slip',ceiling:walls==='closed'?'no_slip':'slip',sides:walls==='ground-only'?'slip':'no_slip'};
    liveStart=await mod.Solver.from_case_json(JSON.stringify(input));
    try{
      native=readVti(await liveStart.export_field_vti(JSON.stringify({format:'lightweight-cfd-run-v1',case:input,steps:0,changes:[],batches:[]})));
    }catch(error){liveStart.free();throw error;}
  }else{
    const [response]=await Promise.all([
      fetch(sampleUrl+(ahmed?'.vtr.gz':'.vti.gz')+rev,{cache:'no-store'}),
      mod.default({module_or_path:'./'+pkg+'/lightweight_cfd_bg.wasm'+rev})
    ]);
    if(!response.ok)throw Error('无法读取三维工况快照');
    native=readVti(await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).text());
  }
  if(native.meta.solver_revision!==mod.solver_revision())throw Error('快照与当前网格的求解器版本不一致');
  if(ahmed && (surfaceHash!=='fnv1a64-c31c93a3931ed2a2' || native.meta.run.case.source_mesh?.source_fnv1a64!==surfaceHash))
    throw Error('Ahmed 快照与标准三角面来源不一致，请重新生成快照');
  const base=native.meta.run.case, dt=base.time_step_s, span=base.cell_edges_m?.[2].at(-1)??base.cell_size_m*native.dim[2];
  if(wind){
    const sizes=base.cell_edges_m.map(a=>a.at(-1).toFixed(2)).join(' × ');
    el('case-subtitle').textContent=sizes+' m 试验段 · 固定地板 · 可配置顶壁和侧壁';
    el('validation').textContent='这个算例用于比较试验段的壁面条件，外形使用 25° Ahmed 三角面，速度和载荷由 WebGPU 从初始状态求解。';
  }else if(ahmed){
    const markers=base.immersed_wall?.markers?.length;
    el('validation').textContent=(les?'Cs = 0.12。':'')+(markers
      ?`STL 表面上的 ${markers} 个采样点用于正则化直接施力；体素掩码仍用于标记固体区域。`
      :'当前快照使用体素固体边界。')+(markers
      ?`40 m/s 基准工况，尾后 80、200、500 mm 的风洞尾流三截面轴向速度面积加权 RMS 误差分别为 ${les?'17.15、16.89、16.05':'12.56、11.90、9.12'} m/s；同配置体素边界对照为 ${les?'9.78、10.34、8.08':'10.07、9.60、7.38'} m/s。同装置阻力系数尚未验证。`
      :'速度及阻力误差待验证。');
  }
  const spectrum=el('snapshot-spectrum');
  spectrum.href='./acoustics.html?volume='+encodeURIComponent(sample)+'#loading';
  if(wind)spectrum.hidden=true;
  const statuses={running:'稳态迭代中',settled:'已满足稳态判据',failed:'求解失败',budget_exhausted:'达到步数上限，尚未收敛',cancelled:'已停止'};
  const dtLabel='时间步 '+Number((dt*1000).toPrecision(4))+' ms';
  const sessions={};
  let mode='transient';
  function makeSession(kind, fromRest = false) {
    const startingFromNative = kind === 'transient' && !fromRest;
    return {kind,step:startingFromNative?native.meta.step:0,field:startingFromNative?native:null,
      runner:null,fromRest,speed:base.inlet_speed_m_s,running:false,busy:false,history:[],windows:0,status:'running',error:null};
  }
  sessions.transient=makeSession('transient');
  sessions.steady=makeSession('steady');
  if(history){
    if(history.solver_revision!==native.meta.solver_revision || history.accepted_batches_fnv1a64!==native.meta.accepted_batches_fnv1a64 ||
        history.drag_n.length!==native.meta.step || history.lift_n?.length!==native.meta.step)throw Error('升阻力记录与场快照不匹配');
    sessions.transient.history=history.drag_n.slice(-640).map((drag,i,tail)=>{
      const step=history.drag_n.length-tail.length+i+1;
      return [step*dt,drag,history.lift_n[step-1]];
    });
  }else{
    sessions.transient.runner=liveStart;
  }
  el('resolution').value=ahmed?'graded':resolution;
  el('budget').value=ahmed||fine?8000:4000;
  el('resolution').onchange=()=>{
    const url=new URL(location.href);url.searchParams.set('grid',el('resolution').value);location.assign(url);
  };
  function summarizePacked(s,packed) {
    const n=native.mask.length;
    if(packed.length!==4*n+1)throw Error('读回的场尺寸与网格不匹配');
    const u=new Float32Array(n*3),p=new Float32Array(n);
    for(let i=0;i<n;i++){
      u[3*i]=packed[4*i];u[3*i+1]=packed[4*i+1];u[3*i+2]=packed[4*i+2];p[i]=packed[4*i+3];
    }
    const meta={...native.meta,step:s.step,time_s:s.step*dt,max_abs_fluid_divergence_s_inv:packed[4*n]};
    return summarize(meta,u,p,native.mask);
  }
  function record(s,step,drag,lift) {
    s.history.push([step*dt,drag,lift]);
    if(s.history.length>640)s.history.shift();
  }
  function chart(s) {
    const points=s.history;
    for(const [index,valueId,lineId] of [[1,'force','drag-line'],[2,'lift','lift-line']]){
      const values=points.map(p=>p[index]);
      el(valueId).textContent=values.length?values.at(-1).toPrecision(4)+' N':'—';
      const lo=Math.min(...values),hi=Math.max(...values);
      const line=el(lineId);
      const extent=values.length?lo.toPrecision(3)+' 至 '+hi.toPrecision(3)+' N':'';
      el(valueId+'-bounds').textContent=extent;
      line.setAttribute('d',points.map(([t],i)=>(i?'L':'M')+
        (600*(t-points[0][0])/(points.at(-1)[0]-points[0][0]||1)).toFixed(1)+' '+
        (hi===lo?24:45-42*(values[i]-lo)/(hi-lo)).toFixed(1)).join(' '));
    }
    el('force-range').textContent=points.length?points[0][0].toFixed(3)+' – '+points.at(-1)[0].toFixed(3)+' s':'';
  }
  function controls(s) {
    if(s!==sessions[mode])return;
    const fixed=mode==='steady',terminal=s.status!=='running',locked=fixed&&(s.runner||s.busy);
    el('inlet').value=s.speed;el('inlet').disabled=!!locked;
    el('inlet-label').textContent=s.speed.toFixed(1)+' m/s';
    el('steady-reset').hidden=!fixed||!(s.runner||s.error);
    el('steady-reset').disabled=s.busy;
    el('budget-label').hidden=!fixed;el('budget').disabled=!!locked;
    el('live').disabled=!!s.error || terminal || (s.busy&&!s.running);
    el('live').textContent=s.running?'暂停求解':s.runner?'继续求解':fixed?'开始稳态计算':s.fromRest?'重新计算':'继续非稳态计算';
    if(s.error){el('status').textContent='求解失败';el('help').textContent=s.error;return;}
    el('status').textContent=terminal?statuses[s.status]:s.running?(fixed?statuses.running:s.cursor||!s.runner?'重建快照中':'非稳态推进中'):
      s.runner?'已暂停':fixed?'稳态 · 从静止开始':'非稳态 · 原生快照';
    el('help').textContent=fixed?
      '固定入口。按全场速度、压力及工程量连续窗口判定。已检查 '+s.windows+' 窗。':
      (s.running&&(!s.runner||s.cursor)?'显示已计算的原生场，WebGPU 重建进度 '+(s.replayed??0)+' / '+native.meta.step+' 步。':'可调整下一批的入口速度。切换模式会暂停并保留当前进度。')+' '+dtLabel;
    if(fixed && s.reason)el('help').textContent+=' '+s.reason;
  }
  function present(s,first=false) {
    if(s!==sessions[mode])return;
    if(!s.field)s.field=summarizePacked(s,new Float32Array(native.mask.length*4+1));
    reframe(s.field,first,s);chart(s);controls(s);
  }
  async function initialize(s) {
    if(s.kind==='steady'){
      if(s.runner)return;
      const budget=el('budget').valueAsNumber;
      if(!Number.isInteger(budget)||budget<1||budget>1000000)throw Error('稳态步数上限应为 1 到 1000000 的整数');
      const fixed={...base,inlet_speed_m_s:s.speed};
      const policy=ahmed?{max_steps:budget,window_s:.01}:{max_steps:budget};
      s.runner=await mod.SteadyRun.from_json(JSON.stringify(fixed),JSON.stringify(policy));
    }else{
      if(!s.runner){
        s.runner=await mod.Solver.from_case_json(JSON.stringify(s.fromRest ? {...base,inlet_speed_m_s:s.speed} : base));
        if (!s.fromRest) {
          s.cursor=mod.ReplayCursor.from_json(JSON.stringify(native.meta.run));
          s.replayed=0;
        }
      }
      while(s.cursor && s.running){
        const n=s.cursor.next_count();
        if(!n){s.cursor.free();s.cursor=null;break;}
        await s.runner.frames(s.cursor.speed(),Math.floor(native.dim[2]/2),s.cursor.mode()!=='baseline',n);
        s.replayed+=n;
        if(s.replayed%64===0)controls(s);
      }
    }
  }
  async function retain(s, firstStep) {
    const accepted=s.field;
    if(!embedded || !accepted || accepted.meta.step<=firstStep) return;
    const {u,p,mask,meta}=accepted;
    const failed=Boolean(s.error || ['budget_exhausted','failed'].includes(s.status));
    const archivedMeta={...meta};
    delete archivedMeta.run; // The static field cannot replay an interactive sequence of changed controls.
    try {
      await saveWorkbenchRecord({kind:'volume-frame',page:'volume-preview.html',failed,step:meta.step,time:meta.time_s,
        title:(s.kind==='steady'?'三维稳态场':'三维非稳态场')+' · '+meta.time_s.toFixed(3)+' s',
        frameMeta:archivedMeta,blob:new Blob([u,p,mask],{type:'application/octet-stream'})});
    }catch(error){el('status').title='本地存档失败 · '+error.message;}
  }
  async function run(s) {
    if(s.busy || s.status!=='running')return;
    const firstStep=s.step;
    s.running=true;s.busy=true;controls(s);
    try{
      await initialize(s);
      while(s.running){
        if(s.kind==='steady'){
          await s.runner.advance();
          s.step=s.runner.accepted_steps();s.windows=s.runner.windows_checked();s.status=s.runner.status();
          const report=JSON.parse(s.runner.report_json()).steady;
          if(report.final_flow)record(s,s.step,report.final_flow.drag_n,report.final_flow.lift_n);
          if(s.status==='budget_exhausted'){
            const names={face_velocity:'速度',fluid_pressure:'流体压力',body_drag:'阻力',body_lift:'升力',section_pressure_drop:'截面压降',
              inlet_flow:'入口流量',outlet_flow:'出口流量'};
            const failed=report.windows.at(-1)?.checks.filter(c=>!c.passed).map(c=>names[c.quantity]||c.quantity);
            s.reason=failed?.length?'末窗仍超限的量包括'+failed.join('、')+'。':'连续通过的完整窗口数不足。';
          }
          if(report.error)s.error=report.error;
          if(s.status!=='running')s.running=false;
        }else{
          const n=8;
          const frames=await s.runner.frames(s.speed,Math.floor(native.dim[2]/2),base.pressure!=='baseline',n);
          for(let k=0;k<n;k++)record(s,++s.step,frames[FRAME_STRIDE*k]*span,frames[FRAME_STRIDE*k+7]*span);
        }
        s.field=summarizePacked(s,await s.runner.volume_frame());
        present(s);
        if(s.running)await new Promise(r=>setTimeout(r,50));
      }
    }catch(e){s.error=String(e?.message||e);}
    finally{s.running=false;s.busy=false;controls(s);void retain(s,firstStep);}
  }
  el('mode').onchange=()=>{
    sessions[mode].running=false; mode=el('mode').value;present(sessions[mode]);
  };
  el('inlet').oninput=()=>{sessions[mode].speed=el('inlet').valueAsNumber;controls(sessions[mode]);};
  el('steady-reset').onclick=()=>{
    const old=sessions.steady;
    if(mode!=='steady'||old.busy)return;
    old.runner?.free();
    sessions.steady=makeSession('steady');sessions.steady.speed=old.speed;
    present(sessions.steady);
  };
  el('live').onclick=()=>{
    const s=sessions[mode];
    if(s.running){s.running=false;controls(s);}
    else if(mode!=='steady'||el('budget').reportValidity())void run(s);
  };
  if (embedded) {
    const restart = document.createElement('button');
    restart.type='button';
    restart.textContent='从初始场重新计算';
    restart.onclick=()=>{
      const old=sessions[mode];
      if(old.busy || old.running)return;
      if(mode==='steady'){
        if(!el('budget').reportValidity())return;
        el('steady-reset').click();
        void run(sessions.steady);
      }else{
        old.cursor?.free();
        old.runner?.free();
        sessions.transient=makeSession('transient',true);
        sessions.transient.speed=old.speed;
        void run(sessions.transient);
      }
    };
    el('solve-fields').append(restart);
  }
  present(sessions.transient,true);
  // A direct solver page still runs its original demo. The workbench opens the archive first.
  if (!embedded) void run(sessions.transient);
}
