// Called by the dual-runtime harness. Each browser run owns its own solver/device.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';

async function measure(item,mode,plan){
  const mod=await import('/pkg/lightweight_cfd.js');await mod.default();
  const t0=performance.now();
  if(mode==='steady'){
    const run=await mod.SteadyRun.from_json(JSON.stringify(item.case),JSON.stringify(item.policy));
    try{
      while(run.status()==='running')await run.advance();
      const report=JSON.parse(run.report_json());
      return {ms:performance.now()-t0,report};
    }finally{run.free();}
  }
  const cursor=mod.ReplayCursor.from_json(JSON.stringify(plan));
  const solver=await mod.Solver.from_case_json(JSON.stringify(plan.case));const device=solver.gpu_device();
  try{
    let last,lastStride;
    for(let count=cursor.next_count();count;count=cursor.next_count()){
      solver.use_rbf(cursor.mode()==='rbf');
      last=await solver.frames(cursor.speed(),4,cursor.mode()!=='baseline',count);lastStride=last.length/count;
    }
    const flow=Array.from(solver.flow_metrics()),drag=last.at(-lastStride);
    return {ms:performance.now()-t0,flow,drag,revision:mod.solver_revision()};
  }finally{cursor.free();solver.free();device.destroy();}
}
function prefix(run){
  return {format:run.format,case:run.case,steps:run.steps,changes:run.changes,batches:structuredClone(run.batches)};
}
function extend(run,steps){
  const p=prefix(run),n=steps-p.steps;
  assert(n>=0);p.steps=steps;
  for(const [count,repeats] of [[16,Math.floor(n/16)],[n%16,1]]){
    if(!count || !repeats)continue;
    if(p.batches.at(-1)?.count===count)p.batches.at(-1).repeats+=repeats;
    else p.batches.push({count,repeats});
  }
  return p;
}

export async function steadyStudy({call,dir,native,origin}){
  const request=JSON.parse(await readFile(process.env.CFD_STEADY_REQUEST,'utf8'));
  const output={};
  for(const item of request.cases){
    async function trial(mode,plan=null){
      const data=await call('Runtime.evaluate',{awaitPromise:true,returnByValue:true,
        expression:'('+measure.toString()+')('+[item,mode,plan].map(x=>JSON.stringify(x)).join(',')+')'});
      assert(!data.exceptionDetails,data.exceptionDetails?.exception?.description);
      return data.result.value;
    }
    const first=await trial('steady');
    const run=first.report,s=run.steady;
    assert.equal(s.status,item.expected_status,item.name);
    const path=join(dir,'browser-steady.json');await writeFile(path,JSON.stringify(run));
    const replay=JSON.parse(execFileSync(native,['--case',path,'--json'],{encoding:'utf8'}));
    assert.equal(replay.steps,run.steps);assert.equal(replay.solver_revision,run.solver_revision);
    const span=8*run.case.cell_size_m;
    const diff=Math.abs(replay.final_flow.outlet_flow_m2_s*span-s.final_flow.outlet_flow_m3_s);
    assert(diff<1e-6,'outlet flow cross-runtime difference '+diff);
    assert(Math.abs(replay.final.drag_n_per_m*span-s.final_flow.drag_n)<.0001);
    assert(s.peak_divergence_s_inv<=s.divergence_tolerance_s_inv);
    if(item.name==='isothermal'||item.name==='offplane'){
      assert.equal(s.temperature_max_k,299);assert(Math.abs(s.material_liquid_fraction-.5)<1e-4);
    }
    const entry={report:run,first_ms:first.ms,native_replay_outlet_delta_m3_s:diff};
    if(item.name==='center'||item.name==='offset'){
      const modes=['steady','fixed_same_stop','fixed_4s','fixed_20s'];
      entry.timings=Object.fromEntries(modes.map(m=>[m,[]]));
      const plans={fixed_same_stop:prefix(run),fixed_4s:extend({...run,steps:0,batches:[]},800),fixed_20s:extend(run,4000)};
      for(let rnd=0;rnd<=request.rounds;rnd++){
        for(let i=0;i<modes.length;i++){
          const mode=modes[(rnd+i)%modes.length],data=await trial(mode,plans[mode]);
          if(mode==='steady')assert.equal(data.report.steps,run.steps);
          if(mode==='fixed_20s')entry.long_outlet_m3_s=data.flow[2]*span;
          if(rnd)entry.timings[mode].push(data.ms);
        }
      }
      assert(Math.abs(s.final_flow.outlet_flow_m3_s/entry.long_outlet_m3_s-1)<.005);
    }
    output[item.name]=entry;
  }
  await writeFile(process.env.CFD_STEADY_OUTPUT,JSON.stringify(output));
  await Promise.all(['Network.enable','Log.enable'].map(name=>call(name)));
  async function ui(expression){
    const result=await call('Runtime.evaluate',{expression,returnByValue:true});
    assert(!result.exceptionDetails,result.exceptionDetails?.exception?.description);
    return result.result.value;
  }
  async function waitFor(expression){
    for(let i=0;i<250;i++){
      if(await ui(expression))return;
      await new Promise(resolve=>setTimeout(resolve,50));
    }
    throw Error(await ui('document.body.innerText'));
  }
  await call('Page.navigate',{url:origin+'/steady.html?example=pair'});
  const complete="document.getElementById('comparison') && !document.getElementById('comparison').hidden && !document.getElementById('solve').disabled";
  await waitFor(complete);
  assert((await ui("document.getElementById('decision').textContent")).includes('均满足'));
  await ui("document.getElementById('inspect-case').value=0;document.getElementById('inspect-case').dispatchEvent(new Event('change'))");
  assert.equal(await ui("document.getElementById('time').textContent"),await ui("document.querySelector('#designs tr').cells[2].textContent+' s'"));
  // Equal pressure from rest is stationary. A positive pressure step in a
  // slip channel accelerates for the entire comparison with no steady flow.
  const channel={...request.cases[0].case,geometry:{type:'empty'},span:'plane',wall:'slip',inlet:'pressure',
    inlet_pressure_pa:0,outlet_pressure_pa:0,inlet_speed_m_s:0,pressure:'learned',cell_size_m:.01,time_step_s:.005,kinematic_viscosity_m2_s:.001};
  delete channel.thermal;delete channel.source_mesh;
  const doc=(await call('DOM.getDocument')).root.nodeId;
  for(const [id,dp] of [['file',0],['file-b',.00216]]){
    const file=join(dir,id+'-fixed-channel.json');await writeFile(file,JSON.stringify({...channel,inlet_pressure_pa:dp}));
    const {nodeId}=await call('DOM.querySelector',{nodeId:doc,selector:'#'+id});
    await call('DOM.setFileInputFiles',{nodeId,files:[file]});
    await waitFor("!document.getElementById('solve').disabled");
  }
  await ui("document.getElementById('window').value=.05;document.getElementById('budget').value=400;document.getElementById('solve').click()");
  await waitFor(complete);
  const status=await ui("document.getElementById('status').textContent");
  assert(status.includes('A · 已满足') && status.includes('B · 达到步数上限'),status);
  assert((await ui("document.getElementById('decision').textContent")).includes('瞬时'));
  return {cases:Object.keys(output),stage:'browser and native replay checked'};
}
