// Compare six initializations inside the actual browser solver. The source
// bytes are available locally; parsing, fitting, initialization and solve are timed.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';

async function trial(method,save){
  const mod=await import('/pkg/lightweight_cfd.js');await mod.default();
  const t0=performance.now(),target=JSON.stringify(globalThis.warmTarget);
  const config=method==='cold'?target:mod.warm_case_json(target,globalThis.warmSources,method);
  const prep=performance.now()-t0;
  const run=await mod.SteadyRun.from_json(config,'{}');
  try{
    while(run.status()==='running')await run.advance();
    const report=JSON.parse(run.report_json());
    return {ms:performance.now()-t0,prep,steps:report.steps,status:report.steady.status,report:save?report:undefined};
  }finally{run.free();}
}
export async function warmStudy({call,native,dir}){
  const request=JSON.parse(await readFile(process.env.CFD_WARM_REQUEST,'utf8'));
  const out=[];
  for(const item of request.items){
    const bank=await readFile(item.bank,'utf8');
    await call('Runtime.evaluate',{expression:'globalThis.warmSources='+JSON.stringify(bank)+';globalThis.warmTarget='+JSON.stringify(item.case)+';true'});
    const methods={};
    for(let round=0;round<=request.rounds;round++){
      for(let i=0;i<request.methods.length;i++){
        const m=request.methods[(round+i)%request.methods.length];
        const data=await call('Runtime.evaluate',{awaitPromise:true,returnByValue:true,
          expression:'('+trial.toString()+')('+JSON.stringify(m)+','+JSON.stringify(!round)+')'});
        assert(!data.exceptionDetails,data.exceptionDetails?.exception?.description);
        const x=data.result.value;assert.equal(x.status,'settled',item.name+' '+m);
        if(!round){
          const r=x.report,s=r.steady,run=join(dir,'warm-replay.json');
          await writeFile(run,JSON.stringify(r));
          const replay=JSON.parse(execFileSync(native,['--case',run,'--json'],{encoding:'utf8'}));
          const delta=replay.final_flow.outlet_flow_m3_s-s.final_flow.outlet_flow_m3_s;
          assert.equal(replay.solver_revision,r.solver_revision);assert(Math.abs(delta)<1e-7);
          if(m!=='cold')assert(s.initial_flow_audit.max_divergence_per_s<=s.divergence_tolerance_s_inv);
          methods[m]={first_ms:x.ms,steps:x.steps,wall_ms:[],preparation_ms:[],flow:s.final_flow,revision:r.solver_revision,
            initial_flow_audit:s.initial_flow_audit,first_window_max_velocity_change_m_s:s.windows[0].checks[0].max_departure,
            native_replay_outlet_delta_m3_s:delta};
        }else{
          assert.equal(x.steps,methods[m].steps);methods[m].wall_ms.push(x.ms);methods[m].preparation_ms.push(x.prep);
        }
      }
    }
    out.push({name:item.name,head:item.head,methods});
    await writeFile(process.env.CFD_WARM_OUTPUT,JSON.stringify(out));
  }
  return {cases:out.length,rounds:request.rounds};
}
