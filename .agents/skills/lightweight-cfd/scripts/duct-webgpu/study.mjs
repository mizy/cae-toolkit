import initMac,{Solver,solver_revision} from '/pkg/lightweight_cfd.js';
import {ductCase,solidMask,measure,changes} from './case.mjs';
import {createLbm} from './lbm.mjs';

// Sample at the same physical cadence; consecutive changes include the entire wet velocity and pressure field.
export const policy={sampleS:.2,streak:5,minS:1.3,maxS:40,velocity:.002,pressure:.0025,drop:.0025,
  share:.001,volumeError:.005,massImbalance:.005,accuracyDrop:.05,accuracyShare:.015};

async function createMac(config) {
  const solver=await Solver.from_case_json(JSON.stringify(config)), device=solver.gpu_device();
  let sweeps=0,peakDiv=0,step=0;
  return {device,dt:config.time_step_s,detail:()=>({sweeps,peakDiv}),
    async advance(count){
      while(count>0){
        let n=Math.min(32,count), speed=config.inlet_speed_m_s;
        // Keep the 0.3 s physical ramp when changing dt; Rust ramps over the first 60 coarse steps.
        if(config.time_step_s!==.005 && step<60){
          const firstPlateau=Math.floor(.3/config.time_step_s);
          n=step<firstPlateau?Math.min(n,firstPlateau-step):1;
          const next=step+1;
          speed*=Math.min(1,next*config.time_step_s/.3)/Math.min(1,next/60);
        }
        const frames=await solver.frames(speed,4,true,n);
        const stride=frames.length/n;
        step+=n;
        for(let i=0;i<n;i++){sweeps+=frames[stride*i+5];peakDiv=Math.max(peakDiv,frames[stride*i+4]);}
        count-=n;
      }
    },
    field:()=>solver.volume_frame(),free(){solver.free();device.destroy();}};
}

export async function solve(method,options={}){
  await initMac();
  const start=performance.now();
  const target=ductCase(options.refinement??1), cfg={...target,inlet_speed_m_s:options.previousSpeed??target.inlet_speed_m_s};
  if(options.macDt){cfg.time_step_s=options.macDt;cfg.max_fractional_volume_imbalance_per_step=.0005*options.macDt;}
  const mask=solidMask(cfg), policyRef=options.reference;
  const clock=()=>performance.now(), buffers={setup:[],snapshot:[]};
  const original=GPUDevice.prototype.createBuffer;
  let phase='setup';
  GPUDevice.prototype.createBuffer=function(desc){
    const buf=original.call(this,desc);
    if(phase)buffers[phase].push({label:desc.label??'',bytes:buf.size});
    return buf;
  };
  let solver;
  try{
    const lbmDt=options.lbmDt??.00125/(options.refinement??1)**2;
    solver=method==='MAC'?await createMac(cfg):await createLbm(cfg,mask,lbmDt);
    await solver.device.queue.onSubmittedWorkDone();
    const setupMs=clock()-start;
    phase=null;
    async function settle(config,reference) {
      let prev,old,streak=0, advanceMs=0, inspectMs=0;
      const history=[],began=clock(),stepsPerSample=Math.round(policy.sampleS/solver.dt);
      for(let step=0;step<Math.round(policy.maxS/solver.dt);){
        const t=clock();
        await solver.advance(stepsPerSample);
        await solver.device.queue.onSubmittedWorkDone();
        advanceMs+=clock()-t; step+=stepsPerSample;
        const check=clock();
        phase=buffers.snapshot.length===0?'snapshot':null;
        const field=await solver.field();phase=null;
        const result=measure(config,mask,field,solver.soundSpeedSquared);
        if(!Number.isFinite(result.dp+result.share+result.maxSpeed))throw Error('nonfinite '+method+' at '+step);
        const delta=prev?changes(mask,field,prev,result,old,config.inlet_speed_m_s):null;
        const stable=delta && ['velocity','pressure','share','drop'].every(k=>delta[k]<=policy[k])
          && result.volumeError<=policy.volumeError && result.massImbalance<=policy.massImbalance;
        streak=stable?streak+1:0;
        const steady=streak>=policy.streak && step*solver.dt>=policy.minS;
        const accurate=!reference || (Math.abs(result.dp/reference.dp-1)<=policy.accuracyDrop &&
          Math.abs(result.share-reference.share)<=policy.accuracyShare);
        inspectMs+=clock()-check;
        const info={step,time:step*solver.dt,dp:result.dp,share:result.share,volumeError:result.volumeError,
          massImbalance:result.massImbalance,delta,streak,accurate};
        history.push(info);
        prev=field;old=result;
        if((steady && accurate) || step>=Math.round(policy.maxS/solver.dt)){
          const status=steady?(accurate?'passed':'accuracy_failed'):'budget_exhausted';
          return {status,step,dt:solver.dt,result,history,advanceMs,inspectMs,runMs:clock()-began,...solver.detail?.()};
        }
      }
    }
    const initial=await settle(cfg,options.previousSpeed?null:policyRef);
    let warm;
    if(options.previousSpeed){
      if(initial.status!=='passed')throw Error('prior flow did not settle');
      const t=clock();
      await solver.setInlet(target.inlet_speed_m_s,cfg.inlet_speed_m_s,options.scale);
      const seedMs=clock()-t;
      warm=await settle(target,policyRef);
      warm.seedMs=seedMs;
      warm.incrementalMs=seedMs+warm.runMs;
    }
    let extension;
    if(options.extendS){
      const n=Math.round(options.extendS/solver.dt);
      await solver.advance(n);extension=measure(target,mask,await solver.field(),solver.soundSpeedSquared);
    }
    return {method,extension,revision:method==='MAC'?solver_revision():'D3Q19-BGK-f32',setupMs,
      totalMs:setupMs+initial.runMs,buffers,...initial,warm};
  }finally{GPUDevice.prototype.createBuffer=original;solver?.free();}
}
