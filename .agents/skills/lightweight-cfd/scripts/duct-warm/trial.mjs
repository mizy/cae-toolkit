import initFull,{Solver as Full,solver_revision as fullRev} from '/pkg/lightweight_cfd.js';
import {geometry} from './geometry.mjs';
import {resample,imposeWalls,infer} from './seeds.mjs';
import {policy} from '../duct-webgpu/study.mjs';
import {solidMask,measure,changes} from '../duct-webgpu/case.mjs';

const now=()=>performance.now();
export async function prepareFull(){
  await initFull();
  return {policy,full:fullRev()};
}
export async function prepare(){
  const half=await import('/half/lightweight_cfd.js');
  const [full]=await Promise.all([prepareFull(),half.default()]);
  return {...full,half:half.solver_revision()};
}
async function floats(name) {
  const r=await fetch('/asset/'+name,{cache:'no-store'});
  if(!r.ok)throw Error(name+' '+r.status);
  return new Float32Array(await r.arrayBuffer());
}
async function readInputs(withModel) {
  return Promise.all([floats('y0a0.f32'),
    withModel?fetch('/asset/model.json',{cache:'no-store'}).then(r=>{
      if(!r.ok)throw Error('model '+r.status);
      return r.json();
    }):null, withModel?floats('modes.f32'):null]);
}
let residentAssets;
export async function preload(){
  const start=now();
  residentAssets=await readInputs(true);
  return now()-start;
}
function setupCase(pose,factor) {
  const config=geometry(pose,factor);
  config.time_step_s=factor===1?.2/28:.02;
  config.max_fractional_volume_imbalance_per_step=.0005*config.time_step_s;
  return config;
}
async function create(config,Class,steadyInlet=false) {
  const solver=await Class.from_case_json(JSON.stringify(config)), device=solver.gpu_device();
  const dt=config.time_step_s, layer=config.grid_cells[2]/2;
  let step=0, maxDiv=0,sweeps=0;
  await device.queue.onSubmittedWorkDone();
  return {solver,device,dt,get step(){return step;},details:()=>({maxDiv,sweeps}),
    async until(target) {
      while(step<target) {
        let count=Math.min(32,target-step), speed=config.inlet_speed_m_s;
        // Reassess the pressure iteration budget after the initial boundary impulse.
        if(steadyInlet && step<4) count=1;
        if(!steadyInlet && step<60) {
          const ramp=Math.round(.3/dt);
          count=step<ramp?Math.min(count,ramp-step):1;
          const next=step+1;
          speed*=Math.min(1,next*dt/.3)/Math.min(1,next/60);
        }
        const metrics=await solver.frames(speed,layer,true,count);
        const stride=metrics.length/count;
        for(let j=0;j<count;j++) {
          maxDiv=Math.max(maxDiv,metrics[j*stride+4]);sweeps+=metrics[j*stride+5];
        }
        step+=count;
      }
      await device.queue.onSubmittedWorkDone();
    },
    close(){solver.free();device.destroy();}};
}

async function settle(flow,cfg,mask,ref,capture=false) {
  const cadence=Math.round(policy.sampleS/flow.dt), limit=Math.round(policy.maxS/flow.dt);
  let previous,old,streak=0,advanceMs=0,checkMs=0;
  const history=[];
  while(flow.step<limit) {
    let t=now();
    await flow.until((Math.floor(flow.step/cadence)+1)*cadence);
    advanceMs+=now()-t;t=now();
    const field=await flow.solver.volume_frame(), result=measure(cfg,mask,field);
    if(!Number.isFinite(result.dp+result.share+result.volumeError))throw Error('nonfinite MAC field');
    const delta=previous?changes(mask,field,previous,result,old,cfg.inlet_speed_m_s):null;
    const converged=delta && ['velocity','pressure','share','drop'].every(k=>delta[k]<=policy[k])
      && result.volumeError<=policy.volumeError && result.massImbalance<=policy.massImbalance;
    streak=converged?streak+1:0;
    const steady=streak>=policy.streak && flow.step*flow.dt>=policy.minS;
    const accurate=!ref || (Math.abs(result.dp/ref.dp-1)<=policy.accuracyDrop &&
      Math.abs(result.share-ref.share)<=policy.accuracyShare);
    const entry={step:flow.step,dp:result.dp,share:result.share,delta,streak,accurate,
      volumeError:result.volumeError,massImbalance:result.massImbalance,maxDiv:field.at(-1)};
    history.push(entry);
    checkMs+=now()-t;
    if((steady && accurate) || flow.step>=limit)
      return {status:steady?(accurate?'passed':'accuracy_failed'):'budget_exhausted',step:flow.step,result,history,
        advanceMs,checkMs,...flow.details(),...(capture && steady && accurate ? {acceptedVolume:field} : {})};
    old=result;previous=field;
  }
}

async function coarseSeed(pose,target,steadyInlet) {
  const config=setupCase(pose,.5), mask=solidMask(config), flow=await create(config,Half,steadyInlet);
  try {
    const row=await settle(flow,config,mask,null);
    if(row.status!=='passed')throw Error('coarse solve '+row.status);
    const field=await flow.solver.accepted_faces();
    return {seed:resample(field,config,target),coarse:{step:row.step,result:row.result,...flow.details()}};
  } finally {flow.close();}
}

// @entry Wall clock starts before rasterization and ends after the final accepted readback.
// The three warm starts replace the accepted field immediately after the shared inlet ramp.
export async function trial(pose,method,reference,resident=false,steadyInlet=false) {
  const start=now(), cfg=setupCase(pose,1);
  return solveCase(cfg,method,reference,{start,pose,resident,steadyInlet});
}

// @entry The same MAC advance and acceptance loop serves a geometry-conditioned predictor or a cold solve.
export async function solveCase(cfg,method,reference,{start=now(),pose,resident=false,steadyInlet=false,
    predict,capture=false,extendToS=0}={}) {
  const mask=solidMask(cfg), flow=await create(cfg,Full,steadyInlet);
  const setupMs=now()-start;
  let assetMs=0,mapMs=0,inferMs=0,seedMs=0,coarseMs=0,coarse,preDiv;
  let applyMs=0,firstStepMs=0,seedError;
  try {
    let t=now();
    if(!steadyInlet)await flow.until(Math.round(.3/flow.dt));
    const rampMs=now()-t, afterRamp=now();
    if(method!=='cold') {
      let seed;
      if(method==='predictor') {
        t=now();seed=await predict(cfg);inferMs=now()-t;
      } else if(method==='coarse') {
        t=now();
        ({seed,coarse}=await coarseSeed(pose,cfg,steadyInlet));
        coarseMs=now()-t;
      } else {
        t=now();
        const [old,model,modes]=resident?residentAssets:await readInputs(method==='ai');
        assetMs=now()-t;t=now();
        seed=imposeWalls(resample(old,geometry([0,0]),cfg,pose),cfg,mask);
        mapMs=now()-t;
        if(method==='ai'){t=now();infer(seed,pose,model,modes);inferMs=now()-t;}
      }
      t=now();
      imposeWalls(seed,cfg,mask);
      flow.solver.seed_faces(seed);
      await flow.device.queue.onSubmittedWorkDone();
      applyMs=now()-t;
    }
    seedMs=now()-afterRamp;
    // Identical diagnostic cost for all methods. The first normal MAC step includes pressure projection.
    t=now();
    const initial=await flow.solver.volume_frame();
    preDiv=initial.at(-1);
    const before=measure(cfg,mask,initial), initialCheckMs=now()-t;
    t=now();
    try{await flow.until(flow.step+1);}catch(e){seedError=String(e);throw e;}
    firstStepMs=now()-t;
    const row=await settle(flow,cfg,mask,reference,capture);
    const totalMs=now()-start;
    let extended;
    if(row.status==='passed' && extendToS>0){
      await flow.until(Math.max(flow.step,Math.ceil(extendToS/flow.dt)));
      const frame=await flow.solver.volume_frame();
      extended=measure(cfg,mask,frame);
      extended.step=flow.step;
      if(capture)row.extendedVolume=frame;
    }
    return {...row,extended,totalMs,setupMs,rampMs,seedMs,initialCheckMs,firstStepMs,
      assetMs,mapMs,inferMs,coarseMs,coarse,applyMs,preDiv,before,seedError};
  } finally {flow.close();}
}

// A rejected candidate never becomes a label. Charge the failed attempt and full cold restart.
export async function solveWithFallback(cfg,reference,predict,options) {
  const start=now();
  let reason;
  try {
    const row=await solveCase(cfg,'predictor',reference,{...options,predict,start});
    if(row.status==='passed')return {...row,fallback:false};
    reason=row.status;
  } catch(e) {reason=String(e);}
  const rejectedMs=now()-start;
  const row=await solveCase(cfg,'cold',reference,options);
  return {...row,totalMs:now()-start,rejectedMs,fallback:true,rejectedReason:reason};
}
