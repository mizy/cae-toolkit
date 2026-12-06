import {loadPredictor} from '/mac/browser.mjs';
import {prepareFull,solveCase,solveWithFallback} from '../duct-warm/trial.mjs';
let models={};
let runtime={backend:null,moduleMs:null,ort:null};
async function loadRuntime(backend) {
  if(runtime.ort) {
    if(runtime.backend!==backend)throw Error('ORT backend cannot change after initialization');
    return runtime.ort;
  }
  if(!['wasm','webgpu'].includes(backend))throw Error('Unknown ORT backend: '+backend);
  const start=performance.now();
  const ort=await import('/ort/ort.'+backend+'.min.mjs');
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths='/ort/';
  runtime={backend,moduleMs:performance.now()-start,ort};
  return ort;
}
export async function init(names,options={}) {
  const backend=options.backend??'wasm';
  const ort=await loadRuntime(backend);
  if(backend==='webgpu') {
    if(!navigator.gpu)throw Error('WebGPU is unavailable');
    ort.env.webgpu.adapter=options.adapter??await navigator.gpu.requestAdapter({
      powerPreference:'high-performance',
    });
    if(!ort.env.webgpu.adapter)throw Error('No WebGPU adapter');
  }
  const solver=await prepareFull(),startup={};
  for(const name of names){
    const t=performance.now();
    models[name]=await loadPredictor(ort,'/models/'+name,{
      executionProviders:[backend],
      correctorBase:options.correctors?.[name],
    });
    startup[name]={ms:performance.now()-t,...models[name].manifest};
  }
  return {solver,startup,runtime:{backend,moduleMs:runtime.moduleMs}};
}
export async function run(cfg,method,reference,capture,ramp=false) {
  const options={steadyInlet:!ramp,capture};
  const result=method==='cold'?await solveCase(cfg,'cold',reference,options):
    await solveWithFallback(cfg,reference,c=>models[method].predict(c),options);
  if(result.acceptedVolume){
    result.field=new Uint8Array(result.acceptedVolume.buffer,result.acceptedVolume.byteOffset,
      result.acceptedVolume.byteLength).toBase64();
    delete result.acceptedVolume;
  }
  return result;
}

// Blind audit. The target MAC solution enters only after predictions have been made.
export async function audit(cfg,options={}) {
  const ai={};
  for(const [name,model] of Object.entries(models)){
    const {g,values}=await model.field(cfg);
    ai[name]={g,values};
  }
  const cold=await solveCase(cfg,'cold',null,{capture:true,steadyInlet:true,extendToS:30});
  if(cold.status!=='passed')throw Error('No settled cold reference for field audit');
  const result={};
  for(const [name,{g,values}] of Object.entries(ai)){
    let velocity=0,pressure=0,maxU=0;const q0=.5*cfg.density_kg_m3*cfg.inlet_speed_m_s**2;
    for(let q=0;q<g.wet.length;q++){
      const j=g.wet[q]*4;
      for(let d=0;d<3;d++){
        const err=values[4*q+d]-cold.extendedVolume[j+d]/cfg.inlet_speed_m_s;
        velocity+=err*err;maxU=Math.max(maxU,Math.abs(err));
      }
      pressure+=(values[4*q+3]*q0+cfg.outlet_pressure_pa-cold.extendedVolume[j+3])**2;
    }
    const pressureRmsPa=Math.sqrt(pressure/g.wet.length);
    result[name]={velocityRmsOverU:Math.sqrt(velocity/g.wet.length),pressureRmsPa,
      pressureRmsOverDrop:pressureRmsPa/Math.abs(cold.extended.dp),maxComponentErrorOverU:maxU,
      ...(options.parity?{values:new Uint8Array(values.buffer).toBase64()}:{})};
  }
  const warm=await solveCase(cfg,'predictor',null,{predict:c=>models.trained.predict(c),steadyInlet:true,extendToS:30});
  if(!warm.extended)throw Error('Could not extend corrected field');
  result.continuation={toSeconds:warm.extended.step*cfg.time_step_s,
    cold:{atStop:cold.result,at30s:cold.extended},trained:{atStop:warm.result,at30s:warm.extended}};
  if(options.fallback){
    const row=await solveWithFallback(cfg,null,()=>{throw Error('injected bad prediction');},{steadyInlet:true});
    if(!row.fallback||row.status!=='passed'||row.result.dp!==cold.result.dp)throw Error('Cold restart mismatch');
    result.recovery={status:row.status,reason:row.rejectedReason,rejectedMs:row.rejectedMs};
  }
  return result;
}
