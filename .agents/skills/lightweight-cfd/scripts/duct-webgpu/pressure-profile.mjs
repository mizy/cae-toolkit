// @entry Diagnostic GPU timestamps on the same compiled MAC kernels.
// Split each original compute pass only at stage boundaries, outside all timed benchmark trials.
import initMac,{Solver} from '/pkg/lightweight_cfd.js';
import {ductCase} from './case.mjs';

function category(label){
  if(label==='predict')return 'momentum';
  if(['slice_field','summarize'].includes(label))return 'outputs';
  if(['rhs','red','black','restrict_residual','infer','coarse_iterate','prolong',
      'project','check_divergence','refine_rhs'].includes(label))return 'pressure';
  throw Error('unclassified pipeline '+label);
}
export async function pressureProfile(){
  await initMac();
  const adapter=await navigator.gpu.requestAdapter();
  if(!adapter.features.has('timestamp-query'))return {available:false};
  const proto=GPUAdapter.prototype, originalRequest=proto.requestDevice;
  const cfg=ductCase();
  let solver;
  try{
    proto.requestDevice=function(desc){return originalRequest.call(this,{...desc,
      requiredFeatures:[...new Set([...(desc?.requiredFeatures??[]),'timestamp-query'])]});};
    solver=await Solver.from_case_json(JSON.stringify(cfg));
  }finally{proto.requestDevice=originalRequest;}
  const device=solver.gpu_device();
  const original=GPUCommandEncoder.prototype.beginComputePass;
  try{
    for(let k=0;k<20;k++)await solver.frames(cfg.inlet_speed_m_s,4,true,32);
    const queries=device.createQuerySet({type:'timestamp',count:1024});
    const target=device.createBuffer({size:8192,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
    const read=device.createBuffer({size:8192,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const batches=[];
    for(let r=0;r<6;r++){
      const tags=[],dispatches={};
      GPUCommandEncoder.prototype.beginComputePass=function(desc){
        const encoder=this, bindings=new Map();let pass,tag;
        return {
          setBindGroup(index,...args){bindings.set(index,args);pass?.setBindGroup(index,...args);},
          setPipeline(pipeline){
            const next=category(pipeline.label);
            if(!pass||next!==tag){
              pass?.end();const i=tags.length*2;tags.push(next);tag=next;
              if(i+1>=queries.count)throw Error('timestamp storage exhausted');
              pass=original.call(encoder,{...desc,timestampWrites:{querySet:queries,beginningOfPassWriteIndex:i,endOfPassWriteIndex:i+1}});
              for(const [idx,args] of bindings)pass.setBindGroup(idx,...args);
            }
            pass.setPipeline(pipeline);
          },
          dispatchWorkgroups(...args){dispatches[tag]=(dispatches[tag]??0)+1;pass.dispatchWorkgroups(...args);},
          end(){pass?.end();}
        };
      };
      try{await solver.frames(cfg.inlet_speed_m_s,4,true,32);}
      finally{GPUCommandEncoder.prototype.beginComputePass=original;}
      const cmd=device.createCommandEncoder(),size=tags.length*16;
      cmd.resolveQuerySet(queries,0,tags.length*2,target,0);cmd.copyBufferToBuffer(target,0,read,0,size);
      device.queue.submit([cmd.finish()]);await read.mapAsync(GPUMapMode.READ);
      const times=new BigUint64Array(read.getMappedRange()),ns={};
      for(let i=0;i<tags.length;i++)ns[tags[i]]=(ns[tags[i]]??0)+Number(times[2*i+1]-times[2*i]);
      read.unmap();batches.push({dispatches,ns});
    }
    return {available:true,startStep:640,stepsPerBatch:32,batches};
  }finally{GPUCommandEncoder.prototype.beginComputePass=original;solver.free();device.destroy();}
}
