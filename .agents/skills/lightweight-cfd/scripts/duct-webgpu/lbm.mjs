// @entry FP32 D3Q19 BGK, fused pull-stream/collision, shifted populations f-w.
// Walls are half-link bounce-back. Velocity and pressure ports are also half-link.
const dirs=[[0,0,0]];
for(let z=-1;z<=1;z++)for(let y=-1;y<=1;y++)for(let x=-1;x<=1;x++){
  const d=x*x+y*y+z*z;
  if(d===1||d===2)dirs.push([x,y,z]);
}
const opposite=dirs.map(v=>dirs.findIndex(other=>other.every((c,a)=>c===-v[a])));
const weight=dirs.map(v=>1/([3,18,36][v.reduce((s,c)=>s+c*c,0)]));
const sum = xs=>xs.join(' + ');
function momentum(name,axis){
  return sum(dirs.flatMap((v,q)=>v[axis]?[v[axis]>0?name+q:'(-'+name+q+')']:[]));
}
function source(config,dt){
  const [nx,ny,nz]=config.grid_cells, n=nx*ny*nz, h=config.cell_size_m;
  const omega=1/(.5+3*config.kinematic_viscosity_m2_s*dt/(h*h));
  const load=dirs.map((_,q)=>'let b'+q+'=pop['+q+'*N+i];').join('\n');
  const density=sum(dirs.map((_,q)=>'b'+q));
  const moment='vec3f('+[0,1,2].map(a=>momentum('b',a)).join(',')+')';
  // Constant-direction code keeps neighbour offsets and D3Q19 weights compile-time constants.
  const stream=dirs.map(([x,y,z],q)=>{
    const d='vec3i('+[x,y,z].join(',')+')', off=q+'u*N', rev=opposite[q]+'u*N';
    return `var g${q}:f32;
    {let s=c-${d}; let iz=(s.z+NZ)%NZ;
     let own=pop[${rev}+i];
     // All links crossing the prescribed inlet, including corner diagonals,
     // contribute to its specified normal flux.
     if(s.x<0){g${q}=own+${6*weight[q]}*rhoPort*bc.speed;}
     else if(s.y<0 || s.y>=NY){g${q}=own;}
     else if(s.x>=NX){let eu=dot(vec3f(${d}),outU);
       g${q}=-own+${2*weight[q]}*(4.5*eu*eu-1.5*dot(outU,outU));}
     else {let j=u32(s.x+NX*(s.y+NY*iz));
       g${q}=select(pop[${off}+j],own,solid[j]!=0u);}
    }`;
  }).join('\n');
  const collide=dirs.map(([x,y,z],q)=>`{let eu=dot(u,vec3f(${x}.0,${y}.0,${z}.0));
    let eq=${weight[q]}*(dr+rho*(3.*eu+4.5*eu*eu-uu));
    dest[${q}u*N+i]=g${q}+${omega}*(eq-g${q});}`).join('\n');
  return `const NX=${nx};const NY=${ny};const NZ=${nz};const N=${n}u;
    struct BC{speed:f32}
    @group(0) @binding(0) var<storage,read> pop:array<f32>;
    @group(0) @binding(1) var<storage,read_write> dest:array<f32>;
    @group(0) @binding(2) var<storage,read> solid:array<u32>;
    @group(0) @binding(3) var<uniform> bc:BC;
    @group(0) @binding(4) var<storage,read_write> outField:array<vec4f>;
    fn at(i:u32)->vec4f{${load} let dr=${density};return vec4f(${moment}/(1.+dr),dr);}
    @compute @workgroup_size(8,4,2) fn advance(@builtin(global_invocation_id) id:vec3u){
      let c=vec3i(id);let i=id.x+u32(NX)*(id.y+u32(NY)*id.z);
      if(solid[i]!=0u){return;}
      var rhoPort=1.;var outU=vec3f(0.);
      if(c.x==0){rhoPort+=at(i).w;}
      if(c.x==NX-1){outU=1.5*at(i).xyz-.5*at(i-1u).xyz;}
      ${stream}
      let dr=${sum(dirs.map((_,q)=>'g'+q))}; let rho=1.+dr;
      let u=vec3f(${[0,1,2].map(a=>momentum('g',a)).join(',')})/rho;
      let uu=1.5*dot(u,u);
      ${collide}
    }
    @compute @workgroup_size(8,4,2) fn scaleGuess(@builtin(global_invocation_id) id:vec3u){
      let i=id.x+u32(NX)*(id.y+u32(NY)*id.z);
      for(var q=0u;q<19u;q++){dest[q*N+i]=bc.speed*pop[q*N+i];}
    }
    @compute @workgroup_size(8,4,2) fn snapshot(@builtin(global_invocation_id) id:vec3u){
      let i=id.x+u32(NX)*(id.y+u32(NY)*id.z);
      outField[i]=at(i)*vec4f(${h/dt},${h/dt},${h/dt},${config.density_kg_m3*(h/dt)**2/3});
    }`;
}

export async function createLbm(config,mask,dt){
  const adapter=await navigator.gpu.requestAdapter(),device=await adapter.requestDevice(),queue=device.queue;
  device.pushErrorScope('validation');
  const [nx,ny,nz]=config.grid_cells, n=nx*ny*nz;
  const module=device.createShaderModule({label:'D3Q19 collision and streaming',code:source(config,dt)});
  const messages=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');
  if(messages.length)throw Error(messages.map(m=>m.lineNum+' '+m.message).join('\n'));
  const bindLayout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:4,buffer:{type:'read-only-storage'}},{binding:1,visibility:4,buffer:{type:'storage'}},
    {binding:2,visibility:4,buffer:{type:'read-only-storage'}},
    {binding:3,visibility:4,buffer:{type:'uniform',hasDynamicOffset:true}},
    {binding:4,visibility:4,buffer:{type:'storage'}}]});
  const layout=device.createPipelineLayout({bindGroupLayouts:[bindLayout]});
  const pipeline=async name=>device.createComputePipelineAsync({label:name,layout,compute:{module,entryPoint:name}});
  const [advance,snapshot]=await Promise.all([pipeline('advance'),pipeline('snapshot')]);
  const U=GPUBufferUsage;
  const buf=(label,size,usage)=>device.createBuffer({label,size,usage});
  const pops=[0,1].map(i=>buf('populations '+i,19*4*n,U.STORAGE));
  const solid=buf('voxel mask',4*n,U.STORAGE|U.COPY_DST);
  const out=buf('volume field',16*n,U.STORAGE|U.COPY_SRC);
  const read=buf('volume readback',out.size,U.COPY_DST|U.MAP_READ);
  const rampSteps=Math.round(.3/dt), stride=device.limits.minUniformBufferOffsetAlignment;
  const bc=buf('inlet ramp',stride*(rampSteps+1),U.UNIFORM|U.COPY_DST);
  function inletRamp(speed,from=0){
    const packed=new Float32Array(bc.size/4);
    for(let i=0;i<=rampSteps;i++)packed[i*stride/4]=(from+(speed-from)*i/rampSteps)*dt/config.cell_size_m;
    queue.writeBuffer(bc,0,packed);
  }
  inletRamp(config.inlet_speed_m_s);queue.writeBuffer(solid,0,mask);
  const groups=pops.map((p,i)=>device.createBindGroup({layout:bindLayout,entries:
    [p,pops[1-i],solid,bc,out].map((buffer,binding)=>({binding,resource:binding===3?{buffer,size:4}:{buffer}}))}));
  const error=await device.popErrorScope();if(error)throw Error(error.message);
  let active=0,step=0;
  return {device,dt, soundSpeedSquared:(config.cell_size_m/dt)**2/3,
    async setInlet(speed,from,scale){
      // Reuse of a nearby steady state; f-w and hydrodynamic pressure are first-order in speed at low Re.
      if(scale){
        const op=await pipeline('scaleGuess');
        queue.writeBuffer(bc,0,new Float32Array([speed/from]));
        const cmd=device.createCommandEncoder(),pass=cmd.beginComputePass();
        pass.setPipeline(op);pass.setBindGroup(0,groups[active],[0]);
        pass.dispatchWorkgroups(nx/8,ny/4,nz/2);pass.end();queue.submit([cmd.finish()]);
        active=1-active;
      }
      inletRamp(speed,speed);step=0;
      await queue.onSubmittedWorkDone();
    },
    async advance(count){
      const cmd=device.createCommandEncoder(),pass=cmd.beginComputePass();
      pass.setPipeline(advance);
      for(let i=0;i<count;i++){
        pass.setBindGroup(0,groups[active],[Math.min(++step,rampSteps)*stride]);
        pass.dispatchWorkgroups(nx/8,ny/4,nz/2);active=1-active;
      }
      pass.end();queue.submit([cmd.finish()]);
    },
    async field(){
      const cmd=device.createCommandEncoder(),pass=cmd.beginComputePass();
      pass.setPipeline(snapshot);pass.setBindGroup(0,groups[active],[0]);
      pass.dispatchWorkgroups(nx/8,ny/4,nz/2);pass.end();
      cmd.copyBufferToBuffer(out,0,read,0,out.size);queue.submit([cmd.finish()]);
      await read.mapAsync(GPUMapMode.READ);const values=new Float32Array(read.getMappedRange()).slice();read.unmap();
      return values;
    },free(){device.destroy();}};
}
