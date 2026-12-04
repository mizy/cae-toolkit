// Viewports sample the solver-owned GPU buffers without reading back field arrays.
export function fieldViews(device, buffer, thermalBuffer=null) {
  const format = navigator.gpu.getPreferredCanvasFormat();
  const vertexShader = `
    struct Vertex { @builtin(position) pos:vec4f, @location(0) uv:vec2f }
    @vertex fn vs(@builtin(vertex_index) i:u32)->Vertex{
      let uv=array<vec2f,3>(vec2f(0,0),vec2f(2,0),vec2f(0,2))[i];
      return Vertex(vec4f(uv*2.-1.,0,1),uv);
    }
    `;
  const shader = vertexShader+`
    @group(0) @binding(0) var<storage,read> field:array<vec4f>;
    @group(0) @binding(1) var<uniform> scale:vec4f;
    @fragment fn fs(v:Vertex)->@location(0) vec4f{
      let cell=min(vec2u(v.uv*vec2f(96,40)),vec2u(95,39));
      let f=field[cell.x+cell.y*96u];
      if(f.w>0.5){return vec4f(.08,.11,.13,1);}
      if(scale.z>0.5){
        let t=clamp((f.x-scale.w)/scale.y,-1.,1.);
        let neutral=vec3f(.88,.91,.85);
        return vec4f(mix(neutral,select(vec3f(.22,.42,.63),vec3f(.80,.38,.23),t>0.),abs(t)),1);
      }
      let t=clamp(f.y/scale.x,0.,1.)*3.;
      let colors=array<vec3f,4>(vec3f(.09,.15,.24),vec3f(.15,.47,.52),vec3f(.33,.77,.66),vec3f(1,.81,.45));
      let i=min(u32(t),2u);return vec4f(mix(colors[i],colors[i+1u],t-f32(i)),1);
     }`;
  // In the thermal view the storage buffer is a scalar temperature per cell.
  const tempShader = thermalBuffer ? vertexShader+`
    @group(0) @binding(0) var<storage,read> field:array<f32>;
    @group(0) @binding(1) var<uniform> scale:vec4f;
    @fragment fn fs(v:Vertex)->@location(0) vec4f {
      let cell=min(vec2u(v.uv*vec2f(96,40)),vec2u(95,39));
      let index=cell.x+cell.y*96u;
      if(scale.z>0.5){
        let fraction=field[3840u+index];
        if(fraction<0.){return vec4f(.08,.11,.13,1);}
        return vec4f(mix(vec3f(.23,.46,.66),vec3f(1,.82,.4),fraction),1);
      }
      let kelvin=field[index];
      let t=clamp((kelvin-scale.x)/max(0.00001,scale.y-scale.x),0.,1.)*3.;
      let colors=array<vec3f,4>(vec3f(.16,.22,.40),vec3f(.63,.29,.45),vec3f(.97,.58,.33),vec3f(.98,.92,.62));
      let i=min(u32(t),2u);return vec4f(mix(colors[i],colors[i+1u],t-f32(i)),1);
    }` : null;
  function makePipeline(code){
    const module=device.createShaderModule({code});
    return device.createRenderPipeline({layout:'auto',vertex:{module,entryPoint:'vs'},
      fragment:{module,entryPoint:'fs',targets:[{format}]},primitive:{topology:'triangle-list'}});
  }
  const flowPipeline=makePipeline(shader);
  const ids=thermalBuffer?['velocity','pressure','temperature']:['velocity','pressure'];
  const targets=ids.map(id=>{
    const thermal=id==='temperature';
    const pipeline=thermal?makePipeline(tempShader):flowPipeline;
    const canvas=document.getElementById(id);
    const context=canvas.getContext('webgpu');
    context.configure({device,format,alphaMode:'opaque'});
    const uniform=device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:{buffer:thermal?thermalBuffer:buffer}},{binding:1,resource:{buffer:uniform}}]});
    return {canvas,context,uniform,bind,pipeline,thermal};
  });
  return (vmax,pmax,referencePressure=0,temperatures=[0,1],phase=false)=>{
    const enc=device.createCommandEncoder();
    targets.forEach(({canvas,context,uniform,bind,pipeline,thermal},i)=>{
      const width=Math.max(1,Math.round(canvas.clientWidth*devicePixelRatio));
      if(canvas.width!==width){canvas.width=width;canvas.height=Math.max(1,Math.round(width*40/96));}
      device.queue.writeBuffer(uniform,0,new Float32Array(thermal?[temperatures[0],temperatures[1],phase?1:0,0]:[vmax,pmax,i,referencePressure]));
      const pass=enc.beginRenderPass({colorAttachments:[{view:context.getCurrentTexture().createView(),
        loadOp:'clear',storeOp:'store',clearValue:[0,0,0,1]}]});
      pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.draw(3);pass.end();
    });
    device.queue.submit([enc.finish()]);
  };
}

export function dragChart(samples){
  const c=document.querySelector('#history'),ctx=c.getContext('2d');
  const w=c.clientWidth,h=c.clientHeight,dpr=devicePixelRatio;
  c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);ctx.scale(dpr,dpr);
  const left=54,right=w-12,top=12,bottom=h-24;
  let low=0,high=.01;
  for(const point of samples){low=Math.min(low,point.force);high=Math.max(high,point.force);}
  const start=samples[0]?.time||0;
  const end=samples.length>1?samples.at(-1).time:start+Math.max(.0025,start);
  ctx.font='11px monospace';ctx.textBaseline='middle';
  for(let j=0;j<=3;j++){
    const y=top+(bottom-top)*j/3;
    ctx.strokeStyle='#304650';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();
    ctx.fillStyle='#b0c5c5';ctx.fillText((high-(high-low)*j/3).toFixed(3),0,y);
  }
  ctx.beginPath();samples.forEach(({time,force},i)=>{
    const x=left+(right-left)*(time-start)/Math.max(Number.EPSILON,end-start);
    const y=bottom-(bottom-top)*(force-low)/(high-low);
    if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
  });
  ctx.strokeStyle='#89e0c6';ctx.lineWidth=2;ctx.stroke();
  ctx.fillText(start.toFixed(3)+' s',left,bottom+16);
  ctx.textAlign='right';ctx.fillText(end.toFixed(3)+' s',right,bottom+16);
}
