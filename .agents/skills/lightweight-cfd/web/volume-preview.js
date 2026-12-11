// @entry Inspect a full accepted 3-D CFD field, then optionally continue with the shared WebGPU solver.
import {readWorkbenchRecord} from './workbench-records.js';
import { createVolumeTracers, volumeStreamlines, physicalCoordinate } from './volume-tracers.js';
import {mountLocalSettings} from './volume-local-settings.js';

(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const canvas = el('scene');
  const useViewer = !el('embedded-snapshot') && !new URLSearchParams(location.search).has('classic');
  const query=new URLSearchParams(location.search);
  const localCheck=useViewer && query.has('local-preview');
  const savedId=query.get('result');
  const cutCheck=useViewer && (localCheck || query.has('cut-preview'));
  const surfaceCase=useViewer && !savedId && (cutCheck || ['ahmed','ahmed-les','wind-tunnel'].includes(query.get('case') || (query.has('grid')?'tapered':'ahmed')));
  let inspection;
  const ctx = useViewer ? null : canvas.getContext('2d');
  let scene;
  const clamp = (x,a,b) => Math.min(b,Math.max(a,x));
  const dot = (a,b) => a.reduce((s,x,i) => s+x*b[i],0);
  const palettes = {
    speed: [[65,76,159],[52,127,185],[54,175,199],[85,214,175],[255,202,107]],
    signed: [[70,112,226],[96,178,222],[218,229,216],[245,177,103],[231,92,76]],
    fraction: [[255,188,104],[71,169,160],[38,83,108]]
  };
  const fields = {speed:['速度','m/s'], pressure:['静压','Pa'], w:['展向速度','m/s'],curl:['展向涡量','s⁻¹'],fraction:['几何流体体积占比','%']};
  const inactiveVolumeColor = '#62717a';
  const view = {quantity:'speed', axis:0, indices:[34,20,4], yaw:-.47, elevation:.74, zoom:1};
  let field, snapshot, solver, schedule, lastSpeed, device, running=false, busy=false, timer=0;
  let cloud, cloudSession;
  let playing=!matchMedia('(prefers-reduced-motion: reduce)').matches;
  let lastPaint=0, animation=0,sweepStarted=0,sweepStart=0;
  const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)').matches;
  el('sweep').checked=!useViewer;
  if(useViewer)for(const name of ['lines','particles','cell-edges','wall-points'])el(name).checked=false;
  function restartSweep(){sweepStarted=0;sweepStart=0;}
  let geometry=[], cut=[], colors=[], range=[0,1], queued=false;
  let registeredSurface, stlSliceEdges, stlSliceMask, stlSlices, cutPlan, localContour, hasReconstructedSlice, hasInactiveSlice;
  let sliceStencils = new WeakMap();
  const decode = text => Uint8Array.from(atob(text.trim()), c=>c.charCodeAt(0));
  function readVti(text) {
    const xml = new DOMParser().parseFromString(text,'application/xml');
    function array(name,Type) {
      const node=xml.querySelector('DataArray[Name="'+name+'"]');
      if(!node) throw Error('全场数据缺少 '+name);
      const bytes=decode(node.textContent);
      if(new DataView(bytes.buffer).getUint32(0,true)!==bytes.length-4) throw Error('全场数据长度异常');
      return new Type(bytes.buffer,4);
    }
    const meta=JSON.parse(new TextDecoder().decode(array('manifest_utf8',Uint8Array)));
    if(meta.format!=='lightweight-cfd-field-v1' || (!savedId && meta.active_depth<2)) throw Error('不支持的全场数据格式');
    const dim=meta.grid_cells, cells=dim.reduce((a,b)=>a*b,1);
    const u=array('velocity_m_s',Float32Array), p=array('pressure_pa',Float32Array), mask=array('solid_mask',Uint8Array);
    if(u.length!==3*cells || p.length!==cells || mask.length!==cells) throw Error('体网格尺寸不匹配');
    if (savedId && (!Number.isFinite(meta.step) || !Number.isFinite(meta.time_s) ||
        !Number.isFinite(meta.max_abs_fluid_divergence_s_inv))) throw Error('存档缺少网格步数、时间或验收数据');
    const result=summarize(meta,u,p,mask);
    if(meta.body_wall_method==='cut_cells'){
      result.fraction=array('fluid_volume_fraction',Float32Array);
      if(result.fraction.length!==cells)throw Error('流体体积分数尺寸不匹配');
    }
    return result;
  }
  function summarize(meta,u,p,mask) {
    const dim=meta.grid_cells,cells=mask.length;
    const speed=new Float32Array(cells);
    let max=0, w=0, pMin=Infinity, pMax=-Infinity, inlet=0, outlet=0, nIn=0, nOut=0;
    for(let i=0;i<cells;i++){
      if(mask[i]) continue;
      speed[i]=Math.hypot(u[i*3],u[i*3+1],u[i*3+2]);max=Math.max(max,speed[i]);
      w=Math.max(w,Math.abs(u[i*3+2]));pMin=Math.min(pMin,p[i]);pMax=Math.max(pMax,p[i]);
      if(i%dim[0]===0 || i%dim[0]===dim[0]-1){
        const e=meta.cell_edges_m,j=Math.floor(i/dim[0])%dim[1],k=Math.floor(i/(dim[0]*dim[1]));
        const area=e?(e[1][j+1]-e[1][j])*(e[2][k+1]-e[2][k]):1;
        if(i%dim[0]===0){inlet+=p[i]*area;nIn+=area;}else{outlet+=p[i]*area;nOut+=area;}
      }
    }
    return {meta,dim,u,p,mask,speed,max,w,pMin,pMax,drop:inlet/nIn-outlet/nOut};
  }
  function id(x,y,z){return x+field.dim[0]*(y+field.dim[1]*z);}
  function inside(p){return p.every((v,i)=>v>=0 && v<field.dim[i]);}
  function solid(p){return field.mask[id(...p.map(Math.floor))]!==0;}
  let curl=null,curlScale=0,lines=null;
  function computeCurl(){
    const [nx,ny]=field.dim;
    curl=new Float32Array(field.mask.length);
    for(let i=0;i<curl.length;i++){
      if(field.mask[i])continue;
      const x=i%nx,y=Math.floor(i/nx)%ny;
      const l=x>0&&!field.mask[i-1]?i-1:i, r=x+1<nx&&!field.mask[i+1]?i+1:i;
      const b=y>0&&!field.mask[i-nx]?i-nx:i,t=y+1<ny&&!field.mask[i+nx]?i+nx:i;
      const dvdx=r===l?0:(field.u[3*r+1]-field.u[3*l+1])/(physicalCoordinate(field,0,x+r-i+.5)-physicalCoordinate(field,0,x+l-i+.5));
      const dudy=t===b?0:(field.u[3*t]-field.u[3*b])/(physicalCoordinate(field,1,y+(t-i)/nx+.5)-physicalCoordinate(field,1,y+(b-i)/nx+.5));
      curl[i]=dvdx-dudy;
    }
    // A symmetric scale exposes the wake despite large wall gradients.
    const magnitudes=Float32Array.from(curl,Math.abs).sort();
    curlScale=magnitudes[Math.floor(.985*(magnitudes.length-1))]||magnitudes.at(-1)||0;
  }
  function scalar(i){
    if(view.quantity==='fraction')return field.geometryFraction[i]*100;
    if(view.quantity==='curl')return curl[i];
    return view.quantity==='speed'?field.speed[i]:view.quantity==='pressure'?field.p[i]:field.u[i*3+2];
  }
  function color(v){return colors[clamp(Math.round(255*(v-range[0])/(range[1]-range[0]||1)),0,255)];}
  const particleColor = i=>color(scalar(i));
  function updateScale(){
    syncQuantityPicker();
    if(view.quantity==='curl'&&!curl)computeCurl();
    const palette=palettes[view.quantity]??palettes.signed;
    range=view.quantity==='fraction'?[0,100]:view.quantity==='curl'?[-curlScale,curlScale]:
      view.quantity==='speed'?[0,field.max]:view.quantity==='w'?[-field.w,field.w]:[field.pMin,field.pMax];
    colors=Array.from({length:256},(_,i)=>{
      const n=i/255*(palette.length-1), k=Math.min(palette.length-2,Math.floor(n));
      return 'rgb('+palette[k].map((v,c)=>Math.round(v+(palette[k+1][c]-v)*(n-k))).join(',')+')';
    });
    const [label,unit]=fields[view.quantity];
    el('field-title').textContent=view.quantity==='fraction'?'切割格 · '+label:'三维'+label+'场';
    el('legend-title').textContent=label+' · '+unit+(view.quantity==='curl'?'（色限 P98.5）':'');
    el('gradient').style.background='linear-gradient(90deg,'+palette.map(c=>'rgb('+c.join(',')+')').join(',')+')';
    ['low','mid','high'].forEach((key,i)=>el(key).textContent=(range[0]+(range[1]-range[0])*i/2).toFixed(2));
  }
  function quadAt(axis,plane,a,b){
    const j=(axis+1)%3,k=(axis+2)%3;
    return [[0,0],[1,0],[1,1],[0,1]].map(([v,w])=>{
      const p=[0,0,0];p[axis]=plane;p[j]=a+v;p[k]=b+w;return p;
    });
  }
  function buildGeometry(){
    const out=[],d=field.dim;
    const shades=[['#a07856','#f4c18c'],['#a47a5b','#d8a474'],['#94745a','#ffe3b9']];
    for(let z=0;z<d[2];z++)for(let y=0;y<d[1];y++)for(let x=0;x<d[0];x++){
      if(!field.mask[id(x,y,z)])continue;
      const p=[x,y,z];
      for(let axis=0;axis<3;axis++)for(let s=0;s<2;s++){
        const q=p.slice();q[axis]+=s?1:-1;
        if(inside(q)&&solid(q))continue;
        out.push({pts:quadAt(axis,p[axis]+s,p[(axis+1)%3],p[(axis+2)%3]),fill:shades[axis][s],kind:'body',axis,normal:s?1:-1});
      }
    }
    return out;
  }
  function buildCut(){
    const t=view.axis, index=view.indices[t], j=(t+1)%3,k=(t+2)%3, out=[];
    const c=field.meta.run?.case, edges=field.meta.cell_edges_m;
    const matches=inspection || (c?.immersed_wall && c.source_mesh?.source_fnv1a64===registeredSurface?.hash);
    const clipToStl=registeredSurface && edges && matches && el('body-representation').value==='surface';
    if(clipToStl && (stlSliceEdges!==edges || stlSliceMask!==field.mask)){
      stlSliceEdges=edges;
      stlSliceMask=field.mask;
      stlSlices=registeredSurface.createStlSlices(registeredSurface.positions,edges,c?.immersed_wall?.markers);
      sliceStencils=new WeakMap();
    }
    cutPlan=clipToStl?stlSlices(t,index):null;
    el('position').max=field.dim[t]-1;el('position').value=index;
    el('plane-position').textContent='XYZ'[t]+' '+physicalCoordinate(field,t,index+.5).toFixed(field.meta.spacing_m[t]<.009?4:3)+' m';
    hasReconstructedSlice=hasInactiveSlice=false;
    localContour=undefined;
    if(field.localMesh){
      const section=inspection.section(field,cutPlan,t,index,view.quantity,color,inactiveVolumeColor);
      localContour=section.contour;
      hasInactiveSlice=section.inactive;
      return section.items;
    }
    let stencils;
    if(cutPlan){
      stencils=sliceStencils.get(cutPlan);
      if(!stencils){stencils=new Map();sliceStencils.set(cutPlan,stencils);}
    }
    for(let b=0;b<field.dim[k];b++)for(let a=0;a<field.dim[j];a++){
      const p=[0,0,0];p[t]=index;p[j]=a;p[k]=b;const i=id(...p);
      const parts=cutPlan?.cells.get(b*field.dim[j]+a), unsampled=!!field.mask[i];
      if(parts===null || parts?.length===0)continue;
      const fraction=inspection ? field.geometryFraction[i] : 0;
      const inactiveCut=unsampled && cutPlan && fraction>0 && fraction<1;
      if(unsampled && !inactiveCut && (!cutPlan || inspection))continue;
      const rectangle=parts?null:quadAt(t,index+.5,a,b);
      let fill;
      if(inactiveCut && view.quantity!=='fraction'){
        fill=inactiveVolumeColor;
        hasInactiveSlice=true;
      }else if(unsampled && !inactiveCut){
        let stencil=stencils.get(i);
        if(!stencil){
          stencil=registeredSurface.exteriorSamplingWeights(parts??[{pts:rectangle}],p,t,edges,field.mask);
          stencils.set(i,stencil);
        }
        if(!stencil.length)continue;
        fill=color(stencil.reduce((sum,[cell,weight])=>sum+weight*scalar(cell),0));
        hasReconstructedSlice=true;
      }else fill=color(scalar(i));
      if(parts)for(const part of parts)out.push({...part,fill,kind:'cut'});
      else out.push({pts:rectangle,fill,kind:'cut'});
    }
    return out;
  }
  function reframe(next,first,session=null){
    if(field!==next){lines=null;curl=null;}
    field=next;
    if(!field.geometryOnly && !field.localMesh && (!cloud || session!==cloudSession || first)){
      cloud=createVolumeTracers(field,canvas.clientWidth<600?480:960);
      cloudSession=session;lastPaint=0;
    }
    if(first){
      if(useViewer)view.indices=[.35,.5,.5].map((p,i)=>Math.floor(field.dim[i]*p));
      if(inspection){
        const [lower,upper]=inspection.diagnostics.bounds_m;
        view.indices=field.meta.cell_edges_m.map((edges,axis)=>{
          const midpoint=(lower[axis]+upper[axis])/2;
          return clamp(edges.findIndex(edge=>edge>midpoint)-1,0,field.dim[axis]-1);
        });
        view.indices[inspection.plane.axis]=inspection.plane.index;
      }
      geometry=field.localMesh?[]:buildGeometry();
    }
    updateScale();cut=buildCut();
    const m=field.meta;
    if(!field.geometryOnly){
      el('time').textContent=m.time_s.toFixed(3);
      el('max-speed').textContent=field.max.toFixed(3);
      el('drop').textContent=field.drop.toFixed(4);
      el('div').textContent=m.max_abs_fluid_divergence_s_inv.toFixed(4);
    }
    const widths=m.cell_edges_m?.flatMap(e=>e.slice(1).map((x,i)=>(x-e[i])*1000));
    el('grid').textContent=field.localMesh?field.localMesh.leaf_cells.toLocaleString()+' 个单元 · 实际粗细网格':
      field.dim.join(' × ')+(widths?' · 局部格宽 '+Math.min(...widths).toFixed(1)+'–'+Math.max(...widths).toFixed(0)+' mm':'   /   Δx '+(m.spacing_m[0]*1000).toFixed(0)+' mm');
    el('step').textContent=field.geometryOnly?'几何预检 · 流体体积分数':'步 '+m.step.toLocaleString()+' · '+m.time_s.toFixed(3)+' s';
    if(m.run){
      const spanBoundary=m.run.case.wind_tunnel?'Z 两侧为不可穿透壁面。':'Z 为周期展向。';
      el('source').textContent='Rust/wgpu 求解器版本 '+m.solver_revision+'。入口沿 +X，Y 为通道高度，'+spanBoundary+'流体密度 '+m.run.case.density_kg_m3+' kg/m³，运动黏度 '+m.run.case.kinematic_viscosity_m2_s.toPrecision(2)+' m²/s，物理时间步 '+Number((m.run.case.time_step_s*1000).toPrecision(4))+' ms。';
    }
    drawSoon();scheduleMotion();
  }
  function scheduleMotion(){
    const visible=!field?.geometryOnly && !field?.localMesh && el('particles').checked;
    el('particle-motion').disabled=!visible||!field;
    el('particle-motion').textContent=playing?'暂停粒子':'播放粒子';
    const movingParticles=field?.max && playing && visible;
    const movingPlane=el('sweep').checked && el('slice').checked;
    if(!field || (!movingParticles && !movingPlane) || document.hidden){
      cancelAnimationFrame(animation);animation=0;lastPaint=0;return;
    }
    if(!animation)animation=requestAnimationFrame(animate);
  }
  function animate(now){
    animation=0;
    // Half-speed display clock. Drop excess time after a stall or tab switch.
    const rate=Math.min(.5,.9/(field.meta.run?.case.inlet_speed_m_s||1));
    const dt=lastPaint ? Math.min(.05,(now-lastPaint)/1000)*rate : 0;
    lastPaint=now;
    if(el('sweep').checked && el('slice').checked){
      const a=view.axis, n=field.dim[a];
      if(!sweepStarted){sweepStarted=now;sweepStart=view.indices[a];}
      const index=clamp(Math.round(sweepStart + Math.max(2,n*.19)*Math.sin((now-sweepStarted)*2*Math.PI/12000)),0,n-1);
      if(index!==view.indices[a]){view.indices[a]=index;cut=buildCut();drawSoon();}
    }
    if(playing&&el('particles').checked&&cloud?.advance(field,dt)){
      if(scene)scene.updateParticles(cloud,particleColor,true);
      else drawSoon();
    }
    animation=requestAnimationFrame(animate);
  }
  el('particle-motion').onclick=()=>{playing=!playing;lastPaint=0;scheduleMotion();};
  document.addEventListener('visibilitychange',scheduleMotion);
  function drawSoon(){if(!queued){queued=true;requestAnimationFrame(()=>{queued=false;draw();});}}
  function draw(){
    if(!field)return;
    const showLines=!field.geometryOnly && !field.localMesh && el('lines').checked;
    if(showLines&&!lines)lines=volumeStreamlines(field);
    if(useViewer){
      if(!scene)return;
      const linePalette=view.quantity;
      const sliceVisible=el('slice').checked;
      const showWallPoints=sliceVisible&&el('wall-points').checked&&!!cutPlan;
      el('slice-sampling-note').hidden=!sliceVisible||!hasReconstructedSlice;
      el('slice-inactive-key').hidden=!sliceVisible||!hasInactiveSlice;
      el('slice-intersection-key').hidden=!showWallPoints||!cutPlan.intersections.length;
      el('slice-wall-key').hidden=!showWallPoints||!cutPlan.markers.length;
      const sliceKey=view.axis+'/'+view.indices[view.axis]+(cutPlan?'/stl':'/voxel');
      scene.display({dim:field.dim,edges:field.meta.cell_edges_m,body:geometry,cut,sliceKey,
        sliceContour:localContour??cutPlan?.contour,wallPoints:showWallPoints?cutPlan:null,
        intersectionRadiusM:inspection ? inspection.focus.height*.008 : undefined,visible:{
        mesh:el('cell-edges').checked,
        body:el('body').checked&&(!surfaceCase||el('body-representation').value==='voxel'),
        surface:el('body').checked&&surfaceCase&&el('body-representation').value==='surface',slice:el('slice').checked}});
      scene.streamlines(showLines?lines:null,particleColor,linePalette);
      if(cloud)scene.updateParticles(cloud,particleColor,el('particles').checked);
      canvas.dataset.step=String(field.meta.step??'geometry');
      canvas.dataset.sectionIntersections=String(cutPlan?.intersections.length??0);
      return;
    }
    const W=canvas.clientWidth,H=canvas.clientHeight, dpr=Math.min(devicePixelRatio,2);
    if(!W||!H)return;
    if(canvas.width!==Math.round(W*dpr)||canvas.height!==Math.round(H*dpr)){canvas.width=Math.round(W*dpr);canvas.height=Math.round(H*dpr);}
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
    const d=field.dim, c=d.map(v=>v/2), y=view.yaw,e=view.elevation;
    const right=[Math.cos(y),Math.sin(y),0], up=[-Math.sin(y)*Math.sin(e),Math.cos(y)*Math.sin(e),Math.cos(e)];
    const front=[Math.sin(y)*Math.cos(e),-Math.cos(y)*Math.cos(e),Math.sin(e)];
    const span=v=>d.reduce((n,x,i)=>n+x*Math.abs(v[i]),0);
    const scale=Math.min((W-(W<460?34:84))/span(right),(H-95)/span(up))*view.zoom;
    const project=p=>{const q=p.map((v,i)=>v-c[i]);return [W/2+dot(q,right)*scale,H*.51-dot(q,up)*scale,dot(q,front)];};
    function path(points,close){ctx.beginPath();ctx.moveTo(points[0][0],points[0][1]);for(let i=1;i<points.length;i++)ctx.lineTo(points[i][0],points[i][1]);if(close)ctx.closePath();}
    function stroke(a,b,color,width=1){ctx.strokeStyle=color;ctx.lineWidth=width;path([a,b],false);ctx.stroke();}
    // Ground grid and the physical wind-tunnel outline retain equal scales on all axes.
    const floor=-1;
    const corners=[[0,0,floor],[d[0],0,floor],[d[0],d[1],floor],[0,d[1],floor]].map(project);
    ctx.fillStyle='rgba(57,91,94,.20)';path(corners,true);ctx.fill();
    for(let x=0;x<=d[0];x+=4)stroke(project([x,0,floor]),project([x,d[1],floor]),x%16?'#2b474c':'#36565b',.65);
    for(let b=0;b<=d[1];b+=4)stroke(project([0,b,floor]),project([d[0],b,floor]),'#365257',.65);
    for(let axis=0;axis<3;axis++)for(let j=0;j<2;j++)for(let k=0;k<2;k++){
      const a=[0,0,0];a[(axis+1)%3]=j*d[(axis+1)%3];a[(axis+2)%3]=k*d[(axis+2)%3];
      const b=a.slice();b[axis]=d[axis];stroke(project(a),project(b),'#577175',.8);
    }
    const parts=[];
    function collect(item){
      if(item.kind==='body'&&front[item.axis]*item.normal<0)return;
      const pts=item.pts.map(project);
      parts.push({item,pts,depth:pts.reduce((n,p)=>n+p[2],0)/pts.length});
    }
    if(el('slice').checked)cut.forEach(collect);
    if(el('body').checked)geometry.forEach(collect);
    if(showLines)lines.forEach(collect);
    if(el('particles').checked){
      for(let i=0;i<cloud.positions.length;i+=3){
        const head=cloud.positions.subarray(i,i+3), tail=cloud.tails.subarray(i,i+3);
        const point=project(head);
        parts.push({item:{kind:'particle',fill:particleColor(id(Math.floor(head[0]),Math.floor(head[1]),Math.floor(head[2])))},
          pts:[project(tail),point],depth:point[2]});
      }
    }
    parts.sort((a,b)=>a.depth-b.depth);
    ctx.lineJoin='round';ctx.lineCap='round';
    for(const {item,pts} of parts){
      if(item.kind==='line'){
        ctx.globalAlpha=.7;stroke(pts[0],pts[1],particleColor(item.cell),1.1);
      }else if(item.kind==='particle'){
        const [tail,head]=pts;ctx.globalAlpha=.55;
        stroke(tail,head,item.fill,W<600?1:1.4);
        ctx.globalAlpha=1;ctx.fillStyle=item.fill;ctx.beginPath();
        ctx.arc(head[0],head[1],W<600?1.15:1.65,0,2*Math.PI);ctx.fill();
      }else{
        ctx.globalAlpha=item.kind==='cut'?.75:1;ctx.fillStyle=item.fill;path(pts,true);ctx.fill();
        ctx.strokeStyle=item.fill;ctx.lineWidth=.48;ctx.stroke();
      }
    }
    ctx.globalAlpha=1;ctx.font='11px ui-monospace, monospace';ctx.textAlign='center';
    for(const [x,txt] of [[-3,'入口'],[d[0]+3,'出口']]){
      const p=project([x,d[1]/2,d[2]+2]);ctx.fillStyle='#c2d9d6';ctx.fillText(txt,p[0],p[1]-7);
    }
    const origin=[42,H-65];
    for(const [axis,c] of ['#f7a47e','#81d5a4','#80baf0'].entries()){
      const p=[origin[0]+right[axis]*19,origin[1]-up[axis]*19];
      stroke(origin,p,c,1.6);ctx.fillStyle=c;ctx.fillText('XYZ'[axis],p[0]+right[axis]*7,p[1]-up[axis]*6+2);
    }
    canvas.dataset.step=String(field.meta.step);
  }
  function selectView(axis,quantity){
    view.axis=axis;view.quantity=quantity;restartSweep();
    for(const [name,value] of [['axis',axis],['quantity',quantity]]){
      for(const b of el(name).querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.dataset.value===String(value)));
    }
  }
  function syncQuantityPicker(){
    if(!useViewer)return;
    const picker=el('quick-quantity');
    const choices=[...el('quantity').querySelectorAll('button:not([hidden])')];
    if(choices.length!==picker.options.length || choices.some((button,i)=>button.dataset.value!==picker.options[i]?.value)){
      picker.replaceChildren(...choices.map(button=>new Option(button.textContent,button.dataset.value)));
    }
    picker.disabled=choices.length<=1;
    picker.value=view.quantity;
  }
  el('quick-quantity').onchange=event=>{
    const button=[...el('quantity').querySelectorAll('button')].find(item=>item.dataset.value===event.target.value);
    button?.click();
  };
  function buttons(group,key){
    el(group).onclick=e=>{
      const b=e.target.closest('button');if(!b||b.hidden||!field)return;
      for(const x of el(group).querySelectorAll('button'))x.setAttribute('aria-pressed',x===b?'true':'false');
      view[key]=key==='axis'?Number(b.dataset.value):b.dataset.value;
      if(key==='axis'){
        restartSweep();
        if(inspection){
          const direction=[0,0,0];
          direction[view.axis]=1;
          scene.setViewDirection(direction);
        }
      }
      updateScale();cut=buildCut();drawSoon();
    };
  }
  buttons('quantity','quantity');buttons('axis','axis');
  el('position').oninput=e=>{if(field){el('sweep').checked=false;restartSweep();scheduleMotion();view.indices[view.axis]=Number(e.target.value);cut=buildCut();drawSoon();}};
  el('particles').onchange=()=>{drawSoon();scheduleMotion();};
  el('sweep').onchange=()=>{restartSweep();scheduleMotion();};
  el('slice').onchange=()=>{drawSoon();scheduleMotion();};
  for(const name of ['lines','body','cell-edges','wall-points'])el(name).onchange=drawSoon;
  el('body-representation').onchange=()=>{if(field){cut=buildCut();drawSoon();}};
  const resetCamera=()=>{if(scene){scene.reset();return;}view.yaw=-.47;view.elevation=.74;view.zoom=1;drawSoon();};
  const focusInspection=()=>{
    const [low,high]=inspection.diagnostics.bounds_m;
    const length=high[0]-low[0];
    const aspect=canvas.clientWidth/Math.max(1,canvas.clientHeight);
    const point=[...inspection.focus.point];
    let height=inspection.focus.height;
    if(height*aspect<2.12*length){
      height=2.12*length/Math.max(.4,aspect);
      point[0]=low[0]+.82*length;
      point[1]=Math.max(point[1],low[1]+.19*height);
    }
    scene.focusSide(point,height);
    scene.setProjection('orthographic');
  };
  function focusCar(){
    const bounds=field?.meta.run?.case?.source_mesh?.bounds_m;
    if(!surfaceCase || !bounds)return false;
    const [low,high]=bounds;
    const length=high[0]-low[0], height=high[1]-low[1];
    const aspect=canvas.clientWidth/Math.max(1,canvas.clientHeight);
    const viewHeight=Math.max(height*2,length*2.12/Math.max(.5,aspect));
    const z=physicalCoordinate(field,2,view.indices[2]+.5);
    scene.focusSide([low[0]+.82*length,low[1]+Math.max(.65*height,.23*viewHeight),z],viewHeight);
    scene.setProjection('orthographic');
    return true;
  }
  el('home').onclick=()=>{if(inspection)focusInspection();else if(!focusCar())resetCamera();};
  el('view-wall').onclick=()=>{
    if(inspection){
      const {axis,index}=inspection.plane;
      view.indices[axis]=index;
      selectView(axis,view.quantity);
      el('sweep').checked=false;
      el('slice').checked=el('cell-edges').checked=el('wall-points').checked=true;
      el('body-representation').value='surface';
      focusInspection();
      cut=buildCut();drawSoon();scheduleMotion();
      return;
    }
    const caseInput=field?.meta.run?.case;
    if(!caseInput?.immersed_wall)return;
    view.indices[2]=Math.floor(field.dim[2]/2);
    selectView(2,view.quantity);
    el('sweep').checked=false;
    el('slice').checked=el('cell-edges').checked=el('wall-points').checked=true;
    el('body-representation').value='surface';
    const upper=caseInput.source_mesh.bounds_m[1];
    const z=physicalCoordinate(field,2,view.indices[2]+.5);
    scene.focusSide([upper[0]-.15,upper[1]-.055,z],.46);
    cut=buildCut();drawSoon();scheduleMotion();
  };
  if (!useViewer) {
  const touches=new Map();
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);touches.set(e.pointerId,[e.clientX,e.clientY]);};
  canvas.onpointermove=e=>{
    const last=touches.get(e.pointerId);if(!last)return;
    const now=[e.clientX,e.clientY];touches.set(e.pointerId,now);
    if(touches.size===2){
      const other=[...touches].find(([k])=>k!==e.pointerId)[1];
      const dist=p=>Math.hypot(p[0]-other[0],p[1]-other[1]);
      if(dist(last)>1)view.zoom=clamp(view.zoom*dist(now)/dist(last),.5,3);
    }else{
      view.yaw-=(now[0]-last[0])*.008;
      view.elevation=clamp(view.elevation+(now[1]-last[1])*.008,-1.45,1.45);
    }
    drawSoon();
  };
  canvas.onlostpointercapture=e=>touches.delete(e.pointerId);
  canvas.onwheel=e=>{e.preventDefault();view.zoom=clamp(view.zoom*Math.exp(-.0015*e.deltaY),.5,3);drawSoon();};
  canvas.onkeydown=e=>{
    const dx={ArrowLeft:.13,ArrowRight:-.13}[e.key],dy={ArrowUp:.1,ArrowDown:-.1}[e.key];
    if(dx===undefined&&dy===undefined&&!['+','=','-','Home'].includes(e.key))return;
    e.preventDefault();view.yaw+=dx||0;view.elevation=clamp(view.elevation+(dy||0),-1.45,1.45);
    if(['+','=','-'].includes(e.key))view.zoom=clamp(view.zoom*(e.key==='-'?.9:1.1),.5,3);
    if(e.key==='Home')resetCamera();drawSoon();
  };
  new ResizeObserver(drawSoon).observe(canvas);
  }
  el('inlet').oninput=()=>el('inlet-label').value=Number(el('inlet').value).toFixed(1)+' m/s';
  function buttonState(){
    el('live').disabled=busy&&!running;
    el('live').textContent=running?'暂停求解':solver?'继续求解':'开始实时求解';
  }
  function fail(error){
    clearTimeout(timer);running=false;busy=false;
    el('status').textContent=field?'保留已求解场':'读取失败';el('help').textContent=String(error?.message||error);
    el('help').classList.add('error');
    if(solver){solver.free();device?.destroy();solver=null;device=null;}
    buttonState();el('live').disabled=!field||!navigator.gpu;
  }
  async function runtime(){
    const packed=el('embedded-wasm');
    if(!packed){const mod=await import('./pkg/lightweight_cfd.js');await mod.default();return mod;}
    const url=URL.createObjectURL(new Blob([el('embedded-glue').textContent],{type:'text/javascript'}));
    try{const mod=await import(url);await mod.default({module_or_path:decode(packed.textContent)});return mod;}
    finally{URL.revokeObjectURL(url);}
  }
  async function start(){
    if(busy)return;
    busy=true;el('help').classList.remove('error');buttonState();
    try{
      if(!solver){
        el('status').textContent='准备 WebGPU';el('help').textContent='正在按原始步进记录重建快照。';
        const mod=await runtime(), plan=snapshot.meta.run;
        if(mod.solver_revision()!==snapshot.meta.solver_revision)throw Error('当前内核版本与快照不同，请重新生成配套快照。');
        solver=await mod.Solver.from_case_json(JSON.stringify(plan.case));device=solver.gpu_device();
        const cursor=mod.ReplayCursor.from_json(JSON.stringify(plan));
        try{for(let n=cursor.next_count();n;n=cursor.next_count())await solver.frames(cursor.speed(),4,cursor.mode()!=='baseline',n);}
        finally{cursor.free();}
        schedule=structuredClone(plan);lastSpeed=plan.case.inlet_speed_m_s;
      }
      running=true;busy=false;el('status').textContent='WebGPU 求解中';
      el('help').textContent='入口调节从下一批物理步生效。可暂停后旋转或检查切面。';
      buttonState();tick();
    }catch(e){fail(e);}
  }
  async function tick(){
    if(!running||busy)return;
    busy=true;
    try{
      const n=8,speed=Number(el('inlet').value);
      await solver.frames(speed,4,schedule.case.pressure!=='baseline',n);
      if(Math.fround(lastSpeed)!==Math.fround(speed)){schedule.changes.push({step:schedule.steps+1,inlet_speed_m_s:speed});lastSpeed=speed;}
      schedule.steps+=n;
      const last=schedule.batches.at(-1);
      if(last?.count===n)last.repeats++;else schedule.batches.push({count:n,repeats:1});
      const vti=await solver.export_field_vti(JSON.stringify(schedule));reframe(readVti(vti),false);
      busy=false;buttonState();
      if(running)timer=setTimeout(tick,105);
    }catch(e){fail(e);}
  }
  el('live').onclick=()=>{
    if(running){running=false;clearTimeout(timer);el('status').textContent='求解已暂停';el('help').textContent='保留当前物理状态，继续求解会从此处推进。';buttonState();}
    else start();
  };
  async function boot(){
    const packed=el('embedded-snapshot');
    const response=packed?new Response(decode(packed.textContent)):await fetch('./samples/tapered-preview.vti.gz');
    if(!response.ok)throw Error('读取 CFD 快照失败 · '+response.status);
    const xml=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).text();
    snapshot=readVti(xml);reframe(snapshot,true);
    el('status').textContent='原生 CFD 快照';el('live').disabled=!navigator.gpu;
    el('help').textContent=navigator.gpu?'首帧来自原生求解，可由浏览器 WebGPU 继续推进。':'已显示原生三维场。实时推进需要支持 WebGPU 的浏览器，扫动可用于查看这一时刻的不同位置。';
    if(navigator.gpu && !reducedMotion)void start();
  }
  function bindLocalPresets(){
    const settings=mountLocalSettings(el('solve-fields'),inspection);
    const button=el('live');
    button.hidden=false;
    button.disabled=!navigator.gpu;
    button.textContent='运行';
    el('help').textContent=navigator.gpu?'在求解方式中选择预设。两套预设共用工况和输出时刻。':
      '预设可查看和调整，运行需要 WebGPU。';
    button.onclick=async()=>{
      const input=settings.read();
      if(!input)return;
      const runLabel={fine:'精细',quick:'快速',custom:'自定义'}[input.preset];
      button.disabled=true;
      settings.setBusy(true);
      el('status').textContent='WebGPU 计算中';
      el('help').textContent='正在计算 '+input.timeS+' s 的流场。';
      const started=performance.now();
      try{
        const calculated=await inspection.run(input);
        const edges=calculated.meta.cell_edges_m[2];
        inspection.plane.index=Math.max(0,edges.findIndex(z=>z>inspection.sliceZ)-1);
        for(const quantity of ['speed','pressure']){
          el('quantity').querySelector(`[data-value="${quantity}"]`).hidden=false;
        }
        document.querySelector('.stats').hidden=false;
        el('slice-layer-name').textContent='流场切面';
        canvas.setAttribute('aria-label','三维切割 MAC 流场，拖动旋转，滚轮缩放');
        reframe(calculated,true);
        selectView(2,'speed');
        el('status').textContent='场已更新';
        el('source').textContent='Rust/wgpu '+calculated.meta.solver_revision+' · '+calculated.meta.device;
        el('validation').textContent=calculated.localMesh.leaf_cells.toLocaleString()+' 格 · '+
          calculated.localMesh.refined_parents.toLocaleString()+' 个加密父格';
        el('help').textContent=runLabel+' · '+calculated.meta.step.toLocaleString()+' 步 · '+
          calculated.meta.time_s.toPrecision(4)+' s 物理时间 · '+((performance.now()-started)/1000).toFixed(2)+' s 耗时';
      }catch(error){
        el('status').textContent='运行未完成';
        const message=String(error?.message??error);
        const budget=message.match(/require at least (\d+) leaves; budget (\d+)/);
        el('help').textContent=budget ? `当前几何和近壁区至少需要 ${Number(budget[1]).toLocaleString()} 格，网格上限为 ${Number(budget[2]).toLocaleString()}。` : message;
      }finally{settings.setBusy(false);button.disabled=false;}
    };
  }
  function showInspection(){
    const {title, subtitle, examples, plane, field:next, diagnostics}=inspection;
    const geometryOnly=next.geometryOnly;
    document.title=title+' · 三维 CFD 工作台';
    el('case-title').textContent=title;
    el('case-subtitle').textContent=subtitle+' · '+diagnostics.partially_open_cells.toLocaleString()+' 个切割格';
    const select=el('example');
    const isGridComparison=localCheck && query.get('workbench')==='refinement';
    const options=isGridComparison?examples.filter(item=>['local','coarse','fine'].includes(item.id)):examples;
    if(isGridComparison)select.closest('label').firstChild.textContent='对照网格 ';
    const gridLabels={local:'局部加密',coarse:'粗网格',fine:'全域细网格'};
    select.replaceChildren(...options.map(item=>new Option(isGridComparison?gridLabels[item.id]:item.title,item.id)));
    select.value=inspection.id;
    select.onchange=()=>{
      const url=new URL(location.href);
      url.searchParams.set('case',select.value);
      location.assign(url);
    };
    el('sweep').checked=el('lines').checked=el('particles').checked=false;
    el('cell-edges').checked=el('wall-points').checked=true;
    const fractionButton=el('quantity').querySelector('[data-value="fraction"]');
    fractionButton.hidden=false;
    el('wall-points-name').textContent=el('wall-points-menu').textContent='网格与 STL 的交点';
    el('view-wall').hidden=false;
    el('view-wall').textContent='切割近景';
    el('validation').hidden=false;
    const cutDiagnostics=next.meta.cut_geometry_diagnostics;
    if(geometryOnly)document.querySelectorAll('[data-flow-only]').forEach(node=>{node.hidden=true;});
    if(next.localMesh){
      for(const selector of ['#particle-motion','label:has(#lines)','label:has(#particles)',
        '[data-toggle="lines"]','[data-toggle="particles"]','#quantity [data-value="curl"]',
        '#quantity [data-value="w"]','#body-representation-label'])document.querySelector(selector).hidden=true;
      el('source').textContent=geometryOnly?'已配准 STL · 分块网格几何预检。':
        'Rust/wgpu 版本 '+next.meta.solver_revision+'。流场数值采样自实际粗细网格单元。';
      const mesh=next.localMesh;
      el('validation').textContent=mesh.refined_parents.toLocaleString()+' 个父格被细分，'+
        mesh.interface_coarse_sides.toLocaleString()+' 个粗细接口。'+
        (mesh.blockers.length?' 待解析的分离壁面格 '+diagnostics.multiple_wall_patch_cells.length+' 个。':'');
      if(geometryOnly){
        el('slice-layer-name').textContent=document.querySelector('[data-toggle="slice"]').textContent='几何切面';
        canvas.setAttribute('aria-label','三维分块切割网格，拖动旋转，滚轮缩放');
      }
    }else if(geometryOnly){
      el('slice-layer-name').textContent=document.querySelector('[data-toggle="slice"]').textContent='几何切面';
      canvas.setAttribute('aria-label','三维切割网格，拖动旋转，滚轮缩放');
      el('body-representation').options[1].textContent='完全占据的实体格';
      el('source').textContent='原始三角面为已配准的 Windsor STL。切割几何与显示共用三个方向的非均匀网格边线。';
      el('validation').textContent=diagnostics.multiple_wall_patch_cells.length.toLocaleString()+' 个切割格内有多片分离的壁面。';
    }else{
      el('validation').textContent=cutDiagnostics.active_cut_cells.toLocaleString()+' 个切割格参与求解。'+
        cutDiagnostics.discarded_cells.toLocaleString()+' 个微小流体格已封闭。';
    }
    el('display-note').textContent=next.fineBox?'深色边界圈出细网格块，格线沿实际粗细单元绘制。黄色圆点是 STL 与网格的切割交点。':
      '黄色圆点是 STL 截线与网格线的交点。体积占比表示整格中流体所占体积，颜色只绘在切面上的流体部分。';
    el('help').textContent=geometryOnly?'这是车身几何预检。拖动滑块可检查不同位置的切割。':'这是一个原生求解时刻。扫动切面会移动观察位置。';
    selectView(plane.axis,geometryOnly?'fraction':'speed');
    reframe(next,true);
    el('status').textContent=geometryOnly?'几何预检':'原生场快照';
    if(inspection.run)bindLocalPresets();
    else if(inspection.solve && navigator.gpu){
      const button=el('live');
      const pressure=document.createElement('select');
      pressure.id='local-pressure-guess';
      pressure.append(new Option('上一步压力','previous'),new Option('高斯压力修正','gaussian'));
      pressure.value=inspection.gaussianPressure?'gaussian':'previous';
      const pressureLabel=document.createElement('label');
      pressureLabel.htmlFor=pressure.id;
      pressureLabel.append('压力初值 ',pressure);
      el('solve-fields').append(pressureLabel);
      button.hidden=false;
      button.disabled=false;
      button.textContent='用 WebGPU 复算';
      button.onclick=async()=>{
        const useGaussian=pressure.value==='gaussian';
        pressure.disabled=button.disabled=true;
        el('status').textContent='WebGPU 复算中';
        el('help').textContent='正在按存档工况推进 '+next.meta.step+' 步。';
        const started=performance.now();
        try{
          const {field:calculated,velocityGap,pressureGap}=await inspection.solve(useGaussian);
          reframe(calculated,false);
          el('status').textContent='WebGPU 场快照';
          el('source').textContent='Rust/wgpu 版本 '+calculated.meta.solver_revision+' · '+calculated.meta.device+
            (useGaussian?' · '+calculated.meta.gaussian_pressure_kernels+' 个压力高斯核':' · 上一步压力初值');
          el('help').textContent='浏览器复算 '+calculated.meta.step+' 步，含初始化和读取 '+((performance.now()-started)/1000).toFixed(2)+
            ' s。相对原生存档的最大速度差 '+velocityGap.toPrecision(3)+' m/s，最大静压差 '+pressureGap.toPrecision(3)+' Pa。';
        }catch(error){
          el('status').textContent='复算未通过';
          el('help').textContent=String(error?.message??error);
        }finally{pressure.disabled=button.disabled=false;}
      };
    }
    requestAnimationFrame(focusInspection);
  }
  if(useViewer){
    document.body.classList.add('project');
    if(cutCheck){
      document.body.classList.add('cut-inspection');
      document.querySelectorAll('[data-live-only]').forEach(node=>{node.hidden=true;});
      el('case-title').textContent='STL 切割预览';
      el('case-subtitle').textContent='正在读取算例';
      el('status').textContent='读取切割数据';
    }
    Promise.all([
      import('./vendor/mz-3d-viewer/scene.js?viewer=529afd2-workbench-theme'),
      localCheck ? import('./volume-local-preview.js?preset=1').then(module=>module.loadLocalPreview(query))
        : cutCheck ? import('./volume-cut-preview.js').then(module=>module.loadCutPreview(query,readVti))
        : import('./volume-workbench.js'),
      import('./volume-viewport-controls.js?layout=6'),
      surfaceCase && import('./volume-stl-slice.js?wall=2'),
    ])
      .then(async ([viewer,page,controls,wallGeometry])=>{
        if(cutCheck)inspection=page;
        scene=await viewer.createVolumeScene(canvas,{navCube:el('navCube')});
        controls.mountViewportControls(scene,canvas);
        canvas.dataset.renderer='mz-3d-viewer';
        if(surfaceCase){
          let bytes=inspection?.surfaceBytes;
          if(!bytes){
            const response=await fetch('./samples/ahmed-standard-25.stl',{cache:'no-store'});
            if(!response.ok)throw Error('无法读取 Ahmed 原始三角面');
            bytes=await response.arrayBuffer();
          }
          const surface=wallGeometry.readBinaryStl(bytes,inspection?.diagnostics.scale_to_m);
          if(inspection && surface.hash!==inspection.diagnostics.source_fnv1a64)throw Error('原始 STL 与切割几何不匹配');
          registeredSurface={...surface,...wallGeometry};
          scene.setSurface(surface.positions);
          el('body-representation-label').hidden=false;
          el('wall-points-label').hidden=false;
          el('wall-points-menu').hidden=false;
        }
        if (savedId) {
          const saved=await readWorkbenchRecord(savedId);
          if (!['field','volume-frame'].includes(saved?.kind)) throw Error('此浏览器找不到该全场结果。');
          let next;
          if (saved.kind === 'volume-frame') {
            const cells=saved.frameMeta.grid_cells.reduce((a,b)=>a*b,1);
            const bytes=await saved.blob.arrayBuffer();
            if (bytes.byteLength!==cells*17) throw Error('全场快照尺寸不匹配。');
            next=summarize(saved.frameMeta,new Float32Array(bytes,0,3*cells),
              new Float32Array(bytes,12*cells,cells),new Uint8Array(bytes,16*cells,cells));
            el('source').textContent='Rust/wgpu · '+(saved.frameMeta.solver_revision ?? '已保存记录');
          } else next=readVti(await saved.blob.text());
          document.querySelectorAll('[data-live-only]').forEach(node=>node.hidden=true);
          el('case-title').textContent=saved.title;
          selectView(2,'speed');
          reframe(next,true);
          el('status').textContent=saved.failed?'只读 · 最后接受场':'只读 · 已保存全场快照';
          el('help').textContent='快照包含一个已接受场时刻，可通过案例的历史结果查看其它记录。';
        }else if(inspection)showInspection();
        else{
          await page.mountWorkbench({readVti,summarize,reframe,selectView,scene,surfaceHash:registeredSurface?.hash});
          if(surfaceCase && field?.meta.run.case.immersed_wall)el('view-wall').hidden=false;
          if(surfaceCase)requestAnimationFrame(focusCar);
        }
      }).catch(e=>{
        el('status').textContent='三维工作台加载失败';
        el('help').textContent=String(e?.message||e)+' ';
        if(!cutCheck){
          const link=document.createElement('a');link.href='?classic';link.textContent='打开兼容预览';el('help').append(link);
        }
        if(el('dock-solve').getAttribute('aria-expanded')!=='true')el('dock-solve').click();
        el('status').title=String(e?.message||e);
      });
  }else boot().catch(fail);
})();
