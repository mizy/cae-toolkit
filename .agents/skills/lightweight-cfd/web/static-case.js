// @entry Read-only workbench case backed by packed window-mean fields. No WebGPU solve and no
// replay: the page shows what the native run wrote (see scripts/static-field/pack.py).
async function loadWindow(def,n,summarize) {
  const base='./samples/'+def.sample+'-w'+n;
  const [manifestResponse,fieldResponse]=await Promise.all([
    fetch(base+'.json',{cache:'no-store'}),fetch(base+'.f32.gz',{cache:'no-store'})]);
  if(!manifestResponse.ok||!fieldResponse.ok)throw Error('无法读取静态场样本 '+def.sample+' 窗口 '+n);
  const manifest=await manifestResponse.json();
  if(manifest.format!=='lightweight-cfd-static-field-v1')throw Error('静态场格式不受支持');
  const raw=await new Response(fieldResponse.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const {case:c,window:w}=manifest, dim=c.grid_cells, cells=dim[0]*dim[1]*dim[2];
  if(raw.byteLength!==cells*16)throw Error('静态场尺寸与网格不匹配');
  const packed=new Float32Array(raw), u=new Float32Array(3*cells), p=new Float32Array(cells), mask=new Uint8Array(cells);
  for(let i=0;i<cells;i++){
    u[3*i]=packed[4*i];u[3*i+1]=packed[4*i+1];u[3*i+2]=packed[4*i+2];p[i]=packed[4*i+3];
  }
  for(const [start,count] of c.geometry.solid_runs){
    if(start+count>cells)throw Error('固体掩码越界');
    mask.fill(1,start,start+count);
  }
  // spacing_m is the mean cell width per axis; the viewer reads it only to pick label precision.
  const spacing=c.cell_edges_m.map(e=>(e.at(-1)-e[0])/(e.length-1));
  const meta={format:'lightweight-cfd-field-v1',grid_cells:dim,cell_edges_m:c.cell_edges_m,spacing_m:spacing,
    solver_revision:manifest.solver_revision,step:w.end_step,time_s:w.end_step*c.time_step_s,
    max_abs_fluid_divergence_s_inv:w.max_sampled_div_per_s,run:{case:c}};
  return {manifest,field:summarize(meta,u,p,mask)};
}

export async function mountStaticCase(def,{el,summarize,reframe,scene}) {
  document.querySelectorAll('[data-live-only]').forEach(node=>{node.hidden=true;});
  el('inlet').disabled=true;
  el('live').disabled=true;el('live').textContent='只读结果';
  let token=0;
  async function show(n,first) {
    const mine=++token;
    el('status').textContent='读取窗口 '+n;
    const {manifest,field}=await loadWindow(def,n,summarize);
    if(mine!==token)return;
    const c=manifest.case,w=manifest.window;
    el('inlet').value=c.inlet_speed_m_s;
    el('inlet-label').textContent=c.inlet_speed_m_s.toFixed(2)+' m/s';
    el('force').textContent=w.mean_drag_n.toPrecision(4)+' N';
    el('lift').textContent=w.mean_lift_n.toPrecision(4)+' N';
    el('force-range').textContent='窗口 '+w.index+' 均值，步 '+(w.end_step-w.stride*(w.samples-1))+' – '+w.end_step;
    el('help').textContent='显示原生求解写出的 '+w.samples+' 帧窗口平均场，页面不再求解。散度为采样帧最大值。求解器版本 '+manifest.solver_revision+'。';
    // A fresh session object makes reframe rebuild the tracer cloud for the new field.
    reframe(field,first,{});
    el('status').textContent='只读 · 窗口平均场';
  }
  const last=def.windows.at(-1);
  const label=document.createElement('label');
  label.textContent='统计窗 ';
  const select=document.createElement('select');
  select.id='static-window';
  for(const n of def.windows)select.append(new Option('窗口 '+n+(n===last?'（最后）':''),String(n)));
  select.value=String(last);
  select.onchange=()=>{show(Number(select.value),false).catch(e=>{el('status').textContent='读取失败';el('help').textContent=String(e?.message||e);});};
  label.append(select);
  label.className='pane-stat-window';
  (document.querySelector('#pane-statistics') ?? document.querySelector('.solver-bar')).append(label);
  const focus=()=>{
    const canvas=el('scene');
    const embedded=window.frameElement?.hasAttribute('data-cfd-workbench-frame');
    const height=embedded ? Math.max(def.focus.height,2.55*canvas.clientHeight/Math.max(1,canvas.clientWidth)) : def.focus.height;
    const point=embedded ? [def.focus.point[0]+.32,def.focus.point[1]+.14,def.focus.point[2]] : def.focus.point;
    scene?.focusSide(point,height,embedded ? [.18,.20,1] : undefined);
  };
  if(scene&&def.focus){
    const button=document.createElement('button');
    button.className='camera';button.id='view-vehicle';button.textContent='对准车体';button.onclick=focus;
    el('home').before(button);
  }
  await show(last,true);
  // The scene learns its extent when the first frame draws, so focus after two frames.
  requestAnimationFrame(()=>requestAnimationFrame(focus));
}
