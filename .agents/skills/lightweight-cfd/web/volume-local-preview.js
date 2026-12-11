import {inspectionAssets} from './volume-cut-preview.js';

function nearestEdge(edges, x) {
  let a = 0, b = edges.length - 1;
  while (a + 1 < b) {
    const m = Math.floor((a + b) / 2);
    if (edges[m] <= x) a = m; else b = m;
  }
  return Math.abs(edges[a] - x) < Math.abs(edges[b] - x) ? a : b;
}

function leafField(data) {
  const geometryOnly = data.format === 'lightweight-cfd-local-grid-v1';
  if ((!geometryOnly && data.format !== 'lightweight-cfd-local-field-v1') || !data.leaves?.length) {
    throw Error('缺少分块网格快照');
  }
  const mesh = data.mesh;
  const edges = data.case.cell_edges_m.map(axis => {
    const e = axis.map(Math.fround);
    return mesh.refined_parents ? e.slice(0,-1).flatMap((x,i) => [x,Math.fround(x + Math.fround(e[i+1]-x)*.5)]).concat(e.at(-1)) : e;
  });
  const dim = edges.map(e => e.length - 1);
  const leaves = data.leaves.map(leaf => ({
    bounds:leaf.bounds_m.map(q => q.map((x,d) => nearestEdge(edges[d],x))),
    fraction:leaf.fluid_fraction,
    value:geometryOnly || leaf.value_index === null ? null : data.cell_field[leaf.value_index],
  }));
  const fineBox = mesh.fine_box_m?.map(q => q.map((x,d) => nearestEdge(edges[d],x)));
  let max = 0, pMin = Infinity, pMax = -Infinity;
  for(const leaf of leaves) {
    if(!leaf.value)continue;
    const [u,v,w,p] = leaf.value;
    leaf.speed = Math.hypot(u,v,w);
    max = Math.max(max,leaf.speed);
    pMin = Math.min(pMin,p);
    pMax = Math.max(pMax,p);
  }
  const drop = data.inlet_pressure_area_integral_pa_m2/mesh.inlet_open_area_m2 -
    data.outlet_pressure_area_integral_pa_m2/mesh.outlet_open_area_m2;
  return {dim,geometryOnly,localMesh:mesh,max,pMin,pMax,drop,leaves,fineBox,meta:{
    cell_edges_m:edges, spacing_m:mesh.minimum_width_m, step:data.step, time_s:data.time_s,
    max_abs_fluid_divergence_s_inv:data.last?.max_abs_divergence_s_inv,
    solver_revision:data.solver_revision, device:data.device,
    gaussian_pressure_kernels:data.gaussian_pressure_kernels ?? 0,
  }};
}

function rectangle(t, plane, low, high) {
  const j=(t+1)%3, k=(t+2)%3;
  return [[low[j],low[k]],[high[j],low[k]],[high[j],high[k]],[low[j],high[k]]].map(([u,v]) => {
    const point = [0,0,0];
    [point[t],point[j],point[k]] = [plane,u,v];
    return point;
  });
}

// @entry Render one actual rectangle per leaf, even where the slice-coordinate
// basis also contains the midpoints needed by an adjacent refined block.
export function localSection(field, plan, axis, index, quantity, color, inactiveColor) {
  const j=(axis+1)%3, k=(axis+2)%3, plane=index+.5;
  const items = [];
  let inactive = false;
  for(const leaf of field.leaves) {
    const [low,high] = leaf.bounds;
    if(plane < low[axis] || plane > high[axis] || !leaf.fraction)continue;
    const single = high[j]-low[j]===1 && high[k]-low[k]===1;
    const parts = single ? plan?.cells.get(low[k]*field.dim[j]+low[j]) : undefined;
    if(parts===null || parts?.length===0)continue;
    const missing = quantity!=='fraction' && !leaf.value;
    inactive ||= missing;
    const scalar = quantity==='fraction' ? 100*leaf.fraction : quantity==='pressure' ? leaf.value?.[3] : leaf.speed;
    const fill = missing ? inactiveColor : color(scalar);
    if(parts)for(const part of parts)items.push({...part,fill,kind:'cut'});
    else items.push({pts:rectangle(axis,plane,low,high),fill,kind:'cut'});
  }
  let contour=plan?.contour;
  if(field.fineBox && plane>field.fineBox[0][axis] && plane<field.fineBox[1][axis]) {
    const corners=rectangle(axis,plane,...field.fineBox);
    contour=[...(plan?.contour??[]),...corners.map((point,i)=>[point,corners[(i+1)%corners.length]])];
  }
  return {items,contour,inactive};
}

function localWorker(runtime, surfaceBytes, input) {
  return new Promise((resolve,reject)=>{
    const worker = new Worker(new URL('./volume-local-worker.js?preset=1',import.meta.url),{type:'module'});
    const finish = () => { clearTimeout(timer); worker.terminate(); };
    const timer = setTimeout(()=>{
      finish();
      reject(Error('浏览器求解超过 5 分钟，已结束运行。'));
    },300000);
    worker.onmessage=({data})=>{
      finish();
      if (data.error) {reject(Error(data.error));return;}
      try {resolve(JSON.parse(data.payload));}
      catch(error) {reject(error);}
    };
    worker.onerror=event=>{finish();reject(Error(event.message || 'WebGPU 工作线程失败'));};
    const stl=surfaceBytes.slice(0);
    worker.postMessage({runtime,stl,...input},[stl]);
  });
}

// @entry Load the actual adaptive leaves and the verified native or browser field.
export async function loadLocalPreview(query) {
  const {asset,assetUrl,examples,selected} = await inspectionAssets(query,'local-preview');
  const runtime = selected.runtime && assetUrl(selected.runtime).href;
  const [stored,surfaceBytes,caseInput,quickGrid] = await Promise.all([
    selected.data && asset(selected.data).then(async response => {
      const stream = response.body.pipeThrough(new DecompressionStream('gzip'));
      return new Response(stream).json();
    }),
    asset(selected.surface).then(response => response.arrayBuffer()),
    selected.caseInput && asset(selected.caseInput).then(response=>response.json()),
    selected.quickGrid && asset(selected.quickGrid).then(response=>response.json()),
  ]);
  const data = stored ?? await localWorker(runtime,surfaceBytes,{action:'grid',caseInput});
  const field = leafField(data);
  const level = field.meta.cell_edges_m[2].findIndex(z=>z>selected.sliceZ)-1;
  const gaussianPressure = field.meta.gaussian_pressure_kernels > 0;
  const solve = runtime && !field.geometryOnly ? async (useGaussian = gaussianPressure) => {
    const result=await localWorker(runtime,surfaceBytes,{caseInput:data.case,steps:data.step,gaussianPressure:useGaussian});
    if(result.step!==data.step || result.solver_revision!==data.solver_revision ||
        result.mesh.cut.source_fnv1a64!==data.mesh.cut.source_fnv1a64 ||
        result.mesh.leaf_cells!==data.mesh.leaf_cells || result.cell_field.length!==data.cell_field.length){
      throw Error('浏览器复算的版本、网格或步数与存档不匹配');
    }
    if (((result.gaussian_pressure_kernels ?? 0) > 0) !== useGaussian) {
      throw Error('浏览器复算返回的压力修正方式与所选配置不匹配');
    }
    let velocityGap=0,pressureGap=0;
    for(const [i,u] of result.cell_field.entries()){
      const v=data.cell_field[i];
      velocityGap=Math.max(velocityGap,Math.hypot(u[0]-v[0],u[1]-v[1],u[2]-v[2]));
      pressureGap=Math.max(pressureGap,Math.abs(u[3]-v[3]));
    }
    return {field:leafField(result),velocityGap,pressureGap};
  } : null;
  const run = runtime && caseInput ? async input => {
    const result = await localWorker(runtime,surfaceBytes,{action:'run',...input});
    if (result.mesh.cut.source_fnv1a64 !== data.mesh.cut.source_fnv1a64 ||
        !Number.isFinite(result.time_s) || Math.abs(result.time_s-input.timeS) > Math.max(1e-9,input.timeS*2e-7)) {
      throw Error('返回结果的几何或物理时刻与所选配置不匹配');
    }
    return leafField(result);
  } : null;
  return {...selected,examples,field,diagnostics:data.mesh.cut,surfaceBytes,gaussianPressure,
    plane:{axis:2,index:Math.max(0,level)}, section:localSection,solve,run,caseInput,quickGrid,
  };
}
