import {FRAME_STRIDE} from './run-history.js';
import {defaultCase} from './case-form.js';
import init, {Solver,verify_plane_channel,stl_raster_json} from './pkg/lightweight_cfd.js';

const methods=[
  ['单层谱投影＋壁面修正',false,true,false,8],
  ['单层谱投影＋径向基网络',false,true,true,8],
  ['单层数值多重网格',false,false,false,8],
  ['完整三维＋学习粗层修正',true,true,false,1],
];
const status=document.getElementById('status'), results=document.getElementById('results');
const median=values=>values.slice().sort((a,b)=>a-b)[Math.floor(values.length/2)];

async function trial([name,full,learned,rbf,batch]){
  const start=performance.now();
  const solver=full?await Solver.create_full_span():await Solver.create();
  const device=solver.gpu_device();
  try{
    solver.use_rbf(rbf);
    const initialized=performance.now();
    let maxDivergence=0,force=0;
    for(let step=0;step<480;step+=batch){
      const values=await solver.frames(step<240?1:1.25,4,learned,batch);
      for(let j=0;j<values.length;j+=FRAME_STRIDE){
        maxDivergence=Math.max(maxDivergence,values[j+4]);force=values[j];
      }
    }
    if(!(maxDivergence<=0.08&&Number.isFinite(force)))throw Error('质量守恒或受力检查失败');
    return {name,ms:performance.now()-start,initMs:initialized-start,maxDivergence,force};
  }finally{solver.free();device.destroy();}
}
document.querySelector('#run').onclick=async event=>{
  const button=event.currentTarget;button.disabled=true;document.querySelector('#volume-bench').disabled=true;results.textContent='';
  try{
    await init();
    const rows=[];
    for(let round=0;round<5;round++){
      for(const method of (round%2?[...methods].reverse():methods)){
        status.textContent='第 '+(round+1)+' 轮 · '+method[0];
        rows.push(await trial(method));
      }
    }
    const [uError,dp,expected]=await verify_plane_channel();
    results.textContent=methods.map(([name])=>{
      const r=rows.filter(x=>x.name===name);
      return name+'  '+median(r.map(x=>x.ms)).toFixed(1)+' ms / 480 步 · 最大散度 '+Math.max(...r.map(x=>x.maxDivergence)).toFixed(5)+' s⁻¹';
    }).join('\n')+'\n\n平行板内流：速度相对 L2 误差 '+(100*uError).toFixed(4)+'%，压降 '+dp.toFixed(6)+' Pa，解析值 '+expected.toFixed(6)+' Pa。';
    status.textContent='测试完成';
  }catch(e){status.textContent='测试停止 · '+(e.message||e);}finally{button.disabled=false;document.querySelector('#volume-bench').disabled=false;}
};

async function volumeTrial(bytes,accelerated){
  const start=performance.now();
  const raster=JSON.parse(stl_raster_json(bytes,.01,.001));
  const meshMs=performance.now()-start;
  const solver=await Solver.from_case_json(JSON.stringify({...defaultCase,span:'full',
    pressure:accelerated?'learned':'baseline',geometry:{type:'voxel_body',solid_runs:raster.solid_runs}}));
  const device=solver.gpu_device();
  try{
    const setupMs=performance.now()-start;
    let t96=0,force=0,div=0;
    for(let n=0;n<480;n+=8){
      const frames=await solver.frames(1,4,accelerated,8);
      for(let j=0;j<frames.length;j+=FRAME_STRIDE)div=Math.max(div,frames[j+4]);
      force=frames.at(-FRAME_STRIDE)*.08;
      if(n+8===96)t96=performance.now()-start;
    }
    if(!(div<=solver.divergence_tolerance_per_s() && Number.isFinite(force)))throw Error('三维收支或受力校验失败');
    return {meshMs,setupMs,t96,t480:performance.now()-start,div,force};
  }finally{solver.free();device.destroy();}
}

document.querySelector('#volume-bench').onclick=async event=>{
  const button=event.currentTarget;
  button.disabled=true;document.querySelector('#run').disabled=true;results.textContent='';
  try{
    const loadStart=performance.now();
    const [_,response]=await Promise.all([init(),fetch('./samples/tapered-block-mm.stl')]);
    if(!response.ok)throw Error('STL 读取失败');
    const bytes=new Uint8Array(await response.arrayBuffer());
    const loadMs=performance.now()-loadStart;
    const rows={baseline:[],direct:[]};
    for(let round=0;round<5;round++){
      for(const method of (round%2?['direct','baseline']:['baseline','direct'])){
        status.textContent='三维风洞 · 第 '+(round+1)+' 轮 · '+(method==='direct'?'粗层直接修正':'原数值迭代');
        rows[method].push(await volumeTrial(bytes,method==='direct'));
      }
    }
    const summaries=Object.entries(rows).map(([method,trials])=>{
      const mid=key=>median(trials.map(row=>row[key])).toFixed(1);
      return (method==='direct'?'粗层直接修正':'原数值迭代')+' · 五轮中位 · 96 步 '+mid('t96')+
        ' ms · 480 步 '+mid('t480')+' ms · 体素化 '+mid('meshMs')+' ms · 初始化完成 '+mid('setupMs')+
        ' ms\n末步总阻力 '+trials.at(-1).force.toFixed(7)+' N · 全程最大散度 '+
        Math.max(...trials.map(row=>row.div)).toFixed(5)+' s⁻¹';
    });
    const ratio=median(rows.baseline.map(r=>r.t480))/median(rows.direct.map(r=>r.t480));
    results.textContent='三维锥形实体 · 96 × 40 × 8 格 · 每批 8 步 · 散度容差 0.08 s⁻¹\n'+
      'Wasm 初始化及 STL 读取 '+loadMs.toFixed(1)+' ms\n\n'+summaries.join('\n\n')+
      '\n\n480 步耗时比（原数值迭代 / 粗层直接修正） '+ratio.toFixed(2)+'×';
    status.textContent='测试完成';
  }catch(e){status.textContent='测试停止 · '+(e.message||e);}
  finally{button.disabled=false;document.querySelector('#run').disabled=false;}
};
