import {readWorkbenchRecord,saveWorkbenchRecord} from './workbench-records.js';
import {curve, field, number} from './planar-experiment-plots.js?v=6';
import {sectionComparison} from './planar-section-comparison.js?v=2';
import {mountPlanarControls} from './planar-workbench.js?v=4';

const cases = {
  armaly: {
    title:'Armaly · 层流后向台阶',
    setup:'Re = 389（以上游水力直径计）。台阶高 S = 4.9 mm，入口通道高 5.2 mm，上下壁无滑移；复算静止起步，抛物线速度入口逐渐开启，出口表压 0 Pa。',
    scope:'实验剖面来自论文图 16 的数字化表格。MAC 使用上游 10S、下游 20S 的紧凑二维域，实验上游段为 200 mm。剖面差值在相同高度的共同点上计算，百分比以入口平均速度归一化。',
    sources:[['原始实验 · Armaly 等','https://doi.org/10.1017/S0022112083002839'],
      ['Feel++ 数字化剖面','https://docs.feelpp.org/cases/0.109/cfd/laminar_isothermal_backward_facing_step/README.html#_velocity_profiles_at_re389'],
      ['再附着读数说明','https://dimensionlab.org/validation/ryuchi/armaly-bfs-re389']],
  },
  driver: {
    title:'Driver–Seegmiller · 湍流后向台阶',
    setup:'空气风洞，台阶高 H = 12.7 mm，Reᴴ ≈ 36,000，来流参考速度约 44 m/s。轻量 CFD 用同尺度二维 MAC 工况复算；入口湍流度和壁面模型与风洞未完全匹配，结果作为同坐标诊断。',
    scope:'实测点与 NASA 发布的 CFL3D SSTm 数值曲线对照。Cp 两组均采用远下游对齐后的压力基准。MAC 曲线来自浏览器 WebGPU 实时运行，只在双方共同坐标上统计误差。',
    sources:[['NASA TMR · 原始测点','https://tmbwg.github.io/turbmodels/backstep_val.html'],
      ['NASA TMR · CFL3D SSTm','https://tmbwg.github.io/turbmodels/backstep_val_sst.html']],
  },
  'mit-square': {
    title:'MIT 水槽实验 · 方柱绕流',
    setup:'0° 正对来流的方柱，Re = 10,000。轻量 CFD 用同边长、同来流的二维 MAC 工况复算；实验具有有限展向和湍流来流，MAC 结果只能作为二维截面诊断。',
    scope:'PIV 是作者发布的经处理实验测速；平均场做了镜像对称化，坐标按发布数据已对齐。相位回放是一轮涡脱落中各相位的条件平均。表压来自独立 nekRS DNS，web 运行只比较速度。',
    sources:[['Harvard Dataverse · PIV / DNS','https://doi.org/10.7910/DVN/4POHU5'],
      ['测量与处理说明 · Zhang 等','https://arxiv.org/html/2611.09632v1']],
  },
};
const $ = id=>document.getElementById(id);
const controls = mountPlanarControls(document.querySelector('.planar-commands'),$('result-panel'));
const {setStatus:status,pause} = controls;
const name = new URLSearchParams(location.search).get('example') ?? 'armaly';
const meta = Object.hasOwn(cases,name) ? cases[name] : undefined;
if (name==='mit-square') $('fields').dataset.planarComparison='expanded';
const bytes = text=>Uint8Array.from(atob(text),c=>c.charCodeAt(0));

function unpack(text) {
  const raw = bytes(text);
  const floats = new DataView(raw.buffer);
  return Float32Array.from({length:raw.length/4},(_,i)=>floats.getFloat32(4*i,true));
}

function unpackJson(text) {
  const stream = new Blob([bytes(text)]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).json();
}

let data, render, mode, cursor = 0, pending = false;
let startup, steady, worker, call = 0, armalyX, armalyY, armalyCount;
let mitFields, phases;
let macResults = {};
let fieldOverviewOpen = true;
const center = axis=>axis.slice(1).map((b,i)=>(axis[i]+b)/2);
const quantity = ()=>$('quantity').value;
const fieldNote = text => {$('field-note').hidden = !text; $('field-note').textContent=text;};
const fieldLabels = {u:'流向速度 U',v:'横向速度 V',p:'表压 p',cp:'壁面压力系数 Cp',cf:'壁面摩擦系数 Cf'};

function metrics(values, target='metrics') {
  $(target).replaceChildren(...values.map(([label,value])=>{
    const row=document.createElement('div'), dt=document.createElement('dt'),dd=document.createElement('dd');
    dt.textContent=label; dd.textContent=value; row.append(dt,dd); return row;
  }));
}

function comparison(title, legend, values, context, diagnostic=false) {
  $('comparison-title').textContent=title;
  $('comparison-legend').replaceChildren(...legend.map(([label, className])=>{
    const key=document.createElement('span');
    key.className=className;
    key.textContent=label;
    return key;
  }));
  $('comparison-values').hidden=!values.length;
  metrics(values,'comparison-values');
  const note=$('comparison-context');
  note.textContent=context;
  note.toggleAttribute('data-diagnostic',diagnostic);
}

function signed(value,digits=4) {
  return Number.isFinite(value) ? `${value>0?'+':''}${number(value,digits)}` : '—';
}

function selectFrame(index) {
  cursor=index;
  render();
}

function driver() {
  status('已载入风洞实测及 NASA CFD 对照');
  controls.setQuantities(Object.entries(fieldLabels).filter(([key])=>key!=='p'),render);
  $('station').replaceChildren(...data.profiles.map((profile,index)=>new Option(`x/H = ${profile.station}`,index)));
  $('station').onchange=render;
  $('station').value=String(data.profiles.findIndex(p=>p.station===4));
  controls.setRun('运行',()=>runExperimentCase('driver'));
}

function renderDriver() {
  const key=quantity(), profiles=$('profiles');
  profiles.replaceChildren();
  const mac=macResults.driver;
  if (mac && (key==='u'||key==='v')) {
    renderMacSamples('driver',key);
    return;
  }
  const isProfile=key==='u'||key==='v';
  $('station-label').hidden=key!=='v';
  const station=data.profiles[Number($('station').value)];
  const series=isProfile ? station[key] : data[key];
  const label=fieldLabels[key]+(isProfile?` · x/H = ${station.station}`:' · 下壁');
  let plotted=series;
  if (!isProfile) {
    const lo=series.experiment[0][0], hi=series.experiment.at(-1)[0];
    plotted={...series,comparison:series.comparison.filter(([x])=>x>=lo&&x<=hi)};
  }
  const plot=isProfile ? {x:`${key.toUpperCase()} / Uref`,y:'y / H',reverseFlow:key==='u'} : {x:'x / H',y:key==='cp'?'Cp':'Cf'};
  if (key==='u') {
    profiles.hidden=true;
    renderDriverSections(key);
  } else {
    profiles.hidden=false;
    curve(profiles,label,plotted,plot);
  }
  const {experiment,uncertainty,cfl3d_sst}=data.reattachment;
  const values=[['实验再附着',`${experiment} ± ${uncertainty} H`],['NASA CFD 再附着',`约 ${cfl3d_sst} H`],
    ['再附着差 · CFD − 实验',`${signed(cfl3d_sst-experiment,2)} H`]];
  if (key==='u') {
    const errors=[];
    for (const profile of data.profiles) {
      const compared=profile.u.comparison ?? [];
      const heights=compared.map(point=>point[1]), speeds=compared.map(point=>point[0]);
      for (const [observed,height] of profile.u.experiment) {
        const predicted=interpolate(heights,speeds,height);
        if (Number.isFinite(predicted)) errors.push(predicted-observed);
      }
    }
    if (errors.length) {
      const rms=Math.sqrt(errors.reduce((sum,error)=>sum+error*error,0)/errors.length);
      values.push(['五截面合并 RMSE',`${number(rms*100)}% Uref · ${errors.length} 对`]);
    }
  } else if (series.comparison) {
    // In velocity profiles y is the common coordinate. For Cp and Cf it is x.
    const coordinate = isProfile ? 1 : 0, value = 1-coordinate;
    const ordered=[...series.comparison].sort((a,b)=>a[coordinate]-b[coordinate]);
    const axis=ordered.map(p=>p[coordinate]), computed=ordered.map(p=>p[value]);
    const errors=series.experiment.map(p=>interpolate(axis,computed,p[coordinate])-p[value]).filter(Number.isFinite);
    if(errors.length) {
      const rms=Math.sqrt(errors.reduce((sum,e)=>sum+e*e,0)/errors.length);
      values.push(['当前图 RMSE',`${number(isProfile?rms*100:rms)}${isProfile?'% Uref':''} · ${errors.length} 对`]);
    }
  }
  comparison(series.comparison?'风洞实测 vs NASA CFD':'风洞实测 · 横向速度',
    series.comparison ? [['风洞实测点','legend-measured'],['CFL3D SSTm 曲线','legend-computed']] :
      [['风洞实测点','legend-measured']],values,
    series.comparison?'计算曲线来自公开 CFL3D SSTm 结果；自研 MAC 的同工况对照待完成。':
      `横向速度公开对照仅有实验测点。当前共 ${series.experiment.length} 个测点。`);
  if (key==='v') renderDriverSections(key);
  else if (key!=='u') {
    $('fields').hidden=true;
    fieldNote('');
    $('probe').hidden=true;
  }
}

function renderDriverSections(key) {
  const fields=$('fields');
  fields.hidden=false;
  fields.classList.remove('experiment-centered');
  fields.replaceChildren();
  $('probe').hidden=true;
  if (key==='u') {
    const stations=data.profiles.map(({station,u})=>{
      const profile=u.comparison ?? [];
      const heights=profile.map(point=>point[1]), speeds=profile.map(point=>point[0]);
      return {
        key:station,
        x:station,
        label:`x/H = ${station}`,
        shortLabel:String(station),
        profile,
        points:u.experiment.map(([observed,height])=>({
          coordinate:height,
          observed,
          predicted:interpolate(heights,speeds,height),
        })),
      };
    });
    const heightMax=Math.max(...stations.flatMap(({profile,points})=>[
      ...profile.map(point=>point[1]),
      ...points.map(point=>point.coordinate),
    ]));
    const sections=sectionComparison(fields,{
      stations,
      domain:[-5.5,11.5],
      geometry:[[-5.5,0],[0,0],[0,1],[-5.5,1]],
      heightDomain:[0,heightMax],
      valueDomain:[-.35,1.15],
      valueLabel:'U / Uref ｜ 高度 · y/H',
      formatHeight:value=>`${number(value,2)} H`,
      formatValue:value=>number(value,3),
      heightLabel:'高度',
      differenceFactor:100,
      differenceBase:'Uref',
      model:'CFL3D',
      experiment:'风洞实测',
      defaultStation:Math.max(0,data.profiles.findIndex(({station})=>station===4)),
    });
    const computed=[];
    stations.forEach(station=>{
      for (const [value,height] of station.profile) computed.push({x:station.x,y:height,value});
    });
    const fieldSettings={bounds:[-5.5,11.5,0,9],axis:{x:'x / H',y:'y / H'},aspect:2.05,
      solid:[[-5.5,0],[0,0],[0,1],[-5.5,1]],
      stations:data.profiles.map(({station})=>[station,String(station)]),
      low:-.35,high:1.15};
    const overview=fieldComparisonOverview(fieldSettings,{
      title:'CFL3D · 流向速度二维场',points:computed,radius:1.7,
    },[],'U / Uref','CFL3D 流向速度二维场。',
    {model:'CFL3D',experiment:'风洞实测',context:'风洞测点与截面差值见下方速度剖面。'});
    const stack=document.createElement('div');
    stack.className='comparison-stack';
    stack.append(overview,sections);
    fields.replaceChildren(stack);
    fieldNote('上方保留计算二维场，下方五个截面用于对照风洞测点和截面差值。');
    return;
  }
  const measured=[];
  for (const {station,[key]:series} of data.profiles) {
    for (const [observed,y] of series.experiment) measured.push({x:station,y,observed});
  }
  const bounds=[-5.5,11.5,0,9];
  const settings={bounds,axis:{x:'x / H',y:'y / H'},aspect:2.05,
    solid:[[bounds[0],0],[0,0],[0,1],[bounds[0],1]],
    stations:data.profiles.map(({station})=>[station,String(station)]),
    low:-.12,high:.12};
  renderSectionMaps(settings,null,measured,'V / Uref',
    '当前公开横向速度只有实验测点。',{model:'CFL3D',experiment:'风洞实测'});
}

function fieldComparisonOverview(settings,computed,measured,units,note,details) {
  const disclosure=document.createElement('details');
  disclosure.className='planar-field-overview';
  disclosure.open=fieldOverviewOpen;
  disclosure.addEventListener('toggle',()=>{ fieldOverviewOpen=disclosure.open; });
  const summary=document.createElement('summary');
  summary.textContent='二维场';
  const target=document.createElement('div');
  target.className='experiment-fields planar-field-overview-grid';
  const readout=document.createElement('p');
  readout.className='readout planar-field-readout';
  disclosure.append(summary,target,readout);
  renderSectionMaps(settings,computed,measured,units,note,details,target,text=>{
    readout.hidden=!text;
    readout.textContent=text;
  });
  return disclosure;
}

async function mit() {
  status('已载入 PIV 与 DNS；可以播放 24 个实验相位');
  const count=data.x.length*data.y.length;
  mitFields=(await unpackJson(data.fields)).map(unpack);
  phases=(await unpackJson(data.phases)).map(({u,v,...p})=>({...p,u:unpack(u),v:unpack(v)}));
  if (mitFields.length!==5 || phases.length!==24 ||
      [...mitFields,...phases.flatMap(p=>[p.u,p.v])].some(a=>a.length!==count)) {
    throw new Error('PIV 网格与场数据不匹配');
  }
  mode='mean';
  controls.setQuantities(Object.entries(fieldLabels).slice(0,3),render);
  const selectMode=next=>{
    pause(); mode=next; cursor=0; controls.selectMode(mode);
    $('quantity').options[2].disabled=mode==='phase';
    if (mode==='phase' && quantity()==='p') $('quantity').value='u';
    controls.setPlayback({frameCount:mode==='phase'?phases.length:0,index:cursor,label:'涡脱落相位',
      delay:175,loop:true,onSeek:selectFrame});
    render();
  };
  controls.setModes([['mean','平均尾迹'],['phase','实验相位回放']],selectMode);
  selectMode(mode);
  controls.setRun('运行',()=>runExperimentCase('mit-square'));
}

function interpolate1d(axis, values, point) {
  if (!axis.length || point < axis[0] || point > axis.at(-1)) return NaN;
  const i = axis.findIndex(value=>point<=value);
  if (i===0) return values[0];
  const span=axis[i]-axis[i-1];
  return span ? values[i-1]+(point-axis[i-1])*(values[i]-values[i-1])/span : values[i-1];
}

function macGrid(record) {
  const cells=record.grid.cells.filter(cell=>cell.value_index!==null);
  const xs=cells.map(cell=>(cell.bounds_m[0][0]+cell.bounds_m[1][0])/2);
  const ys=cells.map(cell=>(cell.bounds_m[0][1]+cell.bounds_m[1][1])/2);
  const index=new Map(cells.map((cell,i)=>[cell.value_index,i]));
  const field=record.cell_field;
  return {xs,ys,index,field,
    value(x,y,channel){
      let best, distance=Infinity;
      for (const [i,cx] of xs.entries()) {
        const cy=ys[i];
        const d=(cx-x)**2+(cy-y)**2;
        if (d<distance) {distance=d;best=index.get(cells[i].value_index);}
      }
      return field[best]?.[channel];
    },
  };
}

function experimentCaseSettings(name) {
  if (name==='driver') {
    const D=.0127, U=44, stepD=H=>H*D;
    return {
      steps:4000, stride:200, limit:60, D, U,
      stations:[-4,1,4,6,10],
      bounds:{x:[-5.5*D,stepD(11.5)],y:[0,9*D]},
      geometry:[[-5.5,0],[0,0],[0,1],[-5.5,1]],
      sample(profile,grid,channel) {
        const x=profile.station*D;
        const series=channel===0?profile.u:profile.v;
        return series.experiment.map(([observed,yH])=>({
          coordinate:yH,
          observed,
          predicted:grid.value(x,yH*D,channel),
        }));
      },
      axis:{x:'x / H',y:'y / H'},
    };
  }
  const D=data.diameter_mm/1000, U=data.inlet_m_s;
  return {
    steps:4000, stride:200, limit:60, D, U,
    stations:[1,2,3,4],
    bounds:{x:[-1.25*D,5.55*D],y:[-2.3*D,2.3*D]},
    geometry:[[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]],
    sample(station,grid,channel) {
      return data.y.map((yD,j)=>({
        coordinate:yD,
        observed:mitFields[channel][j*data.x.length+Math.round(interpolate1d(data.x,data.x.map((_,i)=>i),station*D))],
        predicted:grid.value(station*D,yD*D,channel),
      }));
    },
    axis:{x:'x / D',y:'y / D'},
  };
}

async function runExperimentCase(name) {
  if(pending) return;
  pause(); pending=true;
  controls.setRun('运行',()=>{});
  $('run').disabled=true;
  status('正在启动 WebGPU');
  const id=++call;
  let grid;
  const finish=(message,failed=false)=>{
    pending=false;
    controls.setRun('运行',()=>runExperimentCase(name));
    status(message,failed);
    render();
  };
  try {
    const caseUrl=new URL(`./samples/planar-experiments/${name}-case.json`,import.meta.url);
    const reply=await fetch(caseUrl);
    if(!reply.ok) throw new Error(`轻量 CFD 工况加载失败 · HTTP ${reply.status}`);
    const json=await reply.text();
    const settings=experimentCaseSettings(name);
    if (!worker) worker=new Worker(new URL('./planar-worker.js?v=planar-runtime-2',import.meta.url),{type:'module'});
    let last;
    worker.onerror=event=>{
      worker.terminate(); worker=undefined;
      finish(`WebGPU 工作线程失败 · ${event.message || '请检查本地工作台连接'}`,true);
    };
    worker.onmessage=({data:message})=>{
      if(message.id!==id) return;
      if(message.type==='failure') return finish(`求解失败 · ${message.message}`,true);
      if(message.type==='steady-progress'||message.type==='benchmark-sample') {
        status(`实时推进 · 第 ${message.data.step} / ${settings.steps} 步`);
        return;
      }
      if(message.type!=='benchmark-result') return;
      last=message.data;
      const count=last.cell_field.length;
      if(!last.grid?.cells || !last.cell_field.every(row=>row.length===3 && row.every(Number.isFinite)) ||
         last.cell_field.length!==count) return finish('WebGPU 网格或流场无效',true);
      grid=macGrid(last);
      const samples=settings.stations.map(station=>{
        const profile=name==='driver'
          ? data.profiles.find(item=>item.station===station)
          : {station};
        const points=settings.sample(profile,grid,0).filter(point=>Number.isFinite(point.predicted));
        const errors=points.map(point=>point.predicted-point.observed).filter(Number.isFinite);
        const rms=errors.length?Math.sqrt(errors.reduce((sum,error)=>sum+error*error,0)/errors.length):NaN;
        return {station, points, rms:100*rms/settings.U, label:name==='driver'?`x/H = ${station}`:`x/D = ${station}`};
      });
      macResults[name]={...last,samples,settings:{D:settings.D,U:settings.U,axis:settings.axis,
        bounds:settings.bounds,geometry:settings.geometry},runtime:'webgpu'};
      const record={format:'lightweight-cfd-planar-experiment-mac-v1',case:JSON.parse(json),result:macResults[name]};
      void saveWorkbenchRecord({kind:name==='driver'?'driver-mac':'mit-square-mac',
        page:'planar-experiment.html',example:name,
        title:name==='driver'?'Driver 后向台阶 MAC 结果':'MIT 方柱 MAC 结果',
        step:last.step,time:last.time_s,
        blob:new Blob([JSON.stringify(record)],{type:'application/json'})})
        .catch(error=>{$('status').title='本地存档失败 · '+error.message;});
      finish(`已完成 · ${samples.filter(s=>s.points.length).length} 个截面可与实验对照`);
    };
    worker.postMessage({id,action:'benchmark-startup',json,
      steps:settings.steps,sampleStride:settings.stride});
  } catch(error) {
    finish(String(error),true);
  }
}

function renderMacSamples(name,key) {
  const result=macResults[name];
  if(!result) return;
  const settings=result.settings;
  const channel=key==='v'?1:0;
  const raw=result.samples.map(sample=>{
    const profile=name==='driver'?data.profiles.find(item=>item.station===sample.station):{station:sample.station};
    return settings.sample(profile,macGrid(result),channel);
  });
  const stations=result.samples.map(sample=>({
    key:sample.station,
    x:sample.station,
    label:sample.label,
    shortLabel:String(sample.station),
    profile:sample.points.map(point=>[point.predicted/settings.U,point.coordinate]),
    points:sample.points.map(point=>({coordinate:point.coordinate,observed:point.observed/settings.U,predicted:point.predicted/settings.U})),
  })).map((station,i)=>({...station,points:raw[i].filter(point=>Number.isFinite(point.predicted))
    .map(point=>({...point,observed:point.observed/settings.U,predicted:point.predicted/settings.U}))}))
    .filter(station=>station.points.length);
  if(!stations.length) return;
  const profiles=$('profiles');
  profiles.hidden=false;
  profiles.replaceChildren();
  const computed=stations.flatMap(station=>station.profile.map(([value,y])=>({x:station.x,y,value})));
  const measured=stations.flatMap(station=>station.points.map(point=>({x:station.x,y:point.coordinate,observed:point.observed})));
  const stack=document.createElement('div');
  stack.className='comparison-stack';
  const overview=fieldComparisonOverview({...settings.bounds,axis:settings.axis,aspect:2.05,
    solid:settings.geometry,stations:stations.map(station=>[station.x,station.shortLabel]),
    low:-.5,high:1.4},{
    title:'自研 MAC · 流向速度二维场',points:computed,radius:1.7,
  },measured,'U / '+settings.U+' ｜ '+settings.axis.y,'MAC 与实验测点按同一物理坐标显示。',
    {model:'MAC',experiment:'风洞实测',context:'本场来自当前案例的 WebGPU 运行。'});
  const sections=sectionComparison(stack,{
    stations,
    domain:[settings.bounds.x[0]/settings.D,settings.bounds.x[1]/settings.D],
    geometry:settings.geometry,
    heightDomain:[settings.bounds.y[0]/settings.D,settings.bounds.y[1]/settings.D],
    valueDomain:[-.5,1.4],
    valueLabel:`${key.toUpperCase()} / ${settings.U} ｜ ${settings.axis.y}`,
    formatHeight:value=>`${number(value,2)} H`,
    formatValue:value=>number(value,3),
    heightLabel:'高度',
    differenceFactor:100,
    differenceBase:'U',
    model:'MAC',
    experiment:'实测',
    defaultStation:0,
  });
  stack.append(overview,sections);
  $('fields').replaceChildren(stack);
  fieldNote(`上方是自研 MAC 二维场，下面是同坐标速度剖面和差值。${result.samples.map(s=>
    `${s.label} RMSE ${number(s.rms,2)}% U`).join(' · ')}`);
}

function renderMit() {
  const fields=$('fields'), profiles=$('profiles'), key=quantity(), phase=mode==='phase' ? phases[cursor] : null;
  const mac=macResults['mit-square'];
  if (mac && mode==='mean' && (key==='u'||key==='v')) {
    renderMacSamples('mit-square',key);
    return;
  }
  fields.classList.toggle('experiment-centered', Boolean(phase) || key==='p');
  const channel=key==='u'?0:1;
  const experimental=phase ? phase[key] : key==='p'?null:mitFields[channel];
  const dns=phase ? null : key==='p'?mitFields[4]:mitFields[channel+2];
  const diff=experimental&&dns ? Float32Array.from(experimental,(a,i)=>dns[i]-a) : null;
  const [low,high] = key==='u'?[-.5,1.4]:key==='v'?[-.5,.5]:[-.7,.3];
  const solid=[[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]];
  fields.hidden=false; fields.replaceChildren();
  profiles.replaceChildren();
  const settings={x:data.x,y:data.y,axis:{x:'x / D',y:'y / D'},low,high,solid,probe:(i,x,y)=>{
    $('probe').hidden=false;
    $('probe').textContent=`x/D ${number(x)} · y/D ${number(y)} · PIV ${number(experimental?.[i])} · DNS ${number(dns?.[i])} · 差 ${number(diff?.[i])}`;
  }};
  if (dns) field(fields,key==='p'?'nekRS DNS · 计算压力':'nekRS DNS · 平均速度',{...settings,values:dns});
  if (experimental) field(fields,phase?'PIV 实测 · 相位平均':'PIV 实测 · 时间平均',{...settings,values:experimental});
  if (diff) field(fields,'逐点差值 · DNS − PIV',{...settings,values:diff,low:-.35,high:.35});
  if (experimental&&dns&&!phase) renderMitSections(key,experimental,dns);
  else profiles.hidden=true;
  const unit=key==='p'?'ρU∞²':'U∞';
  const label=`${fieldLabels[key]} / ${unit} · 色标 ${low} / 0 / ${high}`;
  fieldNote(label+(diff?' · 差值色标 ±0.35 · 灰色为柱体，深色背景含无效测点。':' · 灰色为柱体，深色背景含无效点。')+
    (experimental&&dns&&!phase?' 下方四个截面从同一 PIV/DNS 网格在 x/D = 1、2、3、4 采样。':''));
  controls.setTime(phase?`${number(phase.degrees)}° · ${phase.count} 帧参与平均`:'');
  $('probe').hidden=true;
  const m=data.metrics;
  const values=[['实测来流 / 边长',`${data.inlet_m_s} m/s / ${data.diameter_mm} mm`],['实测涡脱落 St',number(data.strouhal)],
    ['PIV 平均使用的帧数',data.piv_frames_used]];
  if (diff) comparison('水槽实测 vs nekRS DNS',[],[
    ['U / V RMSE（以 U∞ 归一化）',m.rmse_velocity_pct.map(v=>number(v)+'%').join(' / ')],
      ['平均回流区域重叠',`${number(100*m.reverse_iou)}%`],
    ['PIV / DNS 回流点',`${m.piv_reverse_count} / ${m.dns_reverse_count}`]],
    `DNS 的平均回流区比实测大。统计使用 ${m.sample_count.toLocaleString('zh-CN')} 个共同有效点；自研 MAC 的同工况对照待完成。`);
  else if (phase) comparison('PIV 相位平均速度',[],[], '播放的是实验相位平均场。切回「平均尾迹」可查看同坐标的实测与 DNS 差值。');
  else comparison('nekRS DNS 平均压力',[],[], '当前公开 PIV 提供速度测量。表压图仅显示 DNS 计算值。');
  metrics(values);
}

function renderMitSections(key,experimental,dns) {
  const profiles=$('profiles');
  const stationValues=[1,2,3,4];
  const stations=stationValues.map(station=>{
    const profile=[], points=[];
    data.y.forEach((height,j)=>{
      const rowStart=j*data.x.length;
      const piv=interpolate(data.x,data.x.map((_,i)=>experimental[rowStart+i]),station);
      const computed=interpolate(data.x,data.x.map((_,i)=>dns[rowStart+i]),station);
      if (Number.isFinite(computed)) profile.push([computed,height]);
      if (Number.isFinite(piv)&&Number.isFinite(computed)) {
        points.push({coordinate:height,observed:piv,predicted:computed});
      }
    });
    return {
      key:station,
      x:station,
      label:`x/D = ${station}`,
      shortLabel:String(station),
      profile,
      points,
    };
  }).filter(station=>station.points.length);
  profiles.hidden=!stations.length;
  if (!stations.length) return;
  sectionComparison(profiles,{
    stations,
    domain:[data.x[0],data.x.at(-1)],
    geometry:[[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]],
    locatorHeightDomain:[data.y.at(-1),data.y[0]],
    heightDomain:[data.y.at(-1),data.y[0]],
    valueDomain:key==='u'?[-.5,1.4]:[-.5,.5],
    valueLabel:key==='u'?'U/U∞ ｜ 横向位置 · y/D':'V/U∞ ｜ 横向位置 · y/D',
    formatHeight:value=>`${number(value,2)} D`,
    formatValue:value=>number(value,3),
    heightLabel:'横向位置',
    differenceFactor:100,
    differenceBase:'U∞',
    model:'nekRS DNS',
    experiment:'PIV 实测',
    defaultStation:1,
  });
}

const stepHeight=.0049;
function macValue(frame,i,j,channel) {
  if (i<0 || j<0 || i>=armalyX.length || j>=armalyY.length) return NaN;
  const index=data.layout[j*armalyX.length+i];
  return index===null ? NaN : frame.field[3*index+channel];
}

function interpolate(axis,values,point) {
  if (!axis.length) return NaN;
  if (point<axis[0] || point>axis.at(-1)) return NaN;
  const i=axis.findIndex(value=>point<=value);
  if (i===0) return values[0];
  const f=(point-axis[i-1])/(axis[i]-axis[i-1]);
  return values[i-1]+f*(values[i]-values[i-1]);
}

function renderSectionMaps(settings,computed,measured,units,note,details,target=$('fields'),setNote=fieldNote) {
  const {model,experiment,context}=details;
  target.hidden=false;
  target.classList.toggle('experiment-centered', !computed && measured.length>0);
  target.replaceChildren();
  $('probe').hidden=true;
  const pointDetails=point=>{
    const title=`${settings.axis.x} = ${number(point.x)} · ${settings.axis.y} = ${number(point.y)}`;
    const value=v=>Number.isFinite(v) ? `${number(v)} ${units}` : '—';
    const diff=point.predicted-point.observed;
    const rows=[[experiment,value(point.observed)],[model,value(point.predicted)],
      [`差值 · ${model} − 实测`,Number.isFinite(diff) ? `${signed(diff)} ${units}` : '—']];
    const missing=!Number.isFinite(point.observed) ? '此处无实测配对' :
      !Number.isFinite(point.predicted) ? '此处无计算配对' : '';
    return {title,rows,note:missing || context};
  };
  const pointProbe=point=>{
    const readout=$('probe');
    readout.hidden=!point;
    if (!point) return;
    const {title,rows,note}=pointDetails(point);
    readout.textContent=[title,...rows.map(([label,value])=>label+' '+value),note].filter(Boolean).join(' · ');
  };
  const pointInteraction={pointDetails,pointProbe};
  if (computed) field(target,computed.title,{...settings,...computed,...(computed.points ? pointInteraction : {})});
  if (measured.length) field(target,'实验 · 二维测点分布',{
    ...settings,points:measured.map(point=>({...point,value:point.observed})),...pointInteraction,
  });
  const difference=measured.filter(point=>Number.isFinite(point.predicted))
    .map(point=>({...point,value:point.predicted-point.observed}));
  const max=Math.max(.01,...difference.map(point=>Math.abs(point.value)));
  if (difference.length) field(target,`逐点差值 · 计算 − 实测（${difference.length} 点）`,{
    ...settings,points:difference,low:-max,high:max,...pointInteraction,
  });
  const scale=`色标 ${number(settings.low)} / 0 / ${number(settings.high)} · ${units}`;
  const error=difference.length?` · 差值色标 ±${number(max,3)}`:'';
  const inspect=measured.length ? '悬停或点按测点查看读数。' : '';
  setNote(`${scale}${error}。蓝色为负，暖色为正。${note}${inspect}`);
}

function profile(frame,station) {
  const x=station*stepHeight;
  return armalyY.map((y,j)=>[interpolate(armalyX,armalyX.map((_,i)=>macValue(frame,i,j,0)),x),y*1000])
    .filter(([u])=>Number.isFinite(u));
}

function reattachment(frame) {
  const roots=[];
  for (let j=0;j<3;j++) {
    for (let i=1;i<armalyX.length-1;i++) {
      if (armalyX[i-1]<=0) continue;
      const [a,b,c]=[-1,0,1].map(di=>macValue(frame,i+di,j,0));
      if (a<0 && b>=0 && c>=0) {
        roots.push([armalyY[j],armalyX[i-1]-a*(armalyX[i]-armalyX[i-1])/(b-a)]);
        break;
      }
    }
  }
  if (roots.length!==3) return NaN;
  const meanY=roots.reduce((sum,r)=>sum+r[0],0)/roots.length;
  const meanX=roots.reduce((sum,r)=>sum+r[1],0)/roots.length;
  const slope=roots.reduce((sum,[y,x])=>sum+(y-meanY)*(x-meanX),0)/roots.reduce((sum,[y])=>sum+(y-meanY)**2,0);
  return (meanX-slope*meanY)/stepHeight;
}

async function armaly() {
  const unpackFrame=frame=>({...frame,field:unpack(frame.field)});
  startup=(await unpackJson(data.startup)).map(unpackFrame);
  steady=unpackFrame(data.steady);
  armalyCount=data.layout.filter(i=>i!==null).length;
  [armalyX,armalyY]=data.axes.map(center);
  if (data.layout.length!==armalyX.length*armalyY.length ||
      startup.length!==1+data.startup_steps/data.stride_steps ||
      startup.some((f,i)=>f.step!==i*data.stride_steps || f.field.length!==armalyCount*3) ||
      steady.field.length!==armalyCount*3) throw new Error('Armaly 存档帧与网格不匹配');
  mode='steady';
  const savedId=new URLSearchParams(location.search).get('result');
  if (savedId) {
    const saved=await readWorkbenchRecord(savedId);
    if (saved?.kind!=='armaly') throw Error('此浏览器找不到该台阶流场');
    const record=JSON.parse(await saved.blob.text());
    if (!record.frames?.length || record.frames.some(frame=>frame.field?.length!==3*armalyCount))
      throw Error('保存的场与台阶网格不匹配');
    if (record.mode==='startup') startup=record.frames;
    else steady=record.frames.at(-1);
    mode=record.mode;
  }
  cursor=startup.length-1;
  $('profiles').classList.add('armaly-profiles');
  controls.setQuantities(Object.entries(fieldLabels).slice(0,3),render);
  controls.setRun('运行',runArmaly);
  controls.setModes([['startup','非稳态'],['steady','稳态']],next=>{
    pause(); mode=next; cursor=startup.length-1; armalyControls(); render();
  });
  armalyControls();
}

function armalyControls() {
  controls.selectMode(mode,pending);
  const transient=mode==='startup';
  syncArmalyPlayback();
  $('run').disabled=pending;
  $('run').textContent='运行';
  if (!pending) {
    if (transient) status(startup.length>1?`已有 ${startup.length} 帧非稳态结果，可直接播放`:'当前只有 1 帧非稳态结果');
    else status(steady.steady?.status==='settled'?'稳态监控通过 · 对照实测剖面':'稳态未通过 · 显示最后接受场',steady.steady?.status!=='settled');
  }
}

function syncArmalyPlayback() {
  controls.setPlayback({frameCount:mode==='startup'?startup.length:0,index:cursor,disabled:pending,
    delay:140,onSeek:selectFrame});
}

function renderArmaly() {
  const live=mode==='startup', current=live?startup[cursor]:steady;
  const settled=!live&&current.steady?.status==='settled';
  const key=quantity(), channel=['u','v','p'].indexOf(key);
  const x=armalyX.map(x=>x/stepHeight);
  const y=armalyY.map(y=>y/stepHeight);
  const values=new Float32Array(x.length*y.length);
  for(let j=0;j<y.length;j++) for(let i=0;i<x.length;i++) values[j*x.length+i]=macValue(current,i,j,channel);
  let [low,high]=key==='u'?[-.2,.9]:key==='v'?[-.13,.13]:[-.3,.3];
  if (key==='p') for (const v of values) if(Number.isFinite(v)) {low=Math.min(v,low); high=Math.max(v,high);}
  const units=key==='p'?'Pa':'m/s';
  const profiles=$('profiles'); profiles.hidden=false; profiles.replaceChildren();
  const profileStations=[];
  const valuesForMetrics=[];
  const stationNames=['① 台阶处','② 回流区','③ 下游恢复'];
  let minReverse;
  data.profiles.forEach((p,index)=>{
    const line=profile(current,p.station);
    const height=line.map(p=>p[1]), speed=line.map(p=>p[0]);
    const points=p.u.experiment.map(([observed,y])=>({observed,y,predicted:interpolate(height,speed,y)}));
    const paired=points.filter(point=>Number.isFinite(point.predicted));
    profileStations.push({
      key:p.station,
      x:p.station,
      label:`${stationNames[index]} · x/S = ${p.station}`,
      shortLabel:`x/S ${p.station}`,
      profile:line,
      points:points.map(point=>({coordinate:point.y,...point})),
    });
    if (index===1) minReverse=paired.reduce((min,p)=>!min||p.observed<min.observed?p:min,undefined);
  });
  const bounds=[-1.8,14,0,data.axes[1].at(-1)/stepHeight];
  const settings={bounds,axis:{x:'x / S',y:'y / S'},aspect:1.82,low,high,
    solid:[[bounds[0],0],[0,0],[0,1],[bounds[0],1]],
    stations:data.profiles.map(({station},i)=>[station,`${['①','②','③'][i]} ${station}`])};
  if (key==='u') {
    profiles.hidden=true;
    $('fields').hidden=false;
    $('fields').classList.remove('experiment-centered');
    $('fields').replaceChildren();
    $('probe').hidden=true;
    const sections=sectionComparison($('fields'),{
      stations:profileStations,
      domain:[bounds[0],bounds[1]],
      geometry:settings.solid,
      heightDomain:[0,data.axes[1].at(-1)*1000],
      valueDomain:[-.2,.95],
      valueLabel:'U · m/s ｜ 高度 · mm',
      formatHeight:value=>`${number(value,2)} mm`,
      formatValue:value=>`${number(value,3)} m/s`,
      heightLabel:'距下壁',
      differenceFactor:100/data.case.boundary_conditions.inlet_speed_m_s,
      differenceBase:'U入口',
      model:'MAC',
      experiment:'LDV 实测',
      defaultStation:1,
    });
    const overview=fieldComparisonOverview(settings,{
      title:'自研 MAC · 流向速度二维场',
      values,x,y,
      edges:data.axes.map(axis=>axis.map(value=>value/stepHeight)),
      probe:(i,x,y)=>{
        $('probe').hidden=false;
        $('probe').textContent=`x/S ${number(x)} · y/S ${number(y)} · ${number(values[i])} ${units}`;
      },
    },[],units,'MAC 流向速度二维场。',
    {model:'MAC',experiment:'LDV 实测',context:live?'瞬时计算场':
      settled?'':'稳态未通过 · 最后接受场'});
    const stack=document.createElement('div');
    stack.className='comparison-stack';
    stack.append(overview,sections);
    $('fields').replaceChildren(stack);
    fieldNote(`上方保留计算二维场，下方三个截面用于对照 LDV 测点和截面差值。${live?'播放时读数随当前帧更新。':'悬停截面图会标出相同高度。'}`);
  } else {
    profiles.hidden=true;
    renderSectionMaps(settings,{title:`自研 MAC · ${fieldLabels[key]}`,values,x,y,
      edges:data.axes.map(axis=>axis.map(value=>value/stepHeight)),
      probe:(i,x,y)=>{$('probe').hidden=false; $('probe').textContent=`x/S ${number(x)} · y/S ${number(y)} · ${number(values[i])} ${units}`;}},
      [],units,'Armaly 的二维实验测点对应流向速度 U。',
      {model:'MAC',experiment:'LDV 实测',context:live ? '瞬时计算场与实验均值' : settled ? '' : '稳态未通过 · 最后接受场'});
  }
  const xR=reattachment(current);
  const measured=data.reattachment.experiment;
  const hasRoot=Number.isFinite(xR);
  const context=live?'实测为时间平均值，非稳态帧的差值用于观察回流建立过程。':
    settled?'计算达到稳态停止条件。误差按相同截面、相同高度的共同点统计。':
      '稳态未通过。曲线和误差来自最后接受的计算场，只用于诊断。';
  const results=[
    ['实验再附着',`约 ${measured} S`],
    ['MAC 再附着',hasRoot?`${number(xR)} S`:'尚未识别'],
    ['再附着差 · MAC − 实验',hasRoot?`${signed(xR-measured,3)} S（${signed(100*(xR/measured-1),3)}%）`:'—'],
  ];
  if (minReverse) results.push([`② 高度 ${number(minReverse.y)} mm · 实测 / MAC`,
    `${number(minReverse.observed)} / ${number(minReverse.predicted)} m/s`]);
  comparison('实验测速 vs 自研 MAC',[['实验测速点','legend-measured'],['MAC 速度曲线','legend-computed']],
    results,context,!settled);
  if (!live && current.steady?.windows.length) {
    const end=current.steady.windows.at(-1);
    valuesForMetrics.push(['末窗表压变化 / 门槛',
      `${number(end.maximum_change[1])} / ${number(end.allowed_change[1])} Pa`]);
  }
  metrics([['峰值散度 / 门槛',`${number(current.peak.max_abs_divergence_s_inv,5)} / ${number(current.divergence_tolerance_s_inv)} s⁻¹`],
    [current.runtime==='webgpu'?'WebGPU 已接受场':'原生墙钟 / 网格',
      current.runtime==='webgpu'?`${armalyX.length} × ${armalyY.length}`:
        `${number(data.timing[mode].wall_s)} s / ${armalyX.length} × ${armalyY.length}`],
    ...valuesForMetrics]);
  const source=pending&&live?'WebGPU 实时':current.runtime==='webgpu'?'WebGPU':'原生存档';
  controls.setTime(`${source} · ${number(current.time_s)} s · 第 ${current.step} 步`);
}

function runArmaly() {
  if(pending) return;
  pause(); pending=true; armalyControls();
  status('正在启动 WebGPU');
  const runningMode=mode, id=++call, frames=[];
  let terminal;
  const finish=(message,failed)=>{
    pending=false; armalyControls(); status(message,failed); render();
    const retained=terminal ? [terminal] : frames;
    if (!retained.length) return;
    const last=retained.at(-1);
    const record={mode:runningMode,frames:retained.map(frame=>({...frame,field:Array.from(frame.field)}))};
    void saveWorkbenchRecord({kind:'armaly',page:'planar-experiment.html',example:'armaly',failed,
      title:runningMode==='steady'?'Armaly 稳态场':'Armaly 非稳态回放',step:last.step,time:last.time_s,
      blob:new Blob([JSON.stringify(record)],{type:'application/json'})})
      .catch(error=>{$('status').title='本地存档失败 · '+error.message;});
  };
  try {
    if (!worker) worker=new Worker(new URL('./planar-worker.js?v=planar-runtime-2',import.meta.url),{type:'module'});
  } catch (error) {
    finish(`无法启动 WebGPU 工作线程 · ${error.message}`,true);
    return;
  }
  worker.onerror=event=>{
    worker.terminate();
    worker=undefined;
    const detail=event.message || '请检查本地工作台连接，再点击运行重试';
    finish(`WebGPU 工作线程失败 · ${detail}`,true);
  };
  worker.onmessage=({data:message})=>{
    if (message.id!==id) return;
    const frame=message.data;
    if (message.type==='failure') return finish(`求解失败 · ${message.message}`,true);
    if (message.type==='steady-progress') {
      status(`稳态监控 · 第 ${frame.step} 步 · 连续通过 ${frame.passing_streak} 窗`);
      return;
    }
    if (frame.field.length!==3*armalyCount || !frame.field.every(Number.isFinite) ||
        (frame.layout&&(frame.layout.length!==data.layout.length||frame.layout.some((v,i)=>v!==data.layout[i])))) {
      worker.terminate(); worker=undefined; return finish('WebGPU 网格或流场与案例不一致',true);
    }
    frame.runtime='webgpu';
    if (runningMode==='startup') {
      frames.push(frame); startup=frames; cursor=frames.length-1;
      syncArmalyPlayback();
      status(`实时推进 · 第 ${frame.step} / ${data.startup_steps} 步`);
      render();
    }
    if (message.type!=='benchmark-result') return;
    if (runningMode==='steady') steady=terminal=frame;
    const failed=runningMode==='steady'&&frame.steady?.status!=='settled';
    finish(failed?'稳态未通过 · 保留最后接受场':runningMode==='steady'?'稳态监控通过 · 对照实测剖面':`已完成 · 可回放 ${frames.length} 帧`,failed);
  };
  worker.postMessage({id,action:`benchmark-${runningMode}`,json:JSON.stringify(data.case),
    steps:data.startup_steps,sampleStride:data.stride_steps,settings:data.policy});
}

try {
  if (!meta) throw new Error('未知实验案例，请从项目库打开');
  document.title=$('title').textContent=meta.title;
  $('setup').textContent=meta.setup; $('scope').textContent=meta.scope;
  $('sources').replaceChildren(...meta.sources.map(([label,href])=>{
    const a=document.createElement('a'); a.textContent=label; a.href=href; a.target='_blank'; a.rel='noopener noreferrer'; return a;
  }));
  const url=new URL(`./samples/planar-experiments/${name}.json`,import.meta.url);
  const reply=await fetch(url);
  if(!reply.ok) throw new Error(`实验数据加载失败 · HTTP ${reply.status}`);
  data=await reply.json();
  const kind=name==='mit-square'?'square':name;
  if(data.format!==1 || data.kind!==kind) throw new Error('实验数据格式不匹配');
  $('download').hidden=false; $('download').href=url;
  $('experiment').hidden=false;
  if(name==='armaly') {render=renderArmaly; await armaly();}
  else if(name==='driver') {render=renderDriver; driver();}
  else {render=renderMit; await mit();}
  render();
  document.addEventListener('cfd:comparison-changed',()=>render());
  let width=$('experiment').clientWidth;
  new ResizeObserver(()=>{
    const next=$('experiment').clientWidth;
    if(next!==width) {width=next; render();}
  }).observe($('experiment'));
} catch(error) {
  $('experiment').hidden=true; status(String(error),true);
}
