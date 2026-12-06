import {readThermalForm,showThermalForm} from './thermal.js';
export const defaultCase = {
  version: 1, cell_size_m: 0.01, time_step_s: 0.0025, max_fractional_volume_imbalance_per_step: 0.0002,
  geometry: {type: 'block', x_min_m: 0.22, x_max_m: 0.30, y_min_m: 0.17, y_max_m: 0.25},
  density_kg_m3: 1, kinematic_viscosity_m2_s: 0.0008, inlet_speed_m_s: 1,
  wall: 'slip', inlet: 'uniform', outlet_pressure_pa: 0, span: 'plane', pressure: 'learned',
};

const el = id => document.getElementById(id);
let voxelDraft,initialFlowDraft,wakePulseDraft;
const keys = ['x_min_m', 'x_max_m', 'y_min_m', 'y_max_m'];
function referenceBlock(dx) {
  return {type: 'block', x_min_m: 22*dx, x_max_m: 30*dx, y_min_m: 17*dx, y_max_m: 25*dx};
}
export function isDefaultBlock(geometry, dx) {
  const ref = referenceBlock(dx);
  return geometry.type === 'block' && keys.every(key => Math.abs(geometry[key] - ref[key]) < dx*0.0001);
}
export function showDomainSize() {
  const dx=el('dx').valueAsNumber;
  el('domain-size').textContent=dx>0 ? '计算域 '+Number((96*dx).toPrecision(6))+' × '+Number((40*dx).toPrecision(6))+' × '+Number((8*dx).toPrecision(6))+' m（x、y、z）' : '';
}

export function showGeometryInputs() {
  const geometry = el('geometry').value;
  el('block-coordinates').hidden = geometry !== 'block';
  el('polygon-coordinates').hidden = geometry !== 'polygon';
  el('stl-editor').hidden = geometry !== 'voxel_body';
  el('stl-file').disabled = !el('stl-units').value;
}

export function setVoxelDraft(geometry,source,name='',placement=source?.translation_m?.some(v=>v!==0)?'center':'original'){
  voxelDraft=geometry?{geometry,source,placement}:null;
  if(!geometry){el('stl-info').textContent='请选择 STL 文件。';return;}
  if(source){
    const units=el('stl-units');
    let option=[...units.options].find(o=>o.value&&Math.fround(Number(o.value))===Math.fround(source.scale_to_m));
    if(!option){option=new Option('每单位 '+source.scale_to_m+' m',String(source.scale_to_m));units.add(option);}
    units.value=option.value;
    el('stl-placement').value=placement;
    const bounds=source.bounds_m.map(row=>'('+row.map(value=>Number(value.toPrecision(5))).join(', ')+')').join(' 至 ');
    el('stl-info').textContent=(name?name+' · ':'')+source.triangle_count+' 个三角面 · 包围盒 '+bounds+' m · '+source.source_fnv1a64+
      (source.translation_m?.some(v=>v!==0)?' · 平移 ('+source.translation_m.map(v=>Number(v.toPrecision(5))).join(', ')+') m':'');
  }else{
    const n=geometry.solid_runs.reduce((total,run)=>total+run[1],0);
    el('stl-info').textContent='已从工况载入 '+n+' 个固体格。';
  }
}

export function showInletInputs(){
  const ports=el('inlet-profile').value==='pressure';
  el('inlet-pressure-label').hidden=!ports;
  el('inlet-pressure').disabled=!ports;el('inlet-pressure').required=ports;
  el('draft-speed-label').hidden=ports;el('draft-speed').disabled=ports;
  el('thermal-rest').disabled=ports;el('thermal-rest').closest('label').hidden=ports;
}

export function showCaseForm(config) {
  initialFlowDraft=config.initial_flow;wakePulseDraft=config.wake_pulse;
  el('keep-initial-row').hidden=!initialFlowDraft&&!wakePulseDraft;el('keep-initial').checked=Boolean(initialFlowDraft||wakePulseDraft);
  showThermalForm(config.thermal,config.geometry.type);
  el('thermal-rest').checked=Boolean(config.thermal)&&config.inlet!=='pressure'&&config.inlet_speed_m_s===0;
  el('rest-preset').disabled=!config.thermal;
  setVoxelDraft(config.geometry.type==='voxel_body'?config.geometry:null,config.source_mesh);
  el('dx').value=config.cell_size_m;el('dt').value=config.time_step_s;
  el('imbalance-limit').value=config.max_fractional_volume_imbalance_per_step??defaultCase.max_fractional_volume_imbalance_per_step;
  showDomainSize();
  el('geometry').value = isDefaultBlock(config.geometry,config.cell_size_m) ? 'square' : config.geometry.type;
  keys.forEach(key => { el(key).value = config.geometry[key] ?? defaultCase.geometry[key]; });
  if (config.geometry.type === 'polygon') el('vertices').value = JSON.stringify(config.geometry.vertices_m);
  el('density').value = config.density_kg_m3;
  el('viscosity').value = config.kinematic_viscosity_m2_s;
  el('wall').value = config.wall;
  el('wall-flux').value = config.wall_flux ?? 'linear';
  el('inlet-profile').value = config.inlet;
  el('inlet-pressure').value=config.inlet_pressure_pa??(config.outlet_pressure_pa+.18);
  el('draft-speed').value=config.inlet==='pressure'?defaultCase.inlet_speed_m_s:config.inlet_speed_m_s;
  showInletInputs();
  el('outlet').value = config.outlet_pressure_pa;
  el('span').value = config.span;
  el('mode').value = config.pressure;
  el('speed').value=config.inlet_speed_m_s;
  showGeometryInputs();
}

export function readCaseForm() {
  const type = el('geometry').value;
  let geometry = {type};
  if (type === 'square') geometry = referenceBlock(el('dx').valueAsNumber);
  if (type === 'block') {
    for (const key of keys) geometry[key] = el(key).valueAsNumber;
  }
  if (type === 'polygon') {
    try { geometry.vertices_m = JSON.parse(el('vertices').value); }
    catch { throw new Error('多边形顶点需要二维坐标数组，例如 [[0.22,0.17],[0.31,0.20],[0.22,0.25]]'); }
  }
  if(type==='voxel_body'){
    if(!voxelDraft)throw new Error('请先选择 STL 并生成三维体素。');
    if(voxelDraft.source&&Math.fround(Number(el('stl-units').value))!==Math.fround(voxelDraft.source.scale_to_m)){
      throw new Error('长度单位已变更，请重新选择 STL。');
    }
    if(voxelDraft.source&&el('stl-placement').value!==voxelDraft.placement){
      throw new Error('摆放方式已变更，请重新选择 STL。');
    }
    geometry=voxelDraft.geometry;
  }
  const pressure = el('mode').value;
  const thermal = readThermalForm();
  const ports=el('inlet-profile').value==='pressure';
  return {
    version: 1, ...(wakePulseDraft&&el('keep-initial').checked?{wake_pulse:wakePulseDraft}:{}), ...(initialFlowDraft&&el('keep-initial').checked?{initial_flow:initialFlowDraft}:{}), ...(thermal?{thermal}:{}), ...(type==='voxel_body'&&voxelDraft.source?{source_mesh:voxelDraft.source}:{}), cell_size_m: el('dx').valueAsNumber, time_step_s: el('dt').valueAsNumber,
    max_fractional_volume_imbalance_per_step:el('imbalance-limit').valueAsNumber, geometry, density_kg_m3: el('density').valueAsNumber,
    kinematic_viscosity_m2_s: el('viscosity').valueAsNumber, inlet_speed_m_s: ports||thermal&&el('thermal-rest').checked?0:el('draft-speed').valueAsNumber,
    ...(ports?{inlet_pressure_pa:el('inlet-pressure').valueAsNumber}:{}),
    ...(el('wall-flux').value === 'quadratic' ? {wall_flux: 'quadratic'} : {}),
    wall: el('wall').value, inlet: el('inlet-profile').value, outlet_pressure_pa: el('outlet').valueAsNumber,
    span: type==='voxel_body'?'full':el('span').value, pressure: pressure === 'rbf' && (ports||!isDefaultBlock(geometry,el('dx').valueAsNumber)) ? 'learned' : pressure,
  };
}

export function downloadFile(filename, parts, type = 'application/json') {
  const href = URL.createObjectURL(new Blob(parts, {type}));
  const link = document.createElement('a');
  link.href = href; link.download = filename; link.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}

export {downloadFile as downloadJson};
