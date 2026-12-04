const el=id=>document.getElementById(id);
const properties=[
  ['initial_temperature_k','流体初温 (K)',300],
  ['inlet_temperature_k','入口温度 (K)',300],
  ['fluid_cp_j_kg_k','流体比热 (J/kg/K)',1000],
  ['fluid_conductivity_w_m_k','流体导热系数 (W/m/K)',0.026],
  ['solid_initial_temperature_k','固体初温 (K)，留空与流体相同',null],
  ['solid_density_kg_m3','固体密度 (kg/m³)',1000],
  ['solid_cp_j_kg_k','固体比热 (J/kg/K)',500],
  ['solid_conductivity_w_m_k','固体导热系数 (W/m/K)',8],
  ['solid_heat_source_w_m3','固体体积热源 (W/m³)',1e7],
  ['lower_wall_temperature_k','下壁温度 (K)，留空绝热',null],
  ['upper_wall_temperature_k','上壁温度 (K)，留空绝热',null],
];

export const thermalColumns=[
  'temperature_min_k','temperature_max_k','outlet_bulk_temperature_k',
  'solid_source_w_per_m','boundary_conduction_in_w_per_m','advection_net_out_w_per_m',
  'storage_rate_w_per_m','balance_error_w_per_m','solid_to_fluid_w_per_m','solid_storage_rate_w_per_m'
];
export function columnsFor(config){
  return config.thermal?.melting?[...thermalColumns,'liquid_fraction_mean','latent_storage_rate_w_per_m']:thermalColumns;
}
export function createThermalForm(){
  const fields=el('thermal-inputs');
  for(const [key,title,initial] of properties){
    const label=document.createElement('label'),input=document.createElement('input');
    label.textContent=title;input.type='number';input.step='any';input.id=key;
    input.required=initial!==null;input.value=initial??'';
    label.append(input);fields.append(label);
  }
  el('thermal-enabled').onchange=()=>showThermalInputs();
  el('buoyancy-enabled').onchange=showThermalInputs;
  el('melting-enabled').onchange=showThermalInputs;
  showThermalInputs();
}
function showThermalInputs(){
  const enabled=el('thermal-enabled').checked;
  const fields=el('thermal-inputs');fields.hidden=!enabled;
  for(const input of fields.querySelectorAll('input,select'))input.disabled=!enabled;
  el('buoyancy-options').hidden=!enabled;
  const melting=enabled&&el('melting-enabled').checked;
  el('melting-inputs').hidden=!melting;
  for(const input of el('melting-inputs').querySelectorAll('input'))input.disabled=!melting;
  const buoyant=enabled&&el('buoyancy-enabled').checked;
  el('buoyancy-inputs').hidden=!buoyant;
  for(const input of el('buoyancy-inputs').querySelectorAll('input'))input.disabled=!buoyant;
}
export function showThermalForm(config,geometry){
  el('thermal-enabled').checked=Boolean(config);
  el('thermal-scheme').value=config?(config.advection_scheme??'upwind'):'muscl_minmod';
  const melting=config?.melting;
  el('melting-enabled').checked=Boolean(melting);
  el('solidus').value=melting?.solidus_k??301;
  el('liquidus').value=melting?.liquidus_k??303;
  el('latent-heat').value=melting?.latent_heat_j_kg??10000;
  const b=config?.buoyancy;
  el('buoyancy-enabled').checked=Boolean(b);
  el('expansion').value=b?.expansion_per_k??.001;
  el('buoyancy-reference').value=b?.reference_temperature_k??config?.initial_temperature_k??300;
  const g=b?.gravity_m_s2??[0,-9.81,0];
  ['gravity-x','gravity-y','gravity-z'].forEach((id,i)=>{el(id).value=g[i];});
  for(const [key,,initial] of properties){
    const fallback=geometry==='empty'&&key==='solid_heat_source_w_m3'?0:initial;
    el(key).value=config?(config[key]??''):(fallback??'');
  }
  showThermalInputs();
}
export function readThermalForm(){
  if(!el('thermal-enabled').checked)return null;
  const thermal=Object.fromEntries(properties.map(([key])=>{
    const input=el(key);
    return [key,input.value.trim()===''?null:input.valueAsNumber];
  }));
  thermal.advection_scheme=el('thermal-scheme').value;
  if(el('melting-enabled').checked){
    thermal.melting={solidus_k:el('solidus').valueAsNumber,liquidus_k:el('liquidus').valueAsNumber,
      latent_heat_j_kg:el('latent-heat').valueAsNumber};
  }
  if(el('buoyancy-enabled').checked){
    thermal.buoyancy={expansion_per_k:el('expansion').valueAsNumber,reference_temperature_k:el('buoyancy-reference').valueAsNumber,
      gravity_m_s2:['gravity-x','gravity-y','gravity-z'].map(id=>el(id).valueAsNumber)};
  }
  return thermal;
}

export function thermalSummary(metrics,config){
  const fields={};
  columnsFor(config).forEach((key,i)=>{
    fields[key]=metrics[i];
    if(key.endsWith('_w_per_m')&&config.geometry.type==='voxel_body'){
      fields[key.slice(0,-'_per_m'.length)]=metrics[i]*8*config.cell_size_m;
    }
  });
  return fields;
}
