// @entry Identical physical duct, including the spanwise step, at both resolutions.
export function ductCase(factor = 1) {
  const [nx, ny, nz] = [96, 40, 8].map(n => n * factor);
  const runs = [];
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      for (let i = 14 * factor; i < 82 * factor; i++) {
        const ledge = i >= 30 * factor && i < 66 * factor && k >= 2 * factor && k < 6 * factor;
        if (j < (ledge ? 11 : 14) * factor || j >= 30 * factor) continue;
        const index = i + nx * (j + ny * k);
        const last = runs.at(-1);
        if (last && last[0] + last[1] === index) last[1]++;
        else runs.push([index, 1]);
      }
    }
  }
  return {version:1, grid_cells:[nx, ny, nz], geometry:{type:'voxel_body',solid_runs:runs},
    cell_size_m:.01 / factor, time_step_s:.005 / (factor * factor),
    density_kg_m3:1, kinematic_viscosity_m2_s:.002, inlet_speed_m_s:.02,
    inlet:'uniform', wall:'no_slip', span:'full', outlet_pressure_pa:0, pressure:'learned',
    max_fractional_volume_imbalance_per_step:.0005 * .005 / (factor * factor)};
}

export function solidMask(config) {
  const n=config.grid_cells.reduce((p,v)=>p*v,1), mask=new Uint32Array(n);
  for (const [start,length] of config.geometry.solid_runs) mask.fill(1,start,start+length);
  return mask;
}

// All probes are at physical x faces. Interpolate cell-centre u,p identically on both grids.
export function measure(config, mask, field, soundSpeedSquared = Infinity) {
  const [nx,ny,nz]=config.grid_cells, h=config.cell_size_m, f=nx/96;
  let maxW=0,maxSpeed=0, maxDensityDeviation=0;
  for(let i=0;i<mask.length;i++){
    if(mask[i])continue;
    const j=4*i;
    maxW=Math.max(maxW,Math.abs(field[j+2]));
    maxSpeed=Math.max(maxSpeed,Math.hypot(field[j],field[j+1],field[j+2]));
    maxDensityDeviation=Math.max(maxDensityDeviation,Math.abs(field[j+3])/soundSpeedSquared);
  }
  const sections=[10,48,86].map(x=>{
    let q=0, lower=0, mass=0,pressure=0, area=0;
    for(let k=0;k<nz;k++)for(let j=0;j<ny;j++){
      const r=x*f+nx*(j+ny*k);
      if(mask[r] || mask[r-1])continue;
      let dq=0;
      for(const i of [r-1,r]){
        const u=field[4*i],p=field[4*i+3],weight=.5*h*h;
        dq+=weight*u; pressure+=weight*p;
        mass+=weight*(config.density_kg_m3+p/soundSpeedSquared)*u;
      }
      q+=dq; area+=h*h;
      if(j<20*f)lower+=dq;
    }
    return {q,mass,lower,p:pressure/area};
  });
  const qIn=config.inlet_speed_m_s*ny*nz*h*h;
  const flows=sections.map(v=>v.q), masses=sections.map(v=>v.mass);
  return {dp:sections[0].p-sections[2].p,share:sections[1].lower/sections[1].q,
    qIn,flows,masses,volumeError:Math.max(...flows.map(q=>Math.abs(q/qIn-1))),
    massImbalance:(Math.max(...masses)-Math.min(...masses))/(config.density_kg_m3*qIn),
    maxSpeed,maxW,maxDensityDeviation};
}

// Check windows in SI units. Whole-wet-field RMS changes include all velocity components.
export function changes(mask, current, previous, result, old, inletSpeed){
  let dv=0,dp=0,cells=0;
  for(let i=0;i<mask.length;i++){
    if(mask[i])continue;
    const j=4*i;
    for(let k=0;k<3;k++)dv+=(current[j+k]-previous[j+k])**2;
    dp+=(current[j+3]-previous[j+3])**2; cells++;
  }
  const scale=Math.max(1e-10, Math.abs(result.dp));
  return {velocity:Math.sqrt(dv/cells)/inletSpeed, pressure:Math.sqrt(dp/cells)/scale,
    drop:Math.abs(result.dp-old.dp)/scale, share:Math.abs(result.share-old.share)};
}
