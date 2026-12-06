// Paired geometry-to-result trials on unseen finite-span bodies.
// The optional study binary/package have the same source with the fitted table.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';

async function browserTrials(bytes64,settings,includeFitted,steps,rounds){
  const bytes=Uint8Array.from(atob(bytes64),c=>c.charCodeAt(0));
  const numeric=await import('/pkg/lightweight_cfd.js');
  await numeric.default();
  let fitted;
  if(includeFitted){
    fitted=await import('/study-package/lightweight_cfd.js');
    await fitted.default();
  }
  const methods=includeFitted?['iterative','numeric','fitted']:['iterative','numeric'];
  const rows=[];
  for(let round=0;round<=rounds;round++){
    for(let i=0;i<methods.length;i++){
      const method=methods[(i+round)%methods.length];
      const mod=method==='fitted'?fitted:numeric;
      const accelerated=method!=='iterative';
      const t0=performance.now();
      const raster=JSON.parse(mod.stl_raster_json(bytes,settings.cell_size_m,.001));
      const {solid_runs,source_fnv1a64,raster_fnv1a64,scale_to_m,cell_size_m,triangle_count,
        bounds_m,original_bounds_m,translation_m,mesh_volume_m3}=raster;
      const source_mesh={source_fnv1a64,raster_fnv1a64,scale_to_m,cell_size_m,triangle_count,
        bounds_m,original_bounds_m,translation_m,mesh_volume_m3};
      const config={...settings,span:'full',pressure:accelerated?'learned':'baseline',
        geometry:{type:'voxel_body',solid_runs},source_mesh};
      const solver=await mod.Solver.from_case_json(JSON.stringify(config)),device=solver.gpu_device();
      try{
        const setupMs=performance.now()-t0;
        let last,peak=0,sweeps=0;
        for(let step=0;step<steps;step+=8){
          last=await solver.frames(settings.inlet_speed_m_s,4,accelerated,8);
          for(let p=0;p<last.length;p+=last.length/8){
            peak=Math.max(peak,last[p+4]);sweeps+=last[p+5];
          }
        }
        const drop=solver.flow_metrics()[0],drag=last.at(-last.length/8)*8*settings.cell_size_m;
        const wallMs=performance.now()-t0;
        if(!(peak<=solver.divergence_tolerance_per_s() && Number.isFinite(drag)))throw Error('invalid flow result');
        rows.push({round,method,wall_ms:wallMs,setup_ms:setupMs,accepted_mean_sweeps:sweeps/steps,
          peak_div_s_inv:peak,drag_n:drag,dp_pa:drop,revision:mod.solver_revision()});
      }finally{solver.free();device.destroy();}
    }
  }
  return rows;
}

export async function volumePressureStudy({root,dir,native,call}){
  const other=process.env.CFD_STUDY_BIN;
  assert.equal(Boolean(other),Boolean(process.env.CFD_STUDY_PKG),'provide both candidate binary and web package');
  const steps=240,rounds=6,results={};
  const methods=other?['iterative','numeric','fitted']:['iterative','numeric'];
  const cases=[
    ['tapered-block','web/samples/tapered-block-mm.stl',1,'uniform','slip'],
    ['oblique-tetra','examples/volume-operator/oblique-tetra-mm.stl',.85,'parabolic','no_slip'],
    ['tandem-wedges','examples/volume-operator/tandem-wedges-mm.stl',1.1,'uniform','slip'],
  ];
  for(const [name,file,speed,inlet,wall] of cases){
    const stl=join(root,file),bytes=(await readFile(stl)).toString('base64');
    const settings={version:1,cell_size_m:.01,time_step_s:.0025,density_kg_m3:1,
      kinematic_viscosity_m2_s:.0008,inlet_speed_m_s:speed,inlet,wall,
      outlet_pressure_pa:0,pressure:'learned',span:'full',geometry:{type:'empty'}};
    const query=await call('Runtime.evaluate',{awaitPromise:true,returnByValue:true,
      expression:'('+browserTrials.toString()+')('+[bytes,settings,Boolean(other),steps,rounds].map(value=>JSON.stringify(value)).join(',')+')'});
    assert(!query.exceptionDetails,query.exceptionDetails?.exception?.description);
    const web=query.result.value;
    const cli=[];
    for(let round=0;round<=rounds;round++){
      for(let i=0;i<methods.length;i++){
        const method=methods[(i+round)%methods.length];
        const config=join(dir,'study-settings.json');
        await writeFile(config,JSON.stringify({...settings,pressure:method==='iterative'?'baseline':'learned'}));
        const start=performance.now();
        const report=JSON.parse(execFileSync(method==='fitted'?other:native,
          ['--stl',stl,'--settings',config,'--scale-to-m','.001','--steps',String(steps),'--json'],{encoding:'utf8'}));
        const wallMs=performance.now()-start;
        const sample=web.find(r=>r.method===method && r.round===round);
        assert.equal(sample.revision,report.solver_revision);
        assert(report.peak_divergence_per_s<=report.projection_acceptance.tolerance_per_s);
        assert(Math.abs(sample.drag_n-report.final.drag_n)<.00002 && Math.abs(sample.dp_pa-report.final_flow.pressure_drop_pa)<.002);
        cli.push({round,method,wall_ms:wallMs,peak_div_s_inv:report.peak_divergence_per_s,
          drag_n:report.final.drag_n,dp_pa:report.final_flow.pressure_drop_pa,revision:report.solver_revision});
      }
    }
    results[name]={web,cli};
  }
  return {steps,timed_rounds:rounds,results};
}
