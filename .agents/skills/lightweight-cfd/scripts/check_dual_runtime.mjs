// Run with Node 22+ after building the release CLI and WebAssembly bundle.
// CHROME_BIN may point to a Chrome/Chromium executable on the current machine.
import assert from 'node:assert/strict';
import {spawn,execFileSync} from 'node:child_process';
import {once} from 'node:events';
import {createServer} from 'node:http';
import {mkdtemp, readFile, writeFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve,extname,sep} from 'node:path';
import {fileURLToPath} from 'node:url';

const root=fileURLToPath(new URL('../',import.meta.url));
const web=join(root,'web');
const native=process.env.CFD_BIN||join(root,'target/release',process.platform==='win32'?'lightweight-cfd.exe':'lightweight-cfd');
const chromePath=process.env.CHROME_BIN||(process.platform==='darwin'?'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome':'google-chrome');
const acoustic=process.argv.includes('--acoustic');
const particles=process.argv.includes('--particles');
const fields=process.argv.includes('--fields');
const sections=process.argv.includes('--sections');
const volumeStudy=process.argv.includes('--volume-study');
const volumetric=acoustic||process.argv.includes('--volume');
const mirrored=process.argv.includes('--mixed-mirrored');
const mixed=mirrored||process.argv.includes('--mixed');
const natural=process.argv.includes('--natural');
const restart=process.argv.includes('--restart');
const stationary=natural||restart||process.argv.includes('--stationary');
const freezing=process.argv.includes('--freezing');
const pcm=freezing||process.argv.includes('--melting');
const thermal=pcm||stationary||mixed||process.argv.includes('--thermal');
if(stationary&&(volumetric||mixed||(natural&&restart)))throw Error('choose one stationary verification mode');
if(mixed&&volumetric)throw Error('mixed-convection verification uses the extruded channel fixture');
const stl=join(root,'web','samples','tapered-block-mm.stl');
const dir=await mkdtemp(join(tmpdir(),'lightweight-cfd-regression-'));
const server=createServer(async(req,res)=>{
  try{
    const path=decodeURIComponent(new URL(req.url,'http://localhost').pathname);
    const study=volumeStudy && process.env.CFD_STUDY_PKG && path.startsWith('/study-package/');
    const directory=study?resolve(process.env.CFD_STUDY_PKG):web;
    const file=resolve(directory,'.'+(study?path.slice('/study-package'.length):path));
    if(!file.startsWith(directory+sep))throw Error('invalid path');
    const bytes=await readFile(file);
    const types={'.html':'text/html','.js':'text/javascript','.wasm':'application/wasm','.css':'text/css'};
    res.writeHead(200,{'content-type':types[extname(file)]||'application/octet-stream'}).end(bytes);
  }catch{res.writeHead(404).end();}
});
const delay=ms=>new Promise(r=>setTimeout(r,ms));
const nativeRun=path=>JSON.parse(execFileSync(native,['--case',path,'--json'],{encoding:'utf8'}));
let browser,socket;
try{
  const thermalFile=pcm?join(web,'samples/phase-store.json'):stationary?join(web,'samples/stationary-conjugate.json'):mixed?join(root,'examples/mixed-convection.json'):join(web,'samples/heated-block.json');
  const demo=thermal?JSON.parse(await readFile(thermalFile,'utf8')):null;
  const fixture=volumetric ? JSON.parse(execFileSync(native,['--stl',stl,'--scale-to-m','0.001','--case-only'],{encoding:'utf8'}))
    : demo||JSON.parse(await readFile(join(root,'examples/skew-prism.json'),'utf8'));
  if(process.argv.includes('--quadratic-wall'))fixture.wall_flux='quadratic';
  const strictProjection=process.argv.includes('--tight-projection');
  if(strictProjection)fixture.max_fractional_volume_imbalance_per_step=2e-6;
  if(thermal&&!mixed&&!stationary&&!pcm){
    fixture.thermal={...demo.thermal, solid_initial_temperature_k:310};
  }
  if(pcm){
    fixture.inlet_speed_m_s=0;
    fixture.thermal=structuredClone(demo.thermal);
    if(freezing)Object.assign(fixture.thermal,{initial_temperature_k:305,inlet_temperature_k:305,solid_heat_source_w_m3:-25000});
  }
  if(natural)fixture.thermal.buoyancy={expansion_per_k:.003,reference_temperature_k:300,gravity_m_s2:[0,-9.81,0]};
  if(mirrored){
    Object.assign(fixture.geometry,{y_min_m:.26,y_max_m:.34});
    Object.assign(fixture.thermal,{upper_wall_temperature_k:307,lower_wall_temperature_k:300});
    fixture.thermal.buoyancy.gravity_m_s2=[0,9.81,0];
  }
  const pressurePorts=process.argv.includes('--pressure-ports');
  if(pressurePorts)Object.assign(fixture,{inlet:'pressure',inlet_pressure_pa:fixture.outlet_pressure_pa+.18,inlet_speed_m_s:0});
  const source=volumetric?(await readFile(stl)).toString('base64'):null;
  const schedule={format:'lightweight-cfd-run-v1',case:fixture,steps:mixed||stationary||pcm?240:128,
    changes:mixed||stationary||pcm?[]:[{step:65,inlet_speed_m_s:0.83},{step:97,pressure:'baseline'}],
    batches:[{count:8,repeats:mixed||stationary||pcm?30:16}]};
  if(pressurePorts && !mixed && !stationary && !pcm)schedule.changes=[{step:97,pressure:'baseline'}];
  if(restart){
    schedule.steps=150;
    schedule.changes=[{step:61,inlet_speed_m_s:.20},{step:121,inlet_speed_m_s:0}];
    schedule.batches=[{count:30,repeats:4},{count:1,repeats:1},{count:29,repeats:1}];
  }
  const nativeInput=join(dir,'native-input.json');await writeFile(nativeInput,JSON.stringify(schedule));
  const nativeStart=performance.now();
  const first=nativeRun(nativeInput);
  const nativeMs=performance.now()-nativeStart;
  server.listen(0,'127.0.0.1');await once(server,'listening');
  const origin='http://127.0.0.1:'+server.address().port;
  browser=spawn(chromePath,['--headless=new','--no-first-run','--remote-debugging-port=0','--user-data-dir='+dir,'about:blank'],{stdio:'ignore'});
  let debugPort, launchError;
  browser.on('error',e=>{launchError=e;});
  for(let i=0;!debugPort&&i<100;i++){
    if(launchError)throw launchError;
    debugPort=await readFile(join(dir,'DevToolsActivePort'),'utf8').then(t=>t.split('\n')[0],()=>null);
    if(!debugPort)await delay(75);
  }
  assert(debugPort,'Chrome debugger unavailable');
  const tabs=await fetch('http://127.0.0.1:'+debugPort+'/json/list').then(r=>r.json());
  socket=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);await once(socket,'open');
  let seq=0;
  const pending=new Map(),exceptions=[];
  socket.addEventListener('message',e=>{
    const msg=JSON.parse(e.data);
    if(msg.method==='Runtime.exceptionThrown')exceptions.push(msg.params.exceptionDetails.text);
    if((fields||process.argv.includes('--steady')) && msg.method==='Log.entryAdded' && msg.params.entry.level==='error')exceptions.push(msg.params.entry.text);
    if((fields||process.argv.includes('--steady')) && msg.method==='Network.responseReceived' && msg.params.response.status>=400)exceptions.push(msg.params.response.url);
    if(!msg.id)return;
    const request=pending.get(msg.id);if(!request)return;
    pending.delete(msg.id);clearTimeout(request.timer);
    if(msg.error)request.reject(Error(msg.error.message));else request.resolve(msg.result);
  });
  const call=(method,params={})=>new Promise((resolve,reject)=>{
    const id=++seq;
    const timer=setTimeout(()=>{pending.delete(id);reject(Error(method+' timed out'));},30000);
    pending.set(id,{resolve,reject,timer});socket.send(JSON.stringify({id,method,params}));
  });
  await call('Runtime.enable');
  await call('Page.navigate',{url:origin+'/benchmark.html'});
  let loaded=false;
  for(let i=0;!loaded&&i<60;i++){
    loaded=(await call('Runtime.evaluate',{expression:"location.origin==="+JSON.stringify(origin)+" && document.readyState==='complete'"})).result.value;
    if(!loaded)await delay(100);
  }
  assert(loaded);
  async function replayInBrowser(report,source,probeCentroid,checkFields,checkSections){
    const {default:init,Solver,ReplayCursor,solver_revision,stl_raster_json}=await import('/pkg/lightweight_cfd.js');
    await init();
    const {RunHistory}=await import('/run-history.js');
    const cursor=ReplayCursor.from_json(JSON.stringify(report));
    const plan=JSON.parse(cursor.canonical_json()), text=JSON.stringify(plan.case);
    if(source){
      const bytes=Uint8Array.from(atob(source),c=>c.charCodeAt(0));
      const raster=JSON.parse(stl_raster_json(bytes,plan.case.cell_size_m,plan.case.source_mesh.scale_to_m));
      if(JSON.stringify(raster.solid_runs)!==JSON.stringify(plan.case.geometry.solid_runs)
        || raster.raster_fnv1a64!==plan.case.source_mesh.raster_fnv1a64
        || raster.source_fnv1a64!==plan.case.source_mesh.source_fnv1a64)throw Error('STL import mismatch');
    }
    const solver=await Solver.from_case_json(text);const device=solver.gpu_device();
    const history=new RunHistory(plan.case,JSON.parse(Solver.raster_info_json(text)),
      solver.divergence_tolerance_per_s(),solver_revision(),solver.device_description());
    try{
      for(let count=cursor.next_count();count;count=cursor.next_count()){
        const mode=cursor.mode(),speed=cursor.speed();
        solver.use_rbf(mode==='rbf');
        const metrics=await solver.frames(speed,4,mode!=='baseline',count);
        await history.append(metrics,speed,mode,solver.pressure_path(mode!=='baseline'),solver.flow_metrics(),solver.thermal_metrics());
      }
      if(source){
        const before=Array.from(solver.flow_metrics());
        const storage=solver.slice_buffer(), size=96*40*16;
        const staging=device.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const samples=[];
        try{
          for(const layer of [0,4]){
            solver.select_slice(layer);
            const e=device.createCommandEncoder();e.copyBufferToBuffer(storage,0,staging,0,size);device.queue.submit([e.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            const field=new Float32Array(staging.getMappedRange());
            let count=0;for(let i=3;i<field.length;i+=4)count+=field[i];samples.push(count);
            staging.unmap();
          }
        }finally{staging.destroy();}
        if(samples[0]!==0||samples[1]===0||JSON.stringify(before)!==JSON.stringify(Array.from(solver.flow_metrics())))throw Error('volumetric slices/section metrics failed');
      }
      let centroid=null;
      if(probeCentroid){
        const n=96*40;
        const staging=device.createBuffer({size:n*20,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        try{
          const enc=device.createCommandEncoder();
          enc.copyBufferToBuffer(solver.slice_buffer(),0,staging,0,n*16);
          enc.copyBufferToBuffer(solver.thermal_slice_buffer(),0,staging,n*16,n*4);
          device.queue.submit([enc.finish()]);
          await staging.mapAsync(GPUMapMode.READ);
          const values=new Float32Array(staging.getMappedRange());
          let heat=0,moment=0;
          for(let i=0;i<n;i++){
            if(values[4*i+3]>.5)continue;
            const theta=values[4*n+i]-plan.case.thermal.initial_temperature_k;
            heat+=theta;moment+=theta*(Math.floor(i/96)+.5)*plan.case.cell_size_m;
          }
          centroid=moment/heat;
          staging.unmap();
        }finally{staging.destroy();}
      }
      if(plan.case.thermal?.melting){
        const cells=96*40,depth=plan.case.span==='full'?8:1;
        const staging=device.createBuffer({size:cells*20,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const expected=solver.thermal_metrics()[10];
        let sum=0,count=0;
        try{
          for(let layer=0;layer<depth;layer++){
            solver.select_slice(layer);
            const enc=device.createCommandEncoder();
            enc.copyBufferToBuffer(solver.slice_buffer(),0,staging,0,cells*16);
            enc.copyBufferToBuffer(solver.thermal_slice_buffer(),cells*4,staging,cells*16,cells*4);
            device.queue.submit([enc.finish()]);await staging.mapAsync(GPUMapMode.READ);
            const data=new Float32Array(staging.getMappedRange());
            for(let j=0;j<cells;j++){
              const f=data[cells*4+j];
              if(data[j*4+3]>.5){
                if(!(f>=0&&f<=1))throw Error('material slice fraction outside [0,1]');
                sum+=f;count++;
              }else if(f!==-1)throw Error('unexpected fraction outside material');
            }
            staging.unmap();
          }
        }finally{staging.destroy();}
        if(Math.abs(sum/count-expected)>1e-5||solver.thermal_metrics()[10]!==expected)throw Error('phase slice inconsistent with volume fraction');
      }
      if(checkFields && plan.case.thermal){
        solver.select_slice(1);
        const slice=solver.thermal_slice_buffer();
        const buf=device.createBuffer({size:slice.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        async function readSlice(){
          const enc=device.createCommandEncoder();enc.copyBufferToBuffer(slice,0,buf,0,slice.size);
          device.queue.submit([enc.finish()]);await buf.mapAsync(GPUMapMode.READ);
          const copy=new Uint32Array(buf.getMappedRange()).slice();buf.unmap();return copy;
        }
        try{
          const before=await readSlice();
          await solver.export_field_vti(JSON.stringify(history.replayInputs()));
          const after=await readSlice();
          if(before.some((v,i)=>v!==after[i]))throw Error('field export changed the visible thermal slice');
        }finally{buf.destroy();}
      }
      const fieldExportMs=[];
      if(checkFields){
        for(let repeat=0;repeat<7;repeat++){
          const t0=performance.now();
          const snapshot=await solver.export_field_vti(JSON.stringify(history.replayInputs()));
          fieldExportMs.push(performance.now()-t0);
          if(!snapshot.endsWith('</VTKFile>\n'))throw Error('incomplete field XML');
        }
      }
      const sectionRun=checkSections?JSON.parse(await solver.export_flow_sections(JSON.stringify(history.replayInputs()))):undefined;
      return {run:await new Blob(await history.jsonParts()).text(),centroid,fieldExportMs,sectionRun};
    }finally{await history.dispose();cursor.free();solver.free();device.destroy();}
  }
  const browserStart=performance.now();
  const result=await call('Runtime.evaluate',{expression:'('+replayInBrowser.toString()+')('+JSON.stringify(first)+','+JSON.stringify(source)+','+JSON.stringify(mixed||stationary)+','+JSON.stringify(fields)+','+JSON.stringify(sections)+')',awaitPromise:true,returnByValue:true});
  const browserMs=performance.now()-browserStart;
  assert(!result.exceptionDetails,result.exceptionDetails?.exception?.description);
  const {run,centroid,fieldExportMs}=result.result.value;
  const chromium=JSON.parse(run);
  const browserOutput=join(dir,'browser-run.json');await writeFile(browserOutput,run);
  let sectionCheck;
  if(sections){
    const exported=result.result.value.sectionRun;
    const nativeSections=JSON.parse(execFileSync(native,['--case',browserOutput,'--sections'],{encoding:'utf8'}));
    assert.equal(exported.accepted_batches_fnv1a64,nativeSections.accepted_batches_fnv1a64);
    const stations=exported.streamwise_sections.stations;
    let maxFlux=0,maxShare=0,openings=0;
    assert.equal(stations.length,97);
    for(const [i,a] of stations.entries()){
      const b=nativeSections.streamwise_sections.stations[i];
      assert.deepEqual(a.opening_ids,b.opening_ids);
      assert.equal(a.openings.length,b.openings.length);
      for(const [j,p] of a.openings.entries()){
        const q=b.openings[j];
        assert.equal(p.face_count,q.face_count);assert.equal(p.area_m2,q.area_m2);
        for(const key of ['forward_flow_m3_s','reverse_flow_m3_s','net_flow_m3_s'])
          maxFlux=Math.max(maxFlux,Math.abs(p[key]-q[key]));
        assert.equal(p.forward_fraction===null,q.forward_fraction===null);
        if(p.forward_fraction!==null)maxShare=Math.max(maxShare,Math.abs(p.forward_fraction-q.forward_fraction));
        openings++;
      }
    }
    assert(maxFlux<2e-6 && maxShare<1e-4);
    sectionCheck={stations:stations.length,openings,max_flux_difference_m3_s:maxFlux,max_forward_fraction_difference:maxShare};
  }
  const replay=nativeRun(browserOutput);
  assert.equal(first.solver_revision,chromium.solver_revision);assert.equal(replay.solver_revision,chromium.solver_revision);
  assert.deepEqual(chromium.changes,schedule.changes.map(c=>c.inlet_speed_m_s?{...c,inlet_speed_m_s:Math.fround(c.inlet_speed_m_s)}:c));
  assert.deepEqual(replay.batches,first.batches);
  assert.equal(chromium.metrics.length,schedule.steps);assert.equal(replay.steps,schedule.steps);
  const last=chromium.metrics.at(-1),section=chromium.sections.at(-1);
  assert.equal(chromium.metric_columns[7],'lift_n_per_m');
  for(const sample of [first,replay]){
    for(const [value,target,tol] of [
      [last[0],sample.final.drag_n_per_m,0.0001],[last[1],sample.final.pressure_min_pa,0.01],
      [last[2],sample.final.pressure_max_pa,0.01],[last[3],sample.final.velocity_max_m_s,0.001],
      [last[7],sample.final.lift_n_per_m,0.0001],
      [section[1],sample.final_flow.pressure_drop_pa,0.01],[section[2],sample.final_flow.inlet_flow_m2_s,0.0001],
      [section[3],sample.final_flow.outlet_flow_m2_s,0.0001]]){
      assert(Math.abs(value-target)<=tol,'cross-runtime mismatch: '+value+' vs '+target);
    }
  }
  if(thermal){
    assert.equal(chromium.case.thermal.solid_initial_temperature_k,fixture.thermal.solid_initial_temperature_k);
    assert.equal(replay.case.thermal.solid_initial_temperature_k,fixture.thermal.solid_initial_temperature_k);
    const browserThermal=section.slice(4);
    const nativeKeys=['temperature_min_k','temperature_max_k','outlet_bulk_temperature_k','solid_source_w_per_m',
      'boundary_conduction_in_w_per_m','advection_net_out_w_per_m','storage_rate_w_per_m','balance_error_w_per_m',
      'solid_to_fluid_w_per_m','solid_storage_rate_w_per_m'];
    if(pcm){
      nativeKeys.push('liquid_fraction_mean','latent_storage_rate_w_per_m');
      assert(browserThermal[10]>0 && browserThermal[10]<1);
      assert(freezing?browserThermal[11]<0:browserThermal[11]>0);
      assert.deepEqual(chromium.section_columns.slice(-2),nativeKeys.slice(-2));
      for(const key of nativeKeys.slice(-2)){
        assert(Number.isFinite(chromium.final_thermal[key]));
      }
    }
    assert.equal(browserThermal.length,nativeKeys.length);
    nativeKeys.forEach((key,i)=>{
      for(const sample of [first,replay]){
        const n=sample.final_thermal[key];
        assert(Number.isFinite(n) && Math.abs(n-browserThermal[i]) <= (i===10?1e-5:i<3?.002:.02),
          'thermal mismatch: '+key+' browser '+browserThermal[i]+' native '+n);
      }
    });
  }
  if(strictProjection){
    assert.equal(Math.fround(chromium.case.max_fractional_volume_imbalance_per_step),Math.fround(2e-6));
    assert.equal(first.projection_acceptance.tolerance_per_s,chromium.divergence_tolerance_s_inv);
    assert(first.peak_divergence_per_s<=chromium.divergence_tolerance_s_inv);
  }
  assert(chromium.metrics.every(row=>row[4]<=chromium.divergence_tolerance_s_inv));
  if(stationary){
    const expected=restart?[0.09446296,312.32140672,118.93951189,0.20999427]:
      natural?[0.03044460,311.25807177,86.86186351,0.21290631]:[0,311.25769,86.42375,.21];
    const heat=section.slice(4);
    for(const [actual,reference,tolerance] of [[last[3],expected[0],.0002],[heat[1],expected[1],.002],
      [heat[8],expected[2],.05],[centroid,expected[3],.0002]]){
      assert(Math.abs(actual-reference)<=tolerance,'stationary reference mismatch '+actual+' vs '+reference);
    }
    assert.deepEqual(chromium.pressure_paths,first.pressure_paths);
    assert.deepEqual(replay.pressure_paths,first.pressure_paths);
    const names=chromium.pressure_paths.map(record=>record.path);
    if(restart){
      assert.deepEqual(names,['quiescent-conduction','learned-square-lift']);
      assert.equal(chromium.pressure_paths[1].step,61);
    }else{
      assert.deepEqual(names,[natural?'learned-square-lift':'quiescent-conduction']);
    }
  }
  if(mixed){
    // CPU reference: scripts/check_mixed_convection.py; flipping only g
    // shifts the hot-fluid centroid by 4.15 mm in this test.
    const expectedY=mirrored?0.24273094:0.15726906;
    assert(Math.abs(centroid-expectedY)<0.0002,'fluid heat centroid in metres: '+centroid);
    assert(Math.abs(last[0]-0.00858660)<0.00004,'mixed drag '+last[0]);
  }
  let particleCheck;
  if(particles){
    const cloud=JSON.parse(await readFile(join(web,'samples/particle-cloud.json'),'utf8'));
    // Seed identical x/y at two z levels near the obstacle as well as at release.
    for(const z of [.005,.045]){
      cloud.seeds.push({position_m:[.20,.20,z],velocity_m_s:[0,0,0]});
    }
    cloud.seeds.push({position_m:[pressurePorts ? .959 : .95,.2,.04],velocity_m_s:[0,0,0]});
    const path=join(dir,'cloud.json');
    await writeFile(path,JSON.stringify(cloud));
    const nativeReport=JSON.parse(execFileSync(native,['--particles',browserOutput,path],{encoding:'utf8'}));
    async function trace(run,cloud){
      const {dispersed_run_json}=await import('/pkg/lightweight_cfd.js');
      return JSON.parse(await dispersed_run_json(run,JSON.stringify(cloud)));
    }
    const check=await call('Runtime.evaluate',{expression:'('+trace.toString()+')('+JSON.stringify(run)+','+JSON.stringify(cloud)+')',awaitPromise:true,returnByValue:true});
    assert(!check.exceptionDetails,check.exceptionDetails?.exception?.description);
    const other=check.result.value;
    assert.equal(other.solver_revision,nativeReport.solver_revision);
    assert.deepEqual(other.counts,nativeReport.counts);
    assert.deepEqual(other.projected_solid_cells,nativeReport.projected_solid_cells);
    assert.deepEqual(other.snapshots.map(f=>f.step),nativeReport.snapshots.map(f=>f.step));
    assert(other.counts[1]>0 && other.counts[0]>0);
    const maxError=[0,0,0];
    for(const [i,frame] of other.snapshots.entries()){
      assert.equal(frame.particles.length,cloud.seeds.length);
      frame.particles.forEach((row,j)=>{
        const ref=nativeReport.snapshots[i].particles[j];
        assert.equal(ref[3],row[3]);
        for(const k of [0,1,2,4,5,6,7]){
          const group=k<3?0:k<7?1:2;
          maxError[group]=Math.max(maxError[group],Math.abs(ref[k]-row[k]));
        }
      });
    }
    assert(maxError[0]<5e-5 && maxError[1]<.0002 && maxError[2]<.0001,JSON.stringify(maxError));
    particleCheck={seeds:cloud.seeds.length,frames:other.snapshots.length,counts:other.counts,
      max_position_component_m:maxError[0],max_velocity_component_m_s:maxError[1],max_peak_re_difference:maxError[2]};
  }
  let particleSpeed;
  if(process.argv.includes('--particle-speed')){
    async function measure(){
      const {dispersed_run_json,solver_revision}=await import('/pkg/lightweight_cfd.js');
      const fixture=await fetch('/samples/square-particle-run.json').then(r=>r.json());
      const cloud=JSON.stringify(await fetch('/samples/particle-cloud.json').then(r=>r.json()));
      const modes=['baseline','learned','rbf'];
      const samples=Object.fromEntries(modes.map(mode=>[mode,[]]));
      const records={};
      for(let round=0;round<=6;round++){
        for(let j=0;j<3;j++){
          const mode=modes[(j+round)%3];
          const run=JSON.stringify({...fixture,case:{...fixture.case,pressure:mode}});
          const start=performance.now();
          const result=JSON.parse(await dispersed_run_json(run,cloud));
          const elapsed=performance.now()-start;
          if(round>0)samples[mode].push(elapsed);
          records[mode]=result;
        }
      }
      const comparison={};
      for(const mode of modes){
        const ref=records.baseline,other=records[mode];
        let maxComponent=0,statusMismatch=0;
        if(other.snapshots.length!==ref.snapshots.length)throw Error('snapshot count mismatch');
        for(const [i,f] of other.snapshots.entries()){
          if(f.step!==ref.snapshots[i].step)throw Error('snapshot step mismatch');
          for(const [j,row] of f.particles.entries()){
            const target=ref.snapshots[i].particles[j];
            for(const k of [0,1,2])maxComponent=Math.max(maxComponent,Math.abs(row[k]-target[k]));
            if(row[3]!==target[3])statusMismatch++;
          }
        }
        comparison[mode]={wall_ms:samples[mode],counts:other.counts,max_position_component_vs_baseline_m:maxComponent,
          status_mismatches_vs_baseline:statusMismatch};
      }
      return {revision:solver_revision(),browser:navigator.userAgent,steps:464,particles:19,comparison};
    }
    const data=await call('Runtime.evaluate',{expression:'('+measure.toString()+')()',awaitPromise:true,returnByValue:true});
    assert(!data.exceptionDetails,data.exceptionDetails?.exception?.description);
    particleSpeed=data.result.value;
  }
  let acousticCheck;
  if(acoustic){
    const observer={first_step:17,samples:64,band_hz:[2,20],axial_offset_m:100,sound_speed_m_s:343,reference_pressure_pa:.00002};
    const obsPath=join(dir,'observer.json');await writeFile(obsPath,JSON.stringify(observer));
    const nativeSound=JSON.parse(execFileSync(native,['--sound',browserOutput,obsPath],{encoding:'utf8'}));
    async function analyze(run,observer){
      const {axial_sound_json}=await import('/pkg/lightweight_cfd.js');
      const fresh=JSON.parse(await axial_sound_json(run,JSON.stringify(observer)));
      const cached=JSON.parse(await axial_sound_json(JSON.stringify(fresh),JSON.stringify({...observer,axial_offset_m:-200})));
      return {fresh,cached};
    }
    const data=await call('Runtime.evaluate',{expression:'('+analyze.toString()+')('+JSON.stringify(run)+','+JSON.stringify(observer)+')',awaitPromise:true,returnByValue:true});
    assert(!data.exceptionDetails,data.exceptionDetails?.exception?.description);
    const {fresh,cached}=data.result.value;
    const sa=fresh.signal,sb=nativeSound.signal;
    assert.equal(fresh.force_solver_revision,nativeSound.force_solver_revision);
    assert.equal(fresh.load_origin,'solver-replay');assert.equal(cached.load_origin,'stored-force-window');
    let diff=0,energy=0;
    for(let i=0;i<observer.samples;i++){
      diff+=(sa.pressure_pa[i]-sb.pressure_pa[i])**2;energy+=sb.pressure_pa[i]**2;
      assert(Math.abs(sa.pressure_pa[i]+2*cached.signal.pressure_pa[i])<1e-12);
    }
    const relative=Math.sqrt(diff/energy);
    assert(relative<.005);
    assert.equal(sa.spectrum.peak_bin_hz,sb.spectrum.peak_bin_hz);
    assert(Math.abs(sa.ac_spl_db-sb.ac_spl_db)<.05);
    assert(Math.abs(fresh.band.hann_band_spl_db-nativeSound.band.hann_band_spl_db)<.05);
    acousticCheck={relative_pressure_l2:relative,peak_hz:sa.spectrum.peak_bin_hz,browser_ac_rms_pa:sa.ac_rms_pa,native_ac_rms_pa:sb.ac_rms_pa};
  }
  let fieldCheck;
  if(fields){
    await Promise.all(['Log.enable','Network.enable','DOM.enable'].map(name=>call(name)));
    const evaluate=async expression=>{
      const r=await call('Runtime.evaluate',{expression,returnByValue:true});
      assert(!r.exceptionDetails,r.exceptionDetails?.exception?.description);
      return r.result.value;
    };
    async function waitFor(expression){
      for(let i=0;i<220;i++){
        if(await evaluate(expression))return;
        await delay(75);
      }
      throw Error('Browser field export timed out: '+await evaluate('document.body.innerText'));
    }
    await call('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:dir});
    await call('Page.navigate',{url:origin+'/index.html'});
    await waitFor("document.getElementById('save-field') && !document.getElementById('save-field').disabled");
    const {root:doc}=await call('DOM.getDocument');
    const {nodeId}=await call('DOM.querySelector',{nodeId:doc.nodeId,selector:'#case-file'});
    await call('DOM.setFileInputFiles',{nodeId,files:[browserOutput]});
    await waitFor("document.getElementById('status').textContent.includes('重放完成')");
    // Export while the user is looking at the off-centre layer.
    await evaluate("document.getElementById('layer').value=1;document.getElementById('layer').dispatchEvent(new Event('input'))");
    const visibleState="['time','dp','drag','iters','z-position'].map(id=>document.getElementById(id).textContent)";
    const before=await evaluate(visibleState);
    const started=performance.now();
    await evaluate("document.getElementById('save-field').click()");
    await waitFor("!document.getElementById('save-field').disabled");
    assert.deepEqual(await evaluate(visibleState),before);
    const path=join(dir,'flow-field-step-'+schedule.steps+'.vti');
    let vti;
    for(let i=0;!vti&&i<100;i++){
      vti=await readFile(path).catch(()=>null);
      if(!vti)await delay(20);
    }
    assert(vti,await evaluate("document.getElementById('case-error').textContent"));
    const uiExportMs=performance.now()-started;
    const nativePath=join(dir,'native-field.vti');
    const nativeVti=execFileSync(native,['--case',browserOutput,'--vti'],{maxBuffer:8*1024*1024});
    await writeFile(nativePath,nativeVti);
    const checked=JSON.parse(execFileSync(process.env.CFD_VALIDATION_PYTHON||'python3',
      [join(root,'scripts/check_field_export.py'),path,'--compare',nativePath],{encoding:'utf8'}));
    const deltas=checked.max_component_delta;
    for(const [name,max] of Object.entries(deltas)){
      const tolerance=name.includes('pressure')?.02:name==='divergence_s_inv'?.015:
        name==='temperature_k'?.002:name==='liquid_fraction'?1e-5:.0002;
      assert(max<=tolerance,'dual-runtime field difference '+name+' '+max);
    }
    fieldCheck={...checked,ui_download_observed_ms:uiExportMs,export_call_wall_ms:fieldExportMs,file_bytes:vti.length};
    // Round-trip the actual downloaded file through both shipping import paths.
    const fromVti=nativeRun(path);
    assert.equal(fromVti.steps,first.steps);assert.deepEqual(fromVti.final,replay.final);
    await evaluate("document.getElementById('single').click()");
    await waitFor("!document.getElementById('single').disabled");
    assert.notEqual(await evaluate("document.getElementById('time').textContent"),before[0]);
    await call('DOM.setFileInputFiles',{nodeId,files:[path]});
    await waitFor("document.getElementById('status').textContent.includes('重放完成')");
    assert.equal(await evaluate("document.getElementById('time').textContent"),before[0]);
    await evaluate("document.getElementById('single').click()");
    await waitFor("!document.getElementById('single').disabled");
    assert.notEqual(await evaluate("document.getElementById('time').textContent"),before[0]);
  }
  if(process.argv.includes('--source-tolerance')){
    const {variants,rounds,observer}=JSON.parse(await readFile(process.env.CFD_ACCURACY_REQUEST,'utf8'));
    async function receive(run,observer,save){
      const mod=await import('/pkg/lightweight_cfd.js');
      await mod.default();
      const t0=performance.now();
      const report=JSON.parse(await mod.axial_sound_json(JSON.stringify(run),JSON.stringify(observer)));
      return {ms:performance.now()-t0,report:save?report:undefined};
    }
    const rows={};
    for(let round=0;round<=rounds;round++){
      for(let i=0;i<variants.length;i++){
        const {key,run}=variants[(i+round)%variants.length];
        const data=await call('Runtime.evaluate',{awaitPromise:true,returnByValue:true,
          expression:'('+receive.toString()+')('+[run,observer,round===0].map(x=>JSON.stringify(x)).join(',')+')'});
        assert(!data.exceptionDetails,data.exceptionDetails?.exception?.description);
        const {ms,report}=data.result.value;
        if(!round)rows[key]={first_ms:ms,ms:[],report};
        else rows[key].ms.push(ms);
      }
    }
    await writeFile(process.env.CFD_ACCURACY_RESULT,JSON.stringify(rows));
  }
  let warm;
  if(process.argv.includes('--warm')){
    const {warmStudy}=await import('./warm_study.mjs');
    warm=await warmStudy({call,dir,native});
  }
  let steady;
  if(process.argv.includes('--steady')){
    const {steadyStudy}=await import('./steady_study.mjs');
    steady=await steadyStudy({call,dir,native,origin});
  }
  let splitterStudy;
  if(process.argv.includes('--splitter')){
    const {checkSplitterPage}=await import('./check_splitter_ui.mjs');
    splitterStudy=await checkSplitterPage({origin,dir,call,pressurePorts});
  }
  let volumePressure;
  if(volumeStudy){
    const {volumePressureStudy}=await import('./volume_pressure_study.mjs');
    volumePressure=await volumePressureStudy({root,dir,native,call});
  }
  assert.deepEqual(exceptions,[]);
  console.log(JSON.stringify({warm,steady,splitter:splitterStudy,sections:sectionCheck,volume_pressure:volumePressure,field:fieldCheck,particle_speed:particleSpeed,particles:particleCheck,acoustic:acousticCheck,solver_revision:chromium.solver_revision,native:first.device,browser:chromium.device,
    steps:replay.steps,pressure_paths:chromium.pressure_paths,velocity_max_m_s:last[3],fluid_theta_centroid_y_m:centroid??undefined,native_wall_ms:nativeMs,browser_replay_wall_ms:browserMs,
    browser_thermal:thermal?section.slice(4):undefined,native_thermal:thermal?replay.final_thermal:undefined,browser_drag:last[0],native_drag:replay.final.drag_n_per_m,browser_pressure_drop:section[1],native_pressure_drop:replay.final_flow.pressure_drop_pa}));
}finally{
  socket?.close();browser?.kill();
  if(browser?.exitCode===null && browser.pid)await Promise.race([once(browser,'exit'),delay(1500)]);
  server.close();server.closeAllConnections();
  await rm(dir,{recursive:true,force:true,maxRetries:3});
}
