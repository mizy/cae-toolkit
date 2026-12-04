// Run via node scripts/check_dual_runtime.mjs --splitter.
import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';

export async function checkSplitterPage({origin,dir,call,pressurePorts=false}){
  async function evaluate(expression){
    const r=await call('Runtime.evaluate',{expression,returnByValue:true});
    assert(!r.exceptionDetails,r.exceptionDetails?.exception?.description);
    return r.result.value;
  }
  async function until(expression){
    for(let i=0;i<300;i++){
      if(await evaluate(expression))return;
      await new Promise(resolve=>setTimeout(resolve,50));
    }
    throw Error(await evaluate('document.body.innerText'));
  }
  const finished="!document.getElementById('comparison-output').hidden && !document.getElementById('compare').disabled";
  await call('Page.navigate',{url:origin+'/compare.html?example='+(pressurePorts?'pressure-splitter':'splitter')});
  await until("document.getElementById('compare') && "+finished);
  const text=await evaluate("document.getElementById('section-results').innerText");
  assert(text.includes(pressurePorts?'75.34%':'75.15%') && text.includes('个百分点'));
  const rows=[];
  let comparison;
  for(let round=0;round<6;round++){
    for(const enabled of (round%2?[false,true]:[true,false])){
      const download=await mkdtemp(join(dir,'split-'));
      await call('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:download});
      await evaluate("document.getElementById('measure-sections').checked="+enabled+";document.getElementById('compare').click()");
      await until(finished);
      await evaluate("document.getElementById('download').click()");
      let report;
      for(let i=0;!report&&i<100;i++){
        report=await readFile(join(download,'flow-comparison.json'),'utf8').then(JSON.parse,()=>null);
        if(!report)await new Promise(resolve=>setTimeout(resolve,25));
      }
      assert(report);assert.equal(report.raster_comparison.changed_solid_cells,1088);
      assert.equal(Boolean(report.b.section_run),enabled);
      if(enabled){
        comparison=report;
        const selected=report.b.section_run.streamwise_sections.stations[48].openings;
        assert.equal(selected.length,2);
        assert(Math.abs(selected[0].forward_fraction-(pressurePorts?.753397:.75149936))<.00002);
      }
      rows.push({round,enabled,report_ms:report.comparison_elapsed_ms,
        measure_a_ms:report.a.section_measurement_ms,measure_b_ms:report.b.section_measurement_ms});
    }
  }
  const subcell=structuredClone(comparison.a.case);
  subcell.geometry.y_min_m+=.002;subcell.geometry.y_max_m+=.002;
  const file=join(dir,'subcell.json');await writeFile(file,JSON.stringify(subcell));
  const {root}=await call('DOM.getDocument');
  const {nodeId}=await call('DOM.querySelector',{nodeId:root.nodeId,selector:'#case-b'});
  await call('DOM.setFileInputFiles',{nodeId,files:[file]});
  await evaluate("document.getElementById('end').value=.16;document.getElementById('window').value=.04;document.getElementById('compare').click()");
  await until(finished);
  assert((await evaluate("document.getElementById('raster-comparison').textContent")).includes('无法分辨'));
  assert(await evaluate("document.getElementById('splitter-reference').hidden"));
  return {timings:rows,raster:comparison.raster_comparison,
    designs:[comparison.a,comparison.b].map(r=>({device:r.device,revision:r.section_run.solver_revision,dp_pa:r.pressure_drop_pa,
      section:r.section_run.streamwise_sections.stations[48].openings,
      inlet_flow_m3_s:r.inlet_flow_m3_s,outlet_flow_m3_s:r.outlet_flow_m3_s,boundary_dp_pa:r.prescribed_pressure_drop_pa,transport_number:r.momentum_transport_number,
      max_flow_drift_m3_s:r.section_run.streamwise_sections.max_abs_net_minus_inlet_m3_s}))};
}
