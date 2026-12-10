import assert from 'node:assert/strict';
import {test} from 'node:test';
import {classifyJson} from '../web/workbench-records.js';

test('classify case files separately from replay, fields and reports', () => {
  const flow={geometry:{type:'block'},cell_size_m:.01};
  const planar={physics:'planar_mac',geometry:{bounds_m:[[0,0],[1,1]]},grid:{cells:[10,10]}};
  assert.equal(classifyJson(flow).page,'flow.html');
  assert.equal(classifyJson(planar).page,'planar.html');
  assert.equal(classifyJson({physics:'vof'}).page,'vof.html');
  assert.equal(classifyJson({format:'lightweight-cfd-run-v1',case:flow,batches:[]}).replay,true);
  const report=classifyJson({format:'lightweight-cfd-dimensional-v1',cases:[{id:'poiseuille'}]});
  assert.equal(report.example,'poiseuille');
  const field=classifyJson({format:'lightweight-cfd-planar-field-v1',case:planar,field:{cell_field:[]}});
  assert.equal(field.kind,'planar-field');
  assert.throws(()=>classifyJson({format:'lightweight-cfd-dimensional-v1',cases:[]}));
  assert.throws(()=>classifyJson({geometry:{type:'empty'}}));
});
