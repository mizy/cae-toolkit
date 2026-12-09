import {test} from 'node:test';
import assert from 'node:assert/strict';
import {prepareGeometry,macSeed} from '../scripts/mac/geometry.mjs';
const cfg={geometry:{type:'voxel_body',solid_runs:[[4,1]]},grid_cells:[3,3,2],span:'full',wall:'slip',inlet:'uniform',
  density_kg_m3:1.2,outlet_pressure_pa:30,inlet_speed_m_s:2,cell_size_m:.1,kinematic_viscosity_m2_s:.01};
test('cell velocity reaches the right face, walls and periodic seam in physical units',()=>{
  const g=prepareGeometry(cfg,4),values=new Float32Array(4*g.wet.length);
  for(const [q,i] of g.wet.entries())values.set([i,2*i,3*i,2],4*q);
  const field=macSeed(cfg,g,values);
  assert.equal(field[0],1);                           // u at x+ = U(0+1)/2
  assert.equal(field[4*3],0);                         // solid to the right
  assert.equal(field[4*7+1],0);                       // top wall
  assert.equal(field[4*9+2],27);                      // z+ wraps to cell 0
  assert.equal(field[3],4);                           // (p - p_out)/rho = .5 U² Cp
  assert.deepEqual([...field.slice(16,20)],[0,0,0,0]);
  assert.ok(g.features.every(Number.isFinite));
  assert.throws(()=>macSeed(cfg,g,values.fill(NaN)),/Nonfinite/);
});
test('geometry and boundary types change the actual model input',()=>{
  const baseline=prepareGeometry(cfg,4);
  assert.notDeepEqual(prepareGeometry({...cfg,wall:'no_slip'},4).surface,baseline.surface);
  assert.notDeepEqual(prepareGeometry({...cfg,geometry:{type:'voxel_body',solid_runs:[[5,1]]}},4).surface,baseline.surface);
  assert.throws(()=>prepareGeometry({...cfg,inlet:'pressure'},4),/velocity-inlet/);
});

test('external freestream keeps the solid and outer boundary separate',()=>{
  const outer = {geometry:{type:'voxel_body',solid_runs:[[62,1]]},grid_cells:[5,5,5],
    boundary_profile:'external-freestream',density_kg_m3:1.2,inlet_speed_m_s:2,
    cell_size_m:.1,kinematic_viscosity_m2_s:.01};
  const g = prepareGeometry(outer,4);
  assert.equal(g.surfaceWidth,11);
  assert.equal(g.detailWidth,15);
  assert.ok(g.surface.some((value,index)=>index%g.surfaceWidth===9 && value>0));
  assert.ok(!g.surface.some((value,index)=>index%g.surfaceWidth===8 && value>0));
  for(const cell of [12,112]){
    const row = g.features.subarray(g.wet.indexOf(cell)*15,g.wet.indexOf(cell)*15+15);
    assert.equal(row[7],1);
    assert.ok(Math.abs(row[14]-.1)<1e-7);
  }
  const cropped = prepareGeometry({...outer,query_window:{offset:[1,1,1],grid_cells:[3,3,3]}},4);
  assert.deepEqual(cropped.surface,g.surface);
  assert.equal(cropped.wet.length,26);
  const innerCorner = g.wet.indexOf(31);
  assert.deepEqual(cropped.features.slice(0,15),g.features.slice(15*innerCorner,15*(innerCorner+1)));
  assert.equal(cropped.wet[0],0);
  assert.throws(()=>prepareGeometry({...outer,query_window:{offset:[1,1,1],grid_cells:[5,3,3]}},4),/query window/);
  assert.throws(()=>prepareGeometry({...outer,span:'full'},4),/external freestream/);
  assert.throws(()=>macSeed(outer,g,new Float32Array(g.wet.length*4)),/direct field/);
});
