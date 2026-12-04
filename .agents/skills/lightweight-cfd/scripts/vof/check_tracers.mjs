// @entry Check liquid selection, accepted physical time and interpolation on a known MAC field.
import assert from 'node:assert/strict';
import {createWaterTracers} from '../../web/vof-tracers.js';
const grid=[12,8,6],n=grid.reduce((a,b)=>a*b);
const cfg={grid,size_m:grid,periodic_xz:true};
const a=new Float32Array(8*n),b=a.slice();
for(let i=0;i<n;i++){
  for(const f of [a,b])f[4*i+3]=Math.floor(i/grid[0])%grid[1]<4 ? 1 : 0;
  b[4*i]=2;
}
const cloud=createWaterTracers(cfg,a,64),before=cloud.positions.slice();
cloud.advance(a,b,0,2);
assert.deepEqual(before,cloud.positions);
cloud.advance(a,b,.6,2);
for(let i=0;i<cloud.count;i++){
  const j=3*i;
  assert.ok(Math.abs((before[j]+.6)%grid[0]-cloud.positions[j])<2e-6);
  assert.equal(before[j+1],cloud.positions[j+1]);
  assert.ok(cloud.positions[j+1]<4);
  assert.equal(before[j+2],cloud.positions[j+2]);
}
const dry=new Float32Array(8*n);
cloud.advance(b,dry,.6,2);
assert.equal(cloud.active,0);
console.log('Water tracer translation, liquid selection, dry domain and pause passed.');
