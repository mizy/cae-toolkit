import assert from 'node:assert/strict';
import test from 'node:test';
import {createVolumeTracers, sampleVelocity, volumeStreamlines} from '../web/volume-tracers.js';

function field(velocity, solid = () => false) {
  const dim = [16, 8, 6], n = dim.reduce((a,b)=>a*b,1);
  const u = new Float32Array(3*n), mask = new Uint8Array(n);
  let max=0;
  for(let i=0;i<n;i++) {
    const x=i%dim[0], y=Math.floor(i/dim[0])%dim[1], z=Math.floor(i/(dim[0]*dim[1]));
    const v=velocity(x+.5,y+.5,z+.5);
    u.set(v,i*3); mask[i]=Number(solid(x,y,z)); max=Math.max(max,Math.hypot(...v));
  }
  return {dim,u,mask,max,meta:{spacing_m:[.01,.01,.01]}};
}
const close=(actual,expected)=>assert(Math.abs(actual-expected)<1e-5,actual+' vs '+expected);
const tick=1/120;

test('the density control changes the number of visible streamline segments', () => {
  const flow = field(() => [1, 0, 0]);
  const low = volumeStreamlines(flow, .5).length;
  const regular = volumeStreamlines(flow).length;
  const high = volumeStreamlines(flow, 1.5).length;
  assert.ok(low > 0 && low < regular && regular < high);
});

test('interpolated velocity controls displacement in metres, including direction and zero flow',()=>{
  const shear=field((x,y)=>[.15*y,-.24,0]);
  const cloud=createVolumeTracers(shear,1);
  cloud.positions.set([6,3,2]);
  cloud.advance(shear,tick);
  // y(t) is linear, so the exact x displacement uses the average y.
  close(cloud.positions[1],2.8);
  close(cloud.positions[0],6+.15*2.9*tick/.01);
  const stopped=field(()=>[0,0,0]),before=cloud.positions.slice();
  cloud.advance(stopped,tick*12);
  assert.deepEqual(cloud.positions,before);
  const reverse=field(()=>[-.3,0,0]);
  cloud.advance(reverse,tick); close(cloud.positions[0],before[0]-.25);
});

test('periodic span wraps motion and breaks the visible trail at the seam',()=>{
  const flow=field(()=>[0,0,.6]),cloud=createVolumeTracers(flow,1);
  cloud.positions.set([8,4,5.8]);cloud.advance(flow,tick);
  close(cloud.positions[2],.3);
  assert.deepEqual(cloud.positions,cloud.previous);
  assert.deepEqual(cloud.positions,cloud.tails);
});

test('sealed wind-tunnel walls do not sample across the span seam',()=>{
  const flow=field((x,y,z)=>[z,0,0]);
  flow.meta.run={case:{wind_tunnel:{sides:'slip'}}};
  const velocity=new Float64Array(3);
  sampleVelocity(flow,8,4,.1,velocity);
  close(velocity[0],.5);
  sampleVelocity(flow,8,4,5.9,velocity);
  close(velocity[0],5.5);
});

test('a display substep budget limits tracer time without tunneling through cells',()=>{
  const flow=field(()=>[10000,0,0]);
  const cloud=createVolumeTracers(flow,1);
  cloud.positions.set([6,3,2]);
  assert.equal(cloud.advance(flow,tick,4),true);
  close(cloud.positions[0],6+4*.45);
  close(cloud.positions[1],3);
});

test('seed and recycle in fluid cells, with no trail across walls or the outlet',()=>{
  const flow=field(()=>[1,0,0],x=>x===5),cloud=createVolumeTracers(flow,96);
  cloud.positions.set([4.9,3,3,15.85,3,3]);
  for(let n=0;n<48;n++){
    cloud.advance(flow,tick);
    for(let i=0;i<cloud.positions.length;i+=3) {
      const x=cloud.positions[i],y=cloud.positions[i+1],z=cloud.positions[i+2];
      assert(x>=0 && x<16 && y>=0 && y<8 && z>=0 && z<6);
      assert.notEqual(Math.floor(x),5);
      assert(Math.abs(x-cloud.previous[i])<.84);
      assert((x<5)===(cloud.tails[i]<5));
    }
  }
});

test('outlet particles return to sampled fluid when the inlet has no samples', () => {
  const flow = field(() => [1, 0, 0], x => x === 0);
  const cloud = createVolumeTracers(flow, 24);
  for (let i = 0; i < cloud.positions.length; i += 3) {
    cloud.positions.set([15.85, 3, 3], i);
  }
  assert.equal(cloud.advance(flow, tick), true);
  for (let i = 0; i < cloud.positions.length; i += 3) {
    assert(cloud.positions[i] >= 1 && cloud.positions[i] < 16);
  }
  assert.deepEqual(cloud.positions, cloud.previous);
  assert.deepEqual(cloud.positions, cloud.tails);
});

test('a field without fluid samples produces no tracers', () => {
  const flow = field(() => [0, 0, 0], () => true);
  const cloud = createVolumeTracers(flow, 24);
  assert.equal(cloud.count, 0);
  assert.equal(cloud.advance(flow, tick), false);
});

test('on graded cells the same speed gives the same traced distance in metres across a size change',()=>{
  const flow=field(()=>[.6,0,0]);
  const edges=flow.dim.map((n,a)=>Array.from({length:n+1},(_,i)=>
    a===0?.01*Math.min(i,8)+.03*Math.max(i-8,0):.01*i));
  flow.meta.cell_edges_m=edges;
  const cloud=createVolumeTracers(flow,1);
  cloud.positions.set([7.8,3,2]);
  cloud.advance(flow,tick);
  close(cloud.positions[0],8.1);
});
