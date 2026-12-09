import assert from 'node:assert/strict';
import test from 'node:test';
import {bindFieldCoordinates} from '../scripts/trajectory_webgpu/shared_field_decoder.mjs';

test('shared field conditioning respects solid cells, row boundaries and water–air units', () => {
  const meta = {dims: [3, 2, 1], spacing_m: [.2, .2, .2], velocity_scale_m_s: 1};
  const wet = Uint32Array.of(0, 1, 3);
  const air = bindFieldCoordinates(meta, wet);
  const input = air.condition(Float32Array.of(1, 0, 0, 5, 3, 0, 0, 8, 4, 0, 0, 9));
  assert.deepEqual([input[0], input[3], input[4]], [1, 5, 0]);
  assert.equal(input[10], 2);
  assert.equal(input[20], 3);
  assert.equal(input[41 + 10], 0); // Cell 2 is solid.
  assert.equal(input[82 + 5], 0); // The X neighbor cannot wrap to the previous row.
  assert.throws(() => air.condition(Float32Array.of(1, 2)), /坐标不匹配/);

  const water = bindFieldCoordinates({...meta, velocity_scale_m_s: 2, phase_model: 'water-air'}, wet);
  const mixed = water.condition(Float32Array.of(2, 0, 0, water.scale[3], .5,
    6, 0, 0, 0, .5, 1, 0, 0, 0, 1));
  assert.deepEqual([mixed[0], mixed[3], mixed[4], mixed[10], mixed[38]], [1, 1, .5, 2, 1]);
  assert.deepEqual(water.noise, air.noise);
});
