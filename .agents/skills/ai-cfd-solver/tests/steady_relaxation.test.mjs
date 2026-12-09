import assert from 'node:assert/strict';
import test from 'node:test';
import {relaxSteady} from '../scripts/mac/steady_relaxation.mjs';

test('MAC relaxation seeds faces, advances the fixed inlet and packs SI pressure as Cp', async () => {
  const sizes = [];
  let closed = false;
  const Solver = {
    async from_case_json(json) {
      assert.equal(JSON.parse(json).outlet_pressure_pa, 5);
      return {
        gpu_device: () => ({destroy() {closed = true;}}),
        seed_faces(seed) {assert.deepEqual([...seed], [0, 0, 1, 8, 0, 0, 0, 0, 0, 0, 1, 6, 0, 0, 0, 0]);},
        async frames(speed, layer, useVolume, size) {
          assert.deepEqual([speed, layer, useVolume], [2, 1, true]);
          sizes.push(size);
        },
        async volume_frame() {return Float32Array.of(4, 6, 8, 13, 0, 0, 0, 0, 2, 0, 0, 5, 0, 0, 0, 0, .0001);},
        free() {},
      };
    },
  };
  const cfg = {grid_cells: [2, 1, 2], inlet_speed_m_s: 2, density_kg_m3: 2, outlet_pressure_pa: 5};
  const geometry = {solid: Uint8Array.of(0, 1, 0, 1), wet: Uint32Array.of(0, 2)};
  const result = await relaxSteady(Solver, cfg, geometry, Float32Array.of(1, 2, 1.5, 4, 1, 3, -.5, 3), 38);
  assert.deepEqual(sizes, [1, 1, 1, 1, 32, 2]);
  assert.deepEqual([...result.field], [2, 3, 4, 2, 1, 0, 0, 0]);
  assert.equal(Math.fround(result.maxDivergence), Math.fround(.0001));
  assert.equal(closed, true);
});
