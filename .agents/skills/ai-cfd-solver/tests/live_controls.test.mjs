import assert from 'node:assert/strict';
import test from 'node:test';
import {liveControls} from '../scripts/trajectory_webgpu/live_controls.mjs';

test('live controls hold the final inlet and time increment beyond the archive', () => {
  const first = [.3, 0, 0, 0, 0, .12];
  const last = [1, 0, 0, 0, 0, .14];
  const values = Float32Array.from([...first, ...last]);
  const timeline = liveControls(values, [0, .015, .035]);
  assert.deepEqual(timeline.at(1), Float32Array.from(first));
  assert.deepEqual(timeline.at(2), Float32Array.from(last));
  assert.deepEqual(timeline.at(120), timeline.at(2));
  assert.equal(timeline.time(2), .035);
  assert.ok(Math.abs(timeline.time(120) - 2.395) < 1e-12);
});
