import assert from 'node:assert/strict';
import test from 'node:test';

import {
  bindVolume,
  commitFrame,
  firstAvailableFrame,
  materializeResult,
  readSurface,
  unpackFrame,
} from '../scripts/trajectory_webgpu/volume_frames.mjs';

test('unpackFrame maps wet-cell channels into the full volume grid', () => {
  const meta = {
    dims: [2, 1, 1],
    origin_m: [0, 0, 0],
    spacing_m: [1, 1, 1],
    velocity_scale_m_s: 2,
  };
  const run = bindVolume(meta, new Uint32Array([1]));
  const frame = unpackFrame(run, Float32Array.from([1, 2, 3, 4]), 0.5);
  assert.deepEqual([...frame.u], [0, 0, 0, 2, 4, 6]);
  assert.deepEqual([...frame.p], [0, 4]);
  assert.ok(Math.abs(frame.max - Math.sqrt(56)) < 1e-12);
  assert.equal(frame.timeS, 0.5);
});

test('commitFrame keeps only the newest hot frames when history exists', () => {
  const run = bindVolume({dims: [1, 1, 1], origin_m: [0, 0, 0], spacing_m: [1, 1, 1], velocity_scale_m_s: 1}, new Uint32Array([0]));
  run.history = {failed: false};
  commitFrame(run, {timeS: 0}, 0, {historySize: 2});
  commitFrame(run, {timeS: 1}, 1, {historySize: 2});
  commitFrame(run, {timeS: 2}, 2, {historySize: 2});
  assert.deepEqual([...run.frames.keys()], [1, 2]);
  assert.equal(run.latest, 2);
  assert.equal(firstAvailableFrame(run), 0);

  run.history.failed = true;
  assert.equal(firstAvailableFrame(run), 1);
});

test('materializeResult rebuilds frames from a reader', () => {
  const meta = {dims: [1, 1, 1], origin_m: [0, 0, 0], spacing_m: [1, 1, 1], velocity_scale_m_s: 1, times_s: [0, 0.1]};
  const run = materializeResult(meta, new Uint32Array([0]), index => Float32Array.from([index, 0, 0, 0]));
  assert.equal(run.recorded, true);
  assert.equal(run.frames.get(1).u[0], 1);
  assert.equal(firstAvailableFrame(run), 0);
  run.history = {failed: true};
  assert.equal(firstAvailableFrame(run), 0);
});

test('readSurface rejects coordinates outside the flow domain', () => {
  const bytes = new ArrayBuffer(84 + 50);
  const view = new DataView(bytes);
  view.setUint32(80, 1, true);
  // First vertex x is far outside [0, 1].
  view.setFloat32(96, 99, true);
  assert.throws(
    () => readSurface(bytes, {origin_m: [0, 0, 0], spacing_m: [1, 1, 1], dims: [1, 1, 1]}),
    /STL 与流场域坐标不一致/,
  );
});
