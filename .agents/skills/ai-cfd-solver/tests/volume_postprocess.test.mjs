import assert from 'node:assert/strict';
import test from 'node:test';
import {averageVolumeThrough, sampleVolumeCell} from '../scripts/trajectory_webgpu/volume_postprocess.mjs';

test('physical probe selects the enclosing cell with origin, spacing and solid mask', () => {
  const dim = [2, 2, 2], mask = new Uint8Array(8);
  const u = new Float32Array(24), p = new Float32Array(8);
  const meta = {origin_m: [-1, 2, 4], spacing_m: [0.5, 0.25, 1]};
  const field = {dim, mask, u, p, meta};
  u.set([2, -3, 4], 15);
  p[5] = -0.25;
  mask[6] = 1;
  assert.deepEqual(sampleVolumeCell(field, [-0.35, 2.10, 5.2]), {
    state: 'fluid', center: [-0.25, 2.125, 5.5], velocity: [2, -3, 4], cp: -0.25,
  });
  assert.deepEqual(sampleVolumeCell(field, [-0.7, 2.3, 5.2]), {state: 'solid'});
  assert.deepEqual(sampleVolumeCell(field, [0, 2.10, 5.2]), {state: 'outside'});
  assert.deepEqual(sampleVolumeCell(field, [-1.0001, 2.10, 5.2]), {state: 'outside'});
  assert.deepEqual(sampleVolumeCell(field, [NaN, 2.10, 5.2]), {state: 'empty'});
});

test('the retained window uses variable time intervals and averages vectors before speed', () => {
  const dim = [2, 2, 2], mask = new Uint8Array(8);
  const meta = {origin_m: [0, 0, 0], spacing_m: [1, 1, 1]};
  const makeFrame = (timeS, axial, pressure) => {
    const u = new Float32Array(24), p = new Float32Array(8);
    u.set([axial, 1, 0], 0);
    p[0] = pressure;
    return {meta, dim, mask, u, p, timeS};
  };
  const first = makeFrame(10, 3, 0);
  const middle = makeFrame(11, -3, 4);
  const last = makeFrame(14, 3, 8);
  const frames = new Map([[5, first], [6, middle], [7, last], [8, makeFrame(18, 100, 100)]]);
  const {field, window} = averageVolumeThrough(frames, 7);
  assert.deepEqual(window, {firstFrame: 5, lastFrame: 7, startS: 10, endS: 14});
  assert.deepEqual([...field.u.slice(0, 3)], [0, 1, 0]);
  assert.equal(field.max, 1);
  assert.equal(field.p[0], 5);
  assert.equal(field.mask, mask);
  assert.equal(middle.u[0], -3);
  assert.equal(averageVolumeThrough(frames, 5).field, first);
  assert.equal(averageVolumeThrough(new Map([[0, first]]), 0).field, first);
});
