import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';

test('the 3D scene tracks physical grid, frame, and selected field', async () => {
  const calls = {display: [], lines: [], particles: [], fit: 0, direction: []};
  const viewer = {
    display: value => calls.display.push(value),
    streamlines: (...args) => calls.lines.push(args),
    updateParticles: (...args) => calls.particles.push(args),
    fit: () => calls.fit++,
    setViewDirection: value => calls.direction.push(value),
    setProjection() {},
    setStandardView() {},
  };
  let streamlineCalls = 0;
  globalThis.__cfdSceneTest = {
    createVolumeScene: async () => viewer,
    createVolumeTracers: () => ({count: 4, advance: () => true}),
    volumeStreamlines: () => {
      streamlineCalls++;
      return [{pts: [[0, 0, 0], [1, 0, 0]], cell: 0}];
    },
  };
  const path = new URL('../scripts/trajectory_webgpu/field_scene.mjs', import.meta.url);
  let source = await readFile(path, 'utf8');
  source = source
    .replace("import {createVolumeScene} from '/lightweight/vendor/mz-3d-viewer/scene.js';",
      'const {createVolumeScene} = globalThis.__cfdSceneTest;')
    .replace("import {createVolumeTracers, volumeStreamlines} from '/lightweight/volume-tracers.js';",
      'const {createVolumeTracers, volumeStreamlines} = globalThis.__cfdSceneTest;');
  const {createFieldScene} = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
  const scene = await createFieldScene({clientWidth: 800}, null);
  const field = {
    dim: [2, 2, 2], meta: {spacing_m: [0.02, 0.03, 0.01], velocity_scale_m_s: 1},
    mask: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 1]),
    u: Float32Array.from({length: 24}, (_, i) => i % 3 === 0 ? 1 : 0),
    p: Float32Array.from({length: 8}, (_, i) => i),
    max: 1,
  };
  const options = {axis: 2, index: 0, quantity: 'cp', lines: true, particles: true, slice: true, body: true, grid: true};
  const first = scene.draw(field, options);
  assert.deepEqual(first.range, [0, 6]);
  assert.equal(first.cutCells, 4);
  assert.equal(first.streamlineSegments, 1);
  assert.deepEqual(calls.display[0].edges, [[0, .02, .04], [0, .03, .06], [0, .01, .02]]);
  assert.equal(calls.display[0].body.length, 6);
  assert.equal(calls.fit, 1);
  scene.draw(field, {...options, quantity: 'speed'});
  assert.equal(streamlineCalls, 1);
  assert.equal(calls.fit, 1);
  const next = {...field, p: Float32Array.from(field.p, value => value + 1)};
  assert.deepEqual(scene.draw(next, options).range, [1, 7]);
  assert.equal(streamlineCalls, 2);
  assert.deepEqual(scene.draw(next, {...options, quantity: 'u'}).range, [-1, 1]);
  assert.equal(streamlineCalls, 2);
  assert.equal(calls.fit, 1);
  assert.equal(scene.advanceParticles(.02), true);
  assert.equal(calls.particles.at(-1)[2], true);
  delete globalThis.__cfdSceneTest;
});
