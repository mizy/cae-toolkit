import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {volumeMesh} from '../../lightweight-cfd/web/vof-surface.js';
import {createStlSlices, exteriorSamplingWeights} from '../../lightweight-cfd/web/volume-stl-slice.js';

test('the 3D scene tracks physical grid, frame, and selected field', async () => {
  const calls = {display: [], lines: [], particles: [], fit: 0, direction: [], surface: []};
  const viewer = {
    display: value => calls.display.push(value),
    streamlines: (...args) => calls.lines.push(args),
    updateParticles: (...args) => calls.particles.push(args),
    fit: () => calls.fit++,
    setBackground() {},
    setSurface: value => calls.surface.push(value),
    setViewDirection: value => calls.direction.push(value),
    setProjection() {},
    setStandardView() {},
  };
  let streamlineCalls = 0;
  globalThis.__cfdSceneTest = {
    createVolumeScene: async () => viewer,
    volumeMesh,
    createStlSlices,
    exteriorSamplingWeights,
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
      'const {createVolumeTracers, volumeStreamlines} = globalThis.__cfdSceneTest;')
    .replace("import {volumeMesh} from '/lightweight/vof-surface.js';",
      'const {volumeMesh} = globalThis.__cfdSceneTest;')
    .replace("import {createStlSlices, exteriorSamplingWeights} from '/lightweight/volume-stl-slice.js';",
      'const {createStlSlices, exteriorSamplingWeights} = globalThis.__cfdSceneTest;');
  source = source.replace("'./field_values.mjs'", JSON.stringify(new URL('./field_values.mjs', path).href));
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
  const [left, right] = calls.display[0].cut;
  assert.equal(left.fills[1], right.fills[0]);
  assert.notEqual(left.fills[0], left.fills[1]);
  assert.equal(first.streamlineSegments, 1);
  assert.deepEqual(calls.display[0].edges, [[0, .02, .04], [0, .03, .06], [0, .01, .02]]);
  assert.equal(calls.display[0].body.length, 6);
  assert.equal(calls.fit, 1);
  scene.draw(field, {...options, quantity: 'speed'});
  assert.equal(streamlineCalls, 1);
  assert.equal(calls.fit, 1);
  const next = {...field, p: Float32Array.from(field.p, value => value + 1)};
  assert.deepEqual(scene.draw(next, options).range, [1, 7]);
  assert.deepEqual(scene.draw(next, {...options, scaleField: field}).range, [0, 6]);
  assert.deepEqual(scene.draw(next, {...options, scaleField: field, reference: field}).range, [-1, 1]);
  assert.equal(streamlineCalls, 2);
  assert.deepEqual(scene.draw(next, {...options, quantity: 'u'}).range, [-1, 1]);
  assert.deepEqual(scene.draw(next, {...options, quantity: 'omega_z'}).range, [-20, 20]);
  assert.deepEqual(scene.draw(next, {...options, quantity: 'w'}).range, [-.3, .3]);
  assert.equal(streamlineCalls, 2);
  scene.draw(next, {...options, sliceOpacity: .52, lineDensity: 1.5});
  assert.equal(calls.display.at(-1).sliceOpacity, .52);
  assert.equal(streamlineCalls, 3);
  assert.equal(calls.fit, 1);
  assert.equal(scene.advanceParticles(.02), true);
  assert.equal(calls.particles.at(-1)[2], true);
  const phase = {...field, alpha: new Float32Array([1, 1, .2, .2, 1, 1, .2, .2])};
  assert.deepEqual(scene.draw(phase, {...options, quantity: 'alpha'}).range, [0, 1]);
  assert.ok(scene.draw(phase, {...options, quantity: 'interface'}).interfacePolygons > 0);

  // A source body with edges between model grid lines replaces the voxel outline.
  const vertices = Array.from({length: 8}, (_, i) =>
    [.006, .006, .002].map((v, axis) => i & (1 << axis) ? [.019, .020, .008][axis] : v));
  const faces = [[0,2,3,1], [4,5,7,6], [0,1,5,4], [2,6,7,3], [0,4,6,2], [1,3,7,5]];
  const surface = Float32Array.from(faces.flatMap(([a,b,c,d]) => [a,b,c,a,c,d].flatMap(i => vertices[i])));
  const exact = {...field, meta: {...field.meta, surface}};
  const receipt = scene.draw(exact, options);
  const display = calls.display.at(-1);
  assert.equal(receipt.solidTriangles, 12);
  assert.ok(receipt.sliceContourSegments > 0);
  assert.deepEqual(calls.surface, [surface]);
  assert.equal(display.body.length, 0);
  assert.equal(display.visible.surface, true);
  assert.ok(display.cut.some(part => part.pts.some(([x, y]) => x % 1 !== 0 && y % 1 !== 0)));
  assert.ok(display.cut.every(part => part.fills.length === part.pts.length && part.fills.every(Boolean)));
  scene.draw(exact, {...options, body: false});
  assert.equal(calls.surface.length, 1);
  assert.equal(calls.display.at(-1).visible.surface, false);
  delete globalThis.__cfdSceneTest;
});
