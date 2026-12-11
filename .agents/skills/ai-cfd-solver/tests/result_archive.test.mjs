import assert from 'node:assert/strict';
import test from 'node:test';
import {loadLiveReference, openResultArchive} from '../scripts/trajectory_webgpu/result_archive.mjs';
import {buildSceneCases, publishedResult} from '../scripts/trajectory_webgpu/result_catalog.mjs';

test('the published case exposes one AI field and its reference under stable names', () => {
  const manifest = {reference: 'openfoam', variants: ['openfoam', 'base', 'winner', 'trial'].map(id => ({id}))};
  const entry = {id: 'scene', name: '场景', prediction: 'winner', referenceName: 'OpenFOAM 参考'};
  const published = publishedResult(entry, manifest, 0);
  assert.equal(published.id, 'result-scene');
  assert.equal(published.reference, 'reference');
  assert.deepEqual(published.variants, [{id: 'ai', name: 'AI 预测'}, {id: 'reference', name: 'OpenFOAM 参考'}]);
  assert.deepEqual([...published.files], [['ai', 'winner'], ['reference', 'openfoam']]);
  assert.throws(() => publishedResult({...entry, prediction: 'openfoam'}, manifest, 0), /Invalid published result/);
  assert.throws(() => publishedResult({...entry, prediction: 'missing'}, manifest, 0), /Invalid published result/);
});

test('a trusted reference-only case can publish its solver name without claiming AI', () => {
  const manifest = {variants: [{id: 'flow360'}]};
  const entry = {id: 'windsor', name: 'Windsor', prediction: 'flow360', predictionName: 'Flow360 SST 场'};
  const published = publishedResult(entry, manifest, 0);
  assert.equal(published.reference, undefined);
  assert.deepEqual(published.variants, [{id: 'ai', name: 'Flow360 SST 场'}]);
  assert.deepEqual([...published.files], [['ai', 'flow360']]);
});

test('steady and startup archives can share one case while keeping independent data', () => {
  const steady = {id: 'channel', name: 'Channel', view: {times_s: [0]}};
  const startup = {id: 'channel-startup', sceneId: 'channel', name: 'Channel', view: {times_s: [0, .25]}};
  const other = {id: 'square', name: 'Square', view: {times_s: [0, .25]}};
  const scenes = buildSceneCases({result: [steady, startup, other]});
  assert.deepEqual(scenes.steady.map(scene => scene.id), ['channel']);
  assert.deepEqual(scenes.transient.map(scene => scene.id), ['channel', 'square']);
  assert.equal(scenes.steady[0].descriptor, steady);
  assert.equal(scenes.transient[0].descriptor, startup);
});

test('paired live modes share one catalogue entry and retain the published steady comparison', () => {
  const steady = {id: 'square-steady', referenceId: 'result-square'};
  const transient = {id: 'square-transient', sceneId: 'result-square'};
  const archive = {id: 'result-square', liveCase: steady, view: {times_s: [0]}};
  const scenes = buildSceneCases({result: [archive], steady: [steady], transient: [transient]});
  assert.deepEqual(scenes.steady.map(scene => scene.id), ['result-square']);
  assert.deepEqual(scenes.transient.map(scene => scene.id), ['result-square']);
  assert.equal(scenes.steady[0].descriptor, archive);
  assert.equal(scenes.transient[0].descriptor, transient);
  assert.ok(scenes.transient[0].aliases.includes(steady.id));
});

test('result variants share the original time axis and are cached independently', async () => {
  const config = {
    view: {times_s: [0, .2, .5]},
    root: '/result/0/', points: 1, reference: 'cfd',
    variants: [{id: 'cfd'}, {id: 'ai'}, {id: 'invalid'}],
  };
  const requests = [];
  const response = async url => {
    requests.push(url);
    const bytes = url.endsWith('.u32') ? Uint32Array.of(1) :
      url.endsWith('invalid.f32') ? Float32Array.of(0) :
      Float32Array.from({length: 12}, (_, i) => i + (url.endsWith('ai.f32') ? 1 : 0));
    return {arrayBuffer: async () => bytes.buffer};
  };
  const archive = await openResultArchive(config, response);
  const [cfd, ai] = await Promise.all([archive.load('cfd'), archive.load('ai')]);
  assert.deepEqual([...archive.indices], [1]);
  assert.deepEqual(archive.meta.times_s, [0, .2, .5]);
  assert.deepEqual([...cfd(2)], [8, 9, 10, 11]);
  assert.deepEqual([...ai(2)], [9, 10, 11, 12]);
  assert.equal(await archive.load('ai'), ai);
  await assert.rejects(archive.load('invalid'), /时间轴/);
  assert.deepEqual(requests, ['/result/0/wet-indices.u32', '/result/0/cfd.f32',
    '/result/0/ai.f32', '/result/0/invalid.f32']);
});

test('a steady comparison requires the same case, grid and ordered fluid cells', async () => {
  const meta = {dims: [2, 2, 2], origin_m: [0, 0, 0], spacing_m: [.01, .01, .01],
    times_s: [0], velocity_scale_m_s: .02, pressure_label: 'Cp'};
  const caseSha256 = 'test-case';
  const config = {view: {...meta, case_sha256: caseSha256}, points: 2, reference: 'cfd',
    root: '/result/steady/', variants: [{id: 'cfd'}]};
  const calls = [];
  const response = async url => {
    calls.push(url);
    const values = url.endsWith('.u32') ? Uint32Array.of(0, 3) : Float32Array.of(1, 2, 3, 4, 5, 6, 7, 8);
    return {arrayBuffer: async () => values.buffer};
  };
  const live = {caseSha256, meta, indices: Uint32Array.of(0, 3)};
  await assert.rejects(loadLiveReference(config, {...live, caseSha256: 'another-case'}, response), /几何或工况/);
  assert.deepEqual(calls, []);
  await assert.rejects(loadLiveReference(config, {...live, indices: Uint32Array.of(3, 0)}, response), /采样/);
  assert.deepEqual(calls, ['/result/steady/wet-indices.u32']);
  const reference = await loadLiveReference(config, live, response);
  assert.deepEqual([...reference.read(0)], [1, 2, 3, 4, 5, 6, 7, 8]);
});

test('a planar live comparison requires a bound archive, matching frames and the same surface', async () => {
  const id = 'result-cylinder';
  const meta = {planar: true, dims: [1, 1, 1], origin_m: [0, 0, 0], spacing_m: [.01, .01, .01],
    times_s: [2.4, 2.42], velocity_scale_m_s: 1, pressure_label: 'Cp'};
  const surface = Float32Array.of(0, .01, 0);
  const config = {id, view: meta, points: 1, reference: 'cfd', root: '/result/cylinder/',
    variants: [{id: 'cfd'}], surfaceUrl: '/result/cylinder/surface.stl'};
  const response = async url => ({arrayBuffer: async () => (url.endsWith('.u32') ? Uint32Array.of(0) :
    url.endsWith('.stl') ? surface : Float32Array.of(1, 2, 0, 4, 5, 6, 0, 8)).buffer});
  const readSurface = bytes => new Float32Array(bytes);
  const live = {referenceId: id, meta: {...meta, surface}, indices: Uint32Array.of(0)};
  await assert.rejects(loadLiveReference({...config, id: 'other-cylinder'}, live, response, readSurface), /几何或工况/);
  await assert.rejects(loadLiveReference(config, {...live, meta: {...live.meta, times_s: [2.4, 2.43]}}, response, readSurface), /采样/);
  await assert.rejects(loadLiveReference(config, {...live, meta: {...live.meta, surface: Float32Array.of(.01, .01, 0)}},
    response, readSurface), /轮廓/);
  const reference = await loadLiveReference(config, live, response, readSurface);
  assert.deepEqual([...reference.read(1)], [5, 6, 0, 8]);
});

test('a steady prediction can explicitly use the time-weighted mean from the matched transient archive', async () => {
  const meta = {dims: [1, 1, 1], origin_m: [0, 0, 0], spacing_m: [1, 1, 1],
    times_s: [1, 2, 4], velocity_scale_m_s: 1, pressure_label: 'Cp'};
  const config = {id: 'result-cylinder', view: meta, points: 1, reference: 'cfd', root: '/result/cylinder/',
    variants: [{id: 'cfd'}]};
  const response = async path => ({arrayBuffer: async () => path.endsWith('u32') ? Uint32Array.of(0).buffer :
    Float32Array.of(0, 0, 0, 0, 2, 0, 0, 1, 6, 0, 0, 4).buffer});
  const live = {referenceId: config.id, meta: {...meta, times_s: [0]}, indices: Uint32Array.of(0)};
  await assert.rejects(loadLiveReference(config, live, response), /采样/);
  const mean = await loadLiveReference(config, {...live, referenceAverage: true}, response);
  assert.deepEqual(mean.meta.times_s, [0]);
  assert.deepEqual([...mean.read(0)], [3, 0, 0, Math.fround(5.5 / 3)]);
});
