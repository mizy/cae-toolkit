import assert from 'node:assert/strict';
import test from 'node:test';
import {loadSteadyReference, openResultArchive} from '../scripts/trajectory_webgpu/result_archive.mjs';
import {publishedResult} from '../scripts/trajectory_webgpu/result_catalog.mjs';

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
  await assert.rejects(loadSteadyReference(config, {...live, caseSha256: 'another-case'}, response), /几何或工况/);
  assert.deepEqual(calls, []);
  await assert.rejects(loadSteadyReference(config, {...live, indices: Uint32Array.of(3, 0)}, response), /采样/);
  assert.deepEqual(calls, ['/result/steady/wet-indices.u32']);
  const reference = await loadSteadyReference(config, live, response);
  assert.deepEqual([...reference.read(0)], [1, 2, 3, 4, 5, 6, 7, 8]);
});
