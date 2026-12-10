import assert from 'node:assert/strict';
import test from 'node:test';
import {openLatentCase} from '../scripts/trajectory_webgpu/latent_live.mjs';
import {streamwiseFluxDeviation} from '../scripts/trajectory_webgpu/volume_postprocess.mjs';

class Tensor {
  constructor(type, data, dims) {Object.assign(this, {type, data, dims});}
  dispose() {this.disposed = true;}
}

test('the workbench feeds candidates back and uses refined states for display', async () => {
  const state = value => new Tensor('float32', Float32Array.of(value), [1]);
  const feedback = [], queryStates = [], confidence = [];
  const step = {async run({state: previous}) {
    feedback.push(previous.data[0]);
    const gate = state(.5);
    confidence.push(gate);
    return {next_state: state(previous.data[0] + 1), query_state: state(20 + previous.data[0]), confidence: gate};
  }};
  const query = {async run({state: refined}) {
    const value = refined.data[0];
    queryStates.push(value);
    return {field: new Tensor('float32', Float32Array.of(value, 2, 3, 4, 5), [1, 5])};
  }};
  const values = {state: Float32Array.of(0), static: Float32Array.of(0), ids: Int32Array.of(0), weights: Float32Array.of(1)};
  const inputs = Object.fromEntries(Object.entries(values).map(([file]) =>
    [file, {file, shape: file === 'state' ? [1] : [1, 1], type: file === 'ids' ? 'int32' : 'float32'}]));
  const response = async path => ({arrayBuffer: async () =>
    (path === 'wet-indices.u32' ? Uint32Array.of(0) : values[path]).buffer});
  const config = {view: {times_s: [2.4]}, latent: {root: '', inputs, points: 1, seconds: .02,
    steady: false, velocity_frame: [[0, -1, 0], [1, 0, 0], [0, 0, 1]]}};
  const runner = await openLatentCase({Tensor}, {step, query}, config, response);
  const vector = ({field}) => Array.from(field);
  assert.deepEqual(vector(await runner.predict()), [2, -0, 3, 4]);
  assert.deepEqual(vector(await runner.advance()), [2, -20, 3, 4]);
  assert.deepEqual(vector(await runner.advance()), [2, -21, 3, 4]);
  await runner.predict();
  await runner.advance();
  assert.ok(confidence.every(item => item.disposed));
  runner.dispose();
  const steady = await openLatentCase({Tensor}, {step, query},
    {...config, latent: {...config.latent, steady: true}}, response);
  assert.deepEqual(vector(await steady.predict()), [2, -20, 3, 4]);
  steady.dispose();
  assert.deepEqual(feedback, [0, 1, 0, 0]);
  assert.deepEqual(queryStates, [0, 20, 21, 0, 20, 20]);
  assert.ok(confidence.every(item => item.disposed));
});

test('flux uses the declared high-Y inlet for flow in the negative Y direction', () => {
  const field = Float32Array.of(0, -1, 0, 0, 0, -1, 0, 0, 0, -2, 0, 0, 0, -2, 0, 0);
  assert.equal(streamwiseFluxDeviation(field, [0, 1, 2, 3], {dims: [2, 2, 1], inlet_axis: 1, inlet_sign: -1}), .5);
});
