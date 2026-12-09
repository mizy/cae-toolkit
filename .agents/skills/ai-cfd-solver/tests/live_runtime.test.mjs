import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {createRunner, physicalNoiseCoefficients} from '../scripts/trajectory_webgpu/runtime.mjs';

const digest = data => createHash('sha256').update(data).digest('hex');
const base = 'https://cfd.test/bundle/';
const decoderUrl = 'physical/decoder.json';

function runtimeFixture(t) {
  const files = {
    'step.onnx': Uint8Array.of(1),
    'decoder_folded.onnx': Uint8Array.of(2),
    'indices.i32': new Int32Array([0, 1]),
    'fractions.f32': new Float32Array([1, 1]),
  };
  const physical = Uint8Array.of(3);
  const basis = new Float32Array([1,0,1,0,1,0,1,0,0,1,0,1,0,1,0,1]);
  const checkpoint_sha256 = 'a'.repeat(64), case_sha256 = 'b'.repeat(64);
  const manifest = {
    format: 'ai-cfd-bound-trajectory-webgpu-v1',
    frames: 3, sites: 2, width: 2, points: 2, corners: 1, checkpoint_sha256, case_sha256,
    sha256: Object.fromEntries(Object.entries(files).map(([name, data]) => [name, digest(Buffer.from(data.buffer))])),
  };
  const metadata = {
    format: 'ai-cfd-physical-diffusion-decoder-v1', model: 'decoder.onnx',
    sampler: 'antithetic-ddim-mean-v1',
    sha256: digest(physical), checkpoint_sha256, case_sha256, points: 2, width: 2,
    noise: 'fourier-coefficients-mulberry32-box-muller-v1', noise_shape: [1, 16, 4], seed: 42,
  };
  const requested = [], maps = [], calls = [];
  t.mock.method(globalThis, 'fetch', url => {
    const name = url.href.slice(base.length);
    requested.push(name);
    if (name === decoderUrl) return new Response(JSON.stringify(metadata));
    if (name === 'physical/decoder.onnx') return new Response(physical);
    if (name === 'physical/decoder_single.onnx') return new Response(files['decoder_folded.onnx']);
    if (name === 'physical/basis.f32') return new Response(basis);
    return files[name] ? new Response(files[name]) : new Response(null, {status: 404});
  });
  globalThis.GPUBufferUsage = {STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, MAP_READ: 8};
  globalThis.GPUMapMode = {READ: 1};
  t.after(() => { delete globalThis.GPUBufferUsage; delete globalThis.GPUMapMode; });

  const device = {
    limits: {maxBufferSize: 1e6, maxStorageBufferBindingSize: 1e6},
    queue: {
      writeBuffer: (buffer, offset, values, from = 0, length = values.length) => {
        const bytes = values instanceof ArrayBuffer ? new Uint8Array(values) :
          new Uint8Array(values.buffer, values.byteOffset + from * values.BYTES_PER_ELEMENT,
            length * values.BYTES_PER_ELEMENT);
        new Uint8Array(buffer.data).set(bytes, offset);
      },
      submit: commands => commands.flat().forEach(command => command()),
      async onSubmittedWorkDone() {},
    },
    createBuffer({size, label}) {
      const data = new ArrayBuffer(size);
      return {
        data, label,
        async mapAsync() { maps.push(label); },
        getMappedRange: (offset, length) => data.slice(offset, offset + length),
        unmap() {}, destroy() {},
      };
    },
    createShaderModule() {},
    async createComputePipelineAsync() { return {getBindGroupLayout() {}}; },
    createBindGroup: ({entries}) => entries.map(entry => entry.resource.buffer),
    createCommandEncoder() {
      const commands = [];
      return {
        finish: () => commands,
        copyBufferToBuffer: (from, offset, to, destination, length) => {
          commands.push(() => new Uint8Array(to.data).set(new Uint8Array(from.data, offset, length), destination));
        },
        beginComputePass() {
          let buffers;
          return {
            setPipeline() {},
            setBindGroup(_slot, entries) { buffers = entries; },
            dispatchWorkgroups() {},
            end() {
              commands.push(() => {
                const state = new Float32Array(buffers[0].data);
                if (buffers.length === 4) {
                  new Float32Array(buffers[3].data).set(state);
                } else {
                  const basis = new Float32Array(buffers[1].data);
                  const out = new Float32Array(buffers[2].data);
                  for (let i = 0; i < out.length; i++) out[i] = state[0] * basis[i] + state[1] * basis[i + out.length];
                }
              });
            },
          };
        },
      };
    },
  };
  const ort = {
    env: {webgpu: {device}},
    Tensor: {fromGpuBuffer: (buffer, {dims}) => ({buffer, dims, values: new Float32Array(buffer.data)})},
    InferenceSession: {
      async create([kind]) {
        return {
          async run(inputs, outputs) {
            calls.push(kind);
            if (kind === 1) {
              const {state, control} = inputs;
              outputs.next_state.values.set(state.values.map(value => value + control.values[0] * control.values[5]));
              return;
            }
            assert.equal(inputs.states.buffer.label, 'CFD interpolated state');
            const field = kind === 3 ? outputs.volume : outputs.field;
            if (kind === 3) assert.deepEqual(inputs.noise.dims, [1, 16, 4]);
            const {values} = inputs.states;
            for (let i = 0; i < field.values.length; i++) {
              const stateIndex = 2 * Math.floor(i / 4) + i % 2;
              field.values[i] = values[stateIndex] + (inputs.noise?.values[i] ?? 0);
            }
          },
          async release() {},
        };
      },
    },
  };
  return {manifest, metadata, ort, requested, maps, calls, basis};
}

test('live feedback uses one step and keeps seed and field readback outside the latent rollout', async t => {
  const {manifest, ort, requested, maps, calls} = runtimeFixture(t);
  const initial = Float32Array.of(0, 1, 2, 3);
  const first = Float32Array.of(1, 0, 0, 0, 0, .25);
  const second = Float32Array.of(2, 0, 0, 0, 0, .5);
  const options = {live: true, physicalDecoderUrl: decoderUrl};
  const run = await createRunner(ort, base, manifest, options);
  t.after(() => run.dispose());
  await assert.rejects(run.advance(first), /Reset the runner/);
  await run.reset(initial);
  await run.advance(first);
  const shown = (await run.advance(second)).field;
  assert.deepEqual(calls, [3, 1, 3, 1, 3]);
  assert.deepEqual(maps, Array(3).fill('CFD volume readback'));
  const latent = await run.latentDigest();
  assert.equal(latent, digest(Buffer.from(Float32Array.of(1.25, 2.25, 3.25, 4.25).buffer)));

  await run.reset(initial, {decode: false});
  await run.advance(first, {decode: false});
  await run.advance(second, {decode: false});
  assert.deepEqual(calls.slice(5), [1, 1]);
  assert.equal(maps.length, 4);
  assert.equal(await run.latentDigest(), latent);
  assert.deepEqual((await run.decode()).field, shown);
  assert.equal(await run.latentDigest(), latent);

  const reseeded = await createRunner(ort, base, manifest, {...options, seed: 43});
  t.after(() => reseeded.dispose());
  await reseeded.reset(initial, {decode: false});
  await reseeded.advance(first);
  assert.notDeepEqual((await reseeded.advance(second)).field, shown);
  assert.equal(await reseeded.latentDigest(), latent);
  assert.ok(!requested.includes('decoder_folded.onnx'));
});

test('live mode requires a physical decoder before any bundle requests', async t => {
  const {manifest, ort, requested} = runtimeFixture(t);
  manifest.sha256['decoder_single.onnx'] = digest(Uint8Array.of(2));
  await assert.rejects(createRunner(ort, base, manifest, {live: true}), /requires a bound physical decoder/);
  assert.deepEqual(requested, []);
});

test('a global readout consumes the live state without per-coordinate stencils', async t => {
  const {manifest, metadata, ort, requested, basis} = runtimeFixture(t);
  manifest.sites = 1;
  metadata.format = 'ai-cfd-global-coordinate-decoder-v1';
  metadata.model = 'basis.f32';
  metadata.sha256 = digest(Buffer.from(basis.buffer));
  const run = await createRunner(ort, base, manifest, {live: true, physicalDecoderUrl: decoderUrl});
  t.after(() => run.dispose());
  await run.reset(Float32Array.of(0, 1));
  const {field} = await run.advance(Float32Array.of(2, 0, 0, 0, 0, .5));
  assert.deepEqual(field, Float32Array.of(1, 2, 1, 2, 1, 2, 1, 2));
  assert.ok(!requested.includes('indices.i32') && !requested.includes('fractions.f32'));
});

test('the shared diffuser can consume a coordinate prior without invoking the bound diffuser', async t => {
  const {manifest, metadata, ort, requested, calls} = runtimeFixture(t);
  Object.assign(metadata, {format: 'ai-cfd-coordinate-prior-v1', model: 'decoder_single.onnx',
    sha256: manifest.sha256['decoder_folded.onnx']});
  const run = await createRunner(ort, base, manifest, {live: true, physicalDecoderUrl: decoderUrl});
  t.after(() => run.dispose());
  const {field} = await run.reset(Float32Array.of(0, 1, 2, 3));
  assert.deepEqual([...field], [0, 1, 0, 1, 2, 3, 2, 3]);
  assert.deepEqual(calls, [2]);
  assert.ok(!requested.includes('physical/decoder.onnx'));
});

test('batch runner keeps the folded decoder and complete trajectory output', async t => {
  const {manifest, ort, requested, calls} = runtimeFixture(t);
  const batch = await createRunner(ort, base, manifest);
  t.after(() => batch.dispose());
  const {field} = await batch.run(Float32Array.of(0, 1, 2, 3),
    Float32Array.of(1, 0, 0, 0, 0, .25, 2, 0, 0, 0, 0, .5));
  assert.equal(field.length, 3 * 2 * 4);
  assert.deepEqual(field.slice(16), Float32Array.of(1.25, 2.25, 1.25, 2.25, 3.25, 4.25, 3.25, 4.25));
  assert.deepEqual(calls, [1, 1, 2]);
  assert.ok(requested.includes('decoder_folded.onnx'));
});

test('physical live runner rejects a decoder bound to another case or noise contract', async t => {
  const {manifest, metadata, ort, requested} = runtimeFixture(t);
  const options = {live: true, physicalDecoderUrl: decoderUrl};
  metadata.case_sha256 = 'c'.repeat(64);
  await assert.rejects(createRunner(ort, base, manifest, options), /Physical decoder metadata does not match/);
  metadata.case_sha256 = manifest.case_sha256;
  metadata.sampler = 'single';
  await assert.rejects(createRunner(ort, base, manifest, options), /Physical decoder metadata does not match/);
  metadata.sampler = 'antithetic-ddim-mean-v1';
  metadata.noise_shape = [1, 2, 4];
  await assert.rejects(createRunner(ort, base, manifest, options), /Physical decoder metadata does not match/);
  assert.ok(!requested.includes('physical/decoder.onnx'));
});

test('decoder seeds generate repeatable Fourier coefficients', () => {
  const coefficients = physicalNoiseCoefficients(42);
  assert.equal(coefficients.length, 64);
  assert.ok(coefficients.every(Number.isFinite));
  assert.deepEqual(coefficients, physicalNoiseCoefficients(42));
  assert.notDeepEqual(coefficients, physicalNoiseCoefficients(43));
  assert.throws(() => physicalNoiseCoefficients(-1), /unsigned 32-bit/);
});
