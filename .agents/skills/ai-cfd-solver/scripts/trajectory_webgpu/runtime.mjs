// Volume rollout for a bound adaptive trajectory and fixed query coordinates.

const FLOAT_BYTES = Float32Array.BYTES_PER_ELEMENT;
const CONTROL_WIDTH = 6;
const CHANNEL_COUNT = 4;
const NOISE_SHAPE = [1, 16, CHANNEL_COUNT];
const VOF_CHANNELS = ['u_m_s', 'v_m_s', 'w_m_s', 'pressure_pa', 'water_fraction'];

function bundleUrl(base, name) {
  const root = new URL(base, globalThis.location?.href);
  if (!root.pathname.endsWith('/')) root.pathname += '/';
  return new URL(name, root);
}

async function sha256Hex(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(hash, value => value.toString(16).padStart(2, '0')).join('');
}

async function bundleBytes(base, name, digest) {
  const response = await fetch(bundleUrl(base, name));
  if (!response.ok) throw new Error('Unable to fetch ' + name + ': ' + response.status);
  const bytes = await response.arrayBuffer();
  if (await sha256Hex(bytes) !== digest) throw new Error('Bundle checksum mismatch for ' + name);
  return bytes;
}

function validSeed(seed) {
  return Number.isInteger(seed) && seed >= 0 && seed <= 0xFFFFFFFF;
}

async function loadPhysicalDecoder(base, path, manifest) {
  const url = bundleUrl(base, path);
  const response = await fetch(url);
  if (!response.ok) throw new Error('Unable to fetch physical decoder metadata: ' + response.status);
  const {format, model, sha256, checkpoint_sha256, case_sha256, points, width, noise, noise_shape, seed, sampler} =
    await response.json();
  const global = format === 'ai-cfd-global-coordinate-decoder-v1';
  const prior = format === 'ai-cfd-coordinate-prior-v1';
  if (
    (!global && !prior && format !== 'ai-cfd-physical-diffusion-decoder-v1') ||
    model !== (global ? 'basis.f32' : prior ? 'decoder_single.onnx' : 'decoder.onnx') ||
    typeof sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(sha256) ||
    !checkpoint_sha256 || checkpoint_sha256 !== manifest.checkpoint_sha256 ||
    !case_sha256 || case_sha256 !== manifest.case_sha256 ||
    points !== manifest.points || width !== manifest.width ||
    (global && (manifest.sites !== 1 || manifest.corners !== 1)) ||
    (!global && !prior && (sampler !== 'antithetic-ddim-mean-v1' || !validSeed(seed) ||
      noise !== 'fourier-coefficients-mulberry32-box-muller-v1' || !Array.isArray(noise_shape) ||
      noise_shape.length !== NOISE_SHAPE.length || !NOISE_SHAPE.every((size, i) => size === noise_shape[i])))
  ) throw new Error('Physical decoder metadata does not match the bound trajectory');
  const graph = await bundleBytes(new URL('.', url), model, sha256);
  if (global && graph.byteLength !== points * width * (manifest.channels?.length ?? CHANNEL_COUNT) * FLOAT_BYTES) {
    throw new Error('Invalid coordinate basis shape');
  }
  return {graph, seed, global, prior};
}

function modalVolumeSource({points, width}, channels) {
  if (channels === VOF_CHANNELS.length) return `
@group(0) @binding(0) var<storage, read> state: array<f32>;
@group(0) @binding(1) var<storage, read> basis: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if id.x >= ${points}u * 5u { return; }
  var value = 0.0;
  for (var mode = 0u; mode < ${width}u; mode++) {
    value += state[mode] * basis[mode * ${points}u * 5u + id.x];
  }
  output[id.x] = select(value, clamp(value, 0.0, 1.0), id.x % 5u == 4u);
}`;
  return `
@group(0) @binding(0) var<storage, read> state: array<f32>;
@group(0) @binding(1) var<storage, read> basis: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if id.x >= ${points}u { return; }
  var value = vec4f(0);
  for (var mode = 0u; mode < ${width}u; mode++) {
    value += state[mode] * basis[mode * ${points}u + id.x];
  }
  output[id.x] = value;
}`;
}

// The bound graph expands these coefficients using its fixed wet-cell coordinates.
export function physicalNoiseCoefficients(seed) {
  if (!validSeed(seed)) throw new TypeError('Expected an unsigned 32-bit physical decoder seed');
  let state = seed;
  // Mulberry32 followed by Box–Muller. Retain the same draw for every frame at this seed.
  function uniform() {
    state = (state + 0x6D2B79F5) >>> 0;
    let mixed = Math.imul(state ^ (state >>> 15), state | 1);
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 0x100000000;
  }
  const values = new Float32Array(NOISE_SHAPE[1] * CHANNEL_COUNT);
  for (let i = 0; i < values.length; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(1 - uniform()));
    const angle = 2 * Math.PI * uniform();
    values[i] = radius * Math.cos(angle);
    values[i + 1] = radius * Math.sin(angle);
  }
  return values;
}

function requireSize(values, length, label) {
  if (!(values instanceof Float32Array) || values.length !== length) {
    throw new TypeError('Expected ' + length + ' float32 entries for ' + label);
  }
}

function validateStep(control, label) {
  requireSize(control, CONTROL_WIDTH, label);
  if (!control.every(Number.isFinite) || !(control[CONTROL_WIDTH - 1] > 0)) {
    throw new TypeError('Expected finite step controls and a positive time increment for ' + label);
  }
}

// The fused kernel avoids materializing every frame's eight neighbor vectors.
function interpolationSource({frames, points, sites, width, corners}) {
  return `
@group(0) @binding(0) var<storage, read> states: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let channel = id.x;
  let point = id.y;
  let frame = id.z;
  if channel >= ${width}u || point >= ${points}u || frame >= ${frames}u { return; }
  let neighbors = point * ${corners}u;
  let frameBase = frame * ${sites * width}u;
  var value = 0.0;
  for (var corner = 0u; corner < ${corners}u; corner++) {
    let entry = neighbors + corner;
    value += weights[entry] * states[frameBase + indices[entry] * ${width}u + channel];
  }
  output[(frame * ${points}u + point) * ${width}u + channel] = value;
}`;
}

// @entry Build stable GPU buffers and ONNX sessions for one trajectory bundle.
export async function createRunner(ort, base, manifest, options = {}) {
  const {frames: bundleFrames, sites, width, points, corners, sha256} = manifest;
  if (
    manifest.format !== 'ai-cfd-bound-trajectory-webgpu-v1' ||
    ![bundleFrames, sites, width, points, corners].every(v => Number.isSafeInteger(v) && v > 0) ||
    bundleFrames < 2 || !sha256
  ) throw new Error('Invalid bound trajectory manifest');

  const {
    capture = true, sparse = true, fuseAttention = false, compact = false,
    foldReadout = sparse, logSeverityLevel = 2, live = false,
    physicalDecoderUrl, seed,
  } = options;
  const frames = live ? 1 : bundleFrames;
  const channelCount = manifest.channels?.length ?? CHANNEL_COUNT;
  const vof = channelCount === VOF_CHANNELS.length &&
    VOF_CHANNELS.every((channel, index) => manifest.channels[index] === channel);
  if (channelCount !== CHANNEL_COUNT && !vof) throw new Error('Invalid volume channels');
  const stateCount = sites * width;
  const stateBytes = stateCount * FLOAT_BYTES;
  const fieldBytes = frames * points * channelCount * FLOAT_BYTES;
  if (compact && (!sparse || fuseAttention)) throw new Error('Compact mode uses the sparse decoder and standard attention');
  if (foldReadout && !sparse) throw new Error('The folded decoder requires the sparse interpolator');
  if (live && !sparse) throw new Error('Live prediction requires the sparse interpolator');
  if (live && !physicalDecoderUrl) throw new Error('Live prediction requires a bound physical decoder');
  if (physicalDecoderUrl && !live) throw new Error('Physical decoding requires live prediction');
  const decoderFile = foldReadout ? 'decoder_folded.onnx' : sparse ? 'decoder_local_all.onnx' : 'decoder_all.onnx';
  const stepFile = compact ? 'step_compact.onnx' : fuseAttention ? 'step_fused.onnx' : 'step.onnx';
  const [{graph: decoderGraph, seed: defaultSeed, global, prior}, stepGraph] = await Promise.all([
    live ? loadPhysicalDecoder(base, physicalDecoderUrl, manifest) :
      bundleBytes(base, decoderFile, sha256[decoderFile]).then(graph => ({graph})),
    bundleBytes(base, stepFile, sha256[stepFile]),
  ]);
  const coefficients = live && !global && !prior ? physicalNoiseCoefficients(seed ?? defaultSeed) : null;
  if (vof && (!live || !global)) throw new Error('Water–air prediction requires a global live readout');
  const settings = {
    executionProviders: ['webgpu'], enableGraphCapture: capture, logSeverityLevel,
  };
  const sessions = [];
  const buffers = [];
  let running = false;
  let disposal;
  let finishPendingDisposal;
  function finishRun() {
    running = false;
    finishPendingDisposal?.();
    finishPendingDisposal = undefined;
  }
  function dispose() {
    disposal ??= (async () => {
      if (running) await new Promise(resolve => { finishPendingDisposal = resolve; });
      try {
        await Promise.all(sessions.splice(0).map(session => session.release()));
      } finally {
        for (const buffer of buffers.splice(0)) buffer.destroy();
      }
    })();
    return disposal;
  }

  try {
    const step = await ort.InferenceSession.create(new Uint8Array(stepGraph), settings);
    sessions.push(step);
    const decoder = global ? null : await ort.InferenceSession.create(new Uint8Array(decoderGraph), settings);
    if (decoder) sessions.push(decoder);
    const device = ort.env.webgpu.device;
    if (!device) throw new Error('The WebGPU provider did not expose a GPUDevice');
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    function allocate(label, bytes, usage = storage) {
      const size = Math.ceil(bytes / 16) * 16;
      if (
        size > device.limits.maxBufferSize ||
        ((usage & GPUBufferUsage.STORAGE) && size > device.limits.maxStorageBufferBindingSize)
      ) throw new Error(label + ' exceeds this device’s buffer limits');
      const buffer = device.createBuffer({label, size, usage});
      buffers.push(buffer);
      return buffer;
    }
    const input = allocate('CFD current state', stateBytes);
    const next = allocate('CFD next state', stateBytes);
    const control = allocate('CFD inlet and time interval', CONTROL_WIDTH * FLOAT_BYTES);
    const history = live ? next : allocate('CFD latent history', frames * stateBytes);
    const output = allocate('CFD decoded volume', fieldBytes);
    const readback = allocate('CFD volume readback', fieldBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const stateShape = [sites, width];
    const fromBuffer = (buffer, dims) => ort.Tensor.fromGpuBuffer(buffer, {dataType: 'float32', dims});
    const stepInputs = {
      state: fromBuffer(input, stateShape),
      control: fromBuffer(control, [CONTROL_WIDTH]),
    };
    const stepOutputs = {next_state: fromBuffer(next, stateShape)};
    const fieldOutput = {[live && !prior ? 'volume' : 'field']: fromBuffer(output, [frames, points, channelCount])};
    let decoderInputs = {states: fromBuffer(history, [frames, sites, width])};
    let pipeline, interpolation;

    if (global) {
      const basis = allocate('CFD coordinate basis', decoderGraph.byteLength);
      device.queue.writeBuffer(basis, 0, decoderGraph);
      const shader = device.createShaderModule({label: 'CFD modal field', code: modalVolumeSource(manifest, channelCount)});
      pipeline = await device.createComputePipelineAsync({
        layout: 'auto', compute: {module: shader, entryPoint: 'main'},
      });
      interpolation = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [history, basis, output].map((buffer, binding) => ({binding, resource: {buffer}})),
      });
    } else if (sparse) {
      const [indices, fractions] = await Promise.all(
        ['indices.i32', 'fractions.f32'].map(name => bundleBytes(base, name, sha256[name])),
      );
      const stencilBytes = points * corners * FLOAT_BYTES;
      if (indices.byteLength !== stencilBytes || fractions.byteLength !== stencilBytes) {
        throw new Error('Invalid coordinate stencil shape');
      }
      const indexBuffer = allocate('CFD fixed stencil indices', stencilBytes);
      const fractionBuffer = allocate('CFD fixed stencil fractions', stencilBytes);
      const local = allocate('CFD interpolated state', frames * points * width * FLOAT_BYTES);
      device.queue.writeBuffer(indexBuffer, 0, indices);
      device.queue.writeBuffer(fractionBuffer, 0, fractions);
      const shader = device.createShaderModule({
        label: 'CFD trilinear interpolation', code: interpolationSource({...manifest, frames}),
      });
      pipeline = await device.createComputePipelineAsync({
        layout: 'auto', compute: {module: shader, entryPoint: 'main'},
      });
      interpolation = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [history, indexBuffer, fractionBuffer, local].map((buffer, binding) => ({
          binding, resource: {buffer},
        })),
      });
      decoderInputs = {states: fromBuffer(local, [frames, points, width])};
    }
    if (coefficients) {
      const noise = allocate('CFD physical decoder Fourier noise', coefficients.byteLength);
      device.queue.writeBuffer(noise, 0, coefficients);
      decoderInputs.noise = fromBuffer(noise, NOISE_SHAPE);
    }

    async function afterGpuWork() {
      await device.queue.onSubmittedWorkDone();
      return performance.now();
    }

    function interpolate(encoder) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, interpolation);
      if (global) pass.dispatchWorkgroups(Math.ceil(points * (vof ? channelCount : 1) / 64));
      else pass.dispatchWorkgroups(Math.ceil(width / 64), points, frames);
      pass.end();
    }

    async function copyToHost(source, destination, bytes) {
      const copy = device.createCommandEncoder();
      copy.copyBufferToBuffer(source, 0, destination, 0, bytes);
      device.queue.submit([copy.finish()]);
      await destination.mapAsync(GPUMapMode.READ, 0, bytes);
      try {
        return destination.getMappedRange(0, bytes).slice(0);
      } finally {
        destination.unmap();
      }
    }

    async function readField() {
      return new Float32Array(await copyToHost(output, readback, fieldBytes));
    }

    if (live) {
      let initialized = false;
      let latentReadback;

      async function advanceState(values) {
        device.queue.writeBuffer(control, 0, values);
        const copy = device.createCommandEncoder();
        copy.copyBufferToBuffer(next, 0, input, 0, stateBytes);
        device.queue.submit([copy.finish()]);
        await step.run(stepInputs, stepOutputs);
      }

      async function readCurrentField() {
        if (pipeline) {
          const commands = device.createCommandEncoder();
          interpolate(commands);
          device.queue.submit([commands.finish()]);
        }
        if (decoder) await decoder.run(decoderInputs, fieldOutput);
        const field = await readField();
        if (!field.every(Number.isFinite)) throw new Error('预测场出现非有限值，已停止推进');
        return field;
      }

      async function liveOperation(operation, start = false) {
        if (running || disposal) throw new Error('Runner is busy or disposed');
        if (!start && !initialized) throw new Error('Reset the runner before reading or advancing');
        running = true;
        try {
          return await operation();
        } finally {
          finishRun();
        }
      }

      function update(data, start, {decode = true} = {}) {
        return liveOperation(async () => {
          const began = performance.now();
          if (start) {
            requireSize(data, stateCount, 'initial state');
            if (!data.every(Number.isFinite)) throw new TypeError('Expected a finite initial state');
            device.queue.writeBuffer(next, 0, data);
          } else {
            validateStep(data, 'control');
            initialized = false;
            await advanceState(data);
          }
          initialized = true;
          if (decode) {
            const field = await readCurrentField();
            return {field, total_ms: performance.now() - began};
          }
          await device.queue.onSubmittedWorkDone();
          return {total_ms: performance.now() - began};
        }, start);
      }

      return {
        reset: (initial, options) => update(initial, true, options),
        advance: (values, options) => update(values, false, options),
        decode: () => liveOperation(async () => {
          const began = performance.now();
          return {field: await readCurrentField(), total_ms: performance.now() - began};
        }),
        // Read back the recurrence buffer only when explicitly checking parity.
        latentDigest: () => liveOperation(async () => {
          latentReadback ??= allocate('CFD latent readback', stateBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
          return sha256Hex(await copyToHost(next, latentReadback, stateBytes));
        }),
        dispose,
      };
    }

    async function run(initial, controls, {measureStages = false} = {}) {
      requireSize(initial, stateCount, 'initial state');
      requireSize(controls, (frames - 1) * CONTROL_WIDTH, 'controls');
      if (running || disposal) throw new Error('Runner is busy or disposed');
      if (!controls.every((value, i) => Number.isFinite(value) &&
        (i % CONTROL_WIDTH !== CONTROL_WIDTH - 1 || value > 0))) {
        throw new TypeError('Expected finite step controls and positive time increments');
      }
      running = true;
      try {
        const start = performance.now();
        device.queue.writeBuffer(input, 0, initial);
        let copy = device.createCommandEncoder();
        copy.copyBufferToBuffer(input, 0, history, 0, stateBytes);
        device.queue.submit([copy.finish()]);
        for (let frame = 1; frame < frames; frame++) {
          const offset = (frame - 1) * CONTROL_WIDTH;
          device.queue.writeBuffer(control, 0, controls, offset, CONTROL_WIDTH);
          await step.run(stepInputs, stepOutputs);
          copy = device.createCommandEncoder();
          copy.copyBufferToBuffer(next, 0, history, frame * stateBytes, stateBytes);
          if (frame + 1 < frames) copy.copyBufferToBuffer(next, 0, input, 0, stateBytes);
          if (frame + 1 === frames && sparse) interpolate(copy);
          device.queue.submit([copy.finish()]);
        }
        const beforeDecode = performance.now();
        const stepFence = measureStages ? await afterGpuWork() : 0;
        await decoder.run(decoderInputs, fieldOutput);
        const beforeReadback = performance.now();
        const decoderFence = measureStages ? await afterGpuWork() : 0;
        const field = await readField();
        const end = performance.now();
        if (measureStages) {
          return {
            field,
            timings: {
              total_ms: end - start,
              advance_and_interpolate_ms: stepFence - start,
              decode_ms: decoderFence - stepFence,
              readback_ms: end - decoderFence,
            },
          };
        }
        return {
          field,
          timings: {
            total_ms: end - start, submit_steps_ms: beforeDecode - start,
            submit_decoder_ms: beforeReadback - beforeDecode, wait_readback_ms: end - beforeReadback,
          },
        };
      } finally {
        finishRun();
      }
    }
    return {run, dispose};
  } catch (error) {
    await dispose();
    throw error;
  }
}
