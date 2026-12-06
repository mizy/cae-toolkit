// @entry Run one isolated hardware WebGPU trajectory benchmark in the browser.

const median = values => {
  const sorted = [...values].sort((a, b) => a - b);
  const i = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[i] : (sorted[i - 1] + sorted[i]) / 2;
};

function compare(actual, reference, truth, frames, points) {
  if (actual.length !== reference.length || actual.length !== truth.length) {
    throw new Error("Output shape differs from the reference and truth");
  }
  let maxAbs = 0, squared = 0;
  const perFrame = Array.from({length: frames}, () => ({max_abs: 0, squared: 0, mean_error: 0}));
  const channelSq = Array(4).fill(0), finalSq = Array(4).fill(0);
  for (let i = 0; i < actual.length; i++) {
    if (!Number.isFinite(actual[i])) throw new Error("Nonfinite prediction");
    const delta = actual[i] - reference[i];
    const error = actual[i] - truth[i];
    maxAbs = Math.max(maxAbs, Math.abs(delta));
    squared += delta * delta;
    const frame = Math.floor(i / (points * 4));
    perFrame[frame].max_abs = Math.max(perFrame[frame].max_abs, Math.abs(delta));
    perFrame[frame].squared += delta * delta;
    perFrame[frame].mean_error += delta;
    if (frame > 0) channelSq[i % 4] += error * error;
    if (frame === frames - 1) finalSq[i % 4] += error * error;
  }
  return {
    reference_max_abs: maxAbs,
    reference_rms: Math.sqrt(squared / actual.length),
    future_rmse: channelSq.map(x => Math.sqrt(x / ((frames - 1) * points))),
    final_rmse: finalSq.map(x => Math.sqrt(x / points)),
    per_frame: perFrame.map(row => ({
      max_abs: row.max_abs,
      rms: Math.sqrt(row.squared / (points * 4)),
      mean_error: row.mean_error / (points * 4),
    })),
  };
}

export async function benchmark({mode, rounds}) {
  const adapter = await navigator.gpu?.requestAdapter({
    powerPreference: "high-performance", forceFallbackAdapter: false,
  });
  if (!adapter || adapter.info.isFallbackAdapter) {
    throw new Error("Hardware WebGPU adapter unavailable");
  }
  const trace = {request_device: 0, submits: 0, buffers: 0, pipelines: 0};
  const tracedAdapter = new Proxy(adapter, {get(target, key) {
    const value = Reflect.get(target, key, target);
    if (key === "requestDevice") return async (...args) => {
      trace.request_device++;
      const device = await value.apply(target, args);
      for (const [owner, method, counter] of [
        [device.queue, "submit", "submits"],
        [device, "createBuffer", "buffers"],
        [device, "createComputePipeline", "pipelines"],
        [device, "createComputePipelineAsync", "pipelines"],
      ]) {
        if (!owner[method]) continue;
        const original = owner[method].bind(owner);
        owner[method] = (...values) => { trace[counter]++; return original(...values); };
      }
      return device;
    };
    return typeof value === "function" ? value.bind(target) : value;
  }});
  const moduleStart = performance.now();
  const ort = await import("/ort/ort.webgpu.min.mjs");
  const moduleMs = performance.now() - moduleStart;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.webgpu.adapter = tracedAdapter;
  const getBytes = async url => {
    const response = await fetch(url);
    if (!response.ok) throw Error(`Fetch ${url} returned ${response.status}`);
    return response.arrayBuffer();
  };
  const preparationStart = performance.now();
  const manifest = JSON.parse(new TextDecoder().decode(await getBytes("/bundle/manifest.json")));
  const [input, reference, truth] = await Promise.all([
    getBytes("/bundle/input.f32"), getBytes("/bundle/reference.f32"),
    getBytes("/bundle/truth.f32"),
  ]).then(parts => parts.map(buffer => new Float32Array(buffer)));
  const stateSize = manifest.sites * manifest.width;
  if (input.length !== stateSize + (manifest.frames - 1) * 6) {
    throw Error("Input state/control shape disagrees with manifest");
  }
  if (reference.length !== manifest.frames * manifest.points * 4) {
    throw Error("Reference shape disagrees with manifest");
  }
  const initial = input.slice(0, stateSize);
  const controls = input.slice(stateSize);
  const inputLoadMs = performance.now() - preparationStart;
  let runner;
  const sessionStart = performance.now();
  if (mode === "baseline") {
    const options = {executionProviders: ["webgpu"]};
    const step = await ort.InferenceSession.create("/bundle/step.onnx", options);
    const decoder = await ort.InferenceSession.create("/bundle/decoder.onnx", options);
    runner = {
      async run(state0, cs) {
        const values = new Float32Array(manifest.frames * manifest.points * 4);
        let state = state0;
        let stepMs = 0, decodeMs = 0;
        for (let i = 0; i < manifest.frames; i++) {
          if (i) {
            const start = performance.now();
            const output = await step.run({
              state: new ort.Tensor("float32", state, [manifest.sites, manifest.width]),
              control: new ort.Tensor("float32", cs.slice((i - 1) * 6, i * 6), [6]),
            });
            state = output.next_state.data;
            stepMs += performance.now() - start;
          }
          const start = performance.now();
          const decoded = await decoder.run({
            states: new ort.Tensor("float32", state, [1, manifest.sites, manifest.width]),
          });
          values.set(decoded.field.data, i * manifest.points * 4);
          decodeMs += performance.now() - start;
        }
        return {field: values, timings: {step_ms: stepMs, decode_ms: decodeMs}};
      },
      async dispose() { await step.release(); await decoder.release(); },
    };
  } else {
    const {createRunner} = await import("/runtime/runtime.mjs");
    runner = await createRunner(ort, "/bundle/", manifest, {
      capture: mode.endsWith("capture"),
      sparse: mode !== "dense", fuseAttention: mode === "fused" || mode === "fused-capture",
      compact: mode.startsWith("compact"),
      foldReadout: mode.startsWith("compact") || mode.startsWith("folded"),
    });
  }
  const sessionMs = performance.now() - sessionStart;
  const snapshot = () => ({...trace});
  async function once() {
    const before = snapshot();
    const start = performance.now();
    const result = await runner.run(initial, controls);
    await ort.env.webgpu.device.queue.onSubmittedWorkDone();
    const totalMs = performance.now() - start;
    return {
      total_ms: totalMs,
      stages: result.timings ?? null,
      trace_delta: Object.fromEntries(Object.keys(trace).map(k => [k, trace[k] - before[k]])),
      metrics: compare(result.field, reference, truth, manifest.frames, manifest.points),
    };
  }
  try {
    const first = await once();
    for (let i = 0; i < 3; i++) await once();
    const runs = [];
    for (let i = 0; i < rounds; i++) runs.push(await once());
    const synchronized = [];
    if (mode !== "baseline") {
      for (let i = 0; i < 3; i++) {
        const result = await runner.run(initial, controls, {measureStages: true});
        synchronized.push(result.timings);
      }
    }
    const stageNames = new Set(runs.flatMap(run => Object.keys(run.stages ?? {})));
    const times = runs.map(r => r.total_ms).sort((a, b) => a - b);
    return {
      mode, manifest, chrome_user_agent: navigator.userAgent,
      adapter: {
        vendor: adapter.info.vendor, architecture: adapter.info.architecture,
        device: adapter.info.device, description: adapter.info.description,
        isFallbackAdapter: adapter.info.isFallbackAdapter, features: [...adapter.features],
      },
      versions: ort.env.versions, module_ms: moduleMs, input_load_ms: inputLoadMs,
      session_ms: sessionMs, first, discarded_warmups: 3, warm: runs,
      warm_median_ms: median(times),
      warm_p95_ms: times[Math.ceil(.95 * times.length) - 1],
      warm_stage_medians_ms: Object.fromEntries([...stageNames].map(name =>
        [name, median(runs.map(r => r.stages[name]))])),
      synchronized_stage_medians_ms: synchronized.length
        ? Object.fromEntries(Object.keys(synchronized[0]).map(name =>
          [name, median(synchronized.map(r => r[name]))]))
        : null,
      trace,
    };
  } finally {
    await runner.dispose();
  }
}

// Run separately so verbose instrumentation never contaminates timed runs.
export async function audit() {
  const adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
  if (!adapter || adapter.info.isFallbackAdapter) throw Error("Hardware WebGPU adapter unavailable");
  const ort = await import("/ort/ort.webgpu.min.mjs");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.webgpu.adapter = adapter;
  ort.env.logLevel = "verbose";
  const events = [];
  ort.env.webgpu.profiling = {mode: "default", ondata: event => events.push(event)};
  const manifest = await (await fetch("/bundle/manifest.json")).json();
  const raw = new Float32Array(await (await fetch("/bundle/input.f32")).arrayBuffer());
  const stateSize = manifest.sites * manifest.width;
  const options = {executionProviders: ["webgpu"], logSeverityLevel: 0, logVerbosityLevel: 1};
  const sessions = {};
  for (const graph of ["step", "step_fused", "step_compact", "decoder", "decoder_all",
    "decoder_local_all", "decoder_folded"]) {
    console.log(`=== AUDIT SESSION ${graph} ===`);
    sessions[graph] = await ort.InferenceSession.create(`/bundle/${graph}.onnx`, options);
  }
  const summarize = async (label, feeds) => {
    const start = events.length;
    const output = await sessions[label].run(feeds);
    await ort.env.webgpu.device.queue.onSubmittedWorkDone();
    await new Promise(resolve => setTimeout(resolve, 200));
    const group = events.slice(start), types = {};
    let totalNs = 0;
    for (const event of group) {
      totalNs += Math.max(0, event.endTime - event.startTime);
      types[event.kernelType] = (types[event.kernelType] || 0) + 1;
    }
    Object.values(output).forEach(tensor => tensor.dispose());
    return {dispatches: group.length, gpu_kernel_ms: totalNs / 1e6, kernel_types: types};
  };
  const state = raw.slice(0, stateSize), control = raw.slice(stateSize, stateSize + 6);
  const stepFeeds = () => ({
    state: new ort.Tensor("float32", state, [manifest.sites, manifest.width]),
    control: new ort.Tensor("float32", control, [6]),
  });
  const runStep = await summarize("step", stepFeeds());
  const runFusedStep = await summarize("step_fused", stepFeeds());
  const runCompactStep = await summarize("step_compact", stepFeeds());
  const runDecoder = await summarize("decoder", {
    states: new ort.Tensor("float32", state, [1, manifest.sites, manifest.width]),
  });
  const batchedStates = new Float32Array(manifest.frames * stateSize);
  for (let i = 0; i < manifest.frames; i++) batchedStates.set(state, i * stateSize);
  const runDecoderAll = await summarize("decoder_all", {
    states: new ort.Tensor("float32", batchedStates,
      [manifest.frames, manifest.sites, manifest.width]),
  });
  const localFeeds = () => ({
    states: new ort.Tensor("float32",
      new Float32Array(manifest.frames * manifest.points * manifest.width),
      [manifest.frames, manifest.points, manifest.width]),
  });
  const runLocal = await summarize("decoder_local_all", localFeeds());
  const runFolded = await summarize("decoder_folded", localFeeds());
  for (const session of Object.values(sessions)) await session.release();
  return {
    timestamp_query_supported: adapter.features.has("timestamp-query"),
    kernels: {step: runStep, step_fused: runFusedStep, step_compact: runCompactStep,
      decoder: runDecoder, decoder_all: runDecoderAll, decoder_local_all: runLocal,
      decoder_folded: runFolded},
  };
}
