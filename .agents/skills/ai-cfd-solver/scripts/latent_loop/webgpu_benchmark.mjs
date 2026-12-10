// @entry Check one shared step and query graph against native output on hardware WebGPU.
import assert from 'node:assert/strict';
import {readFile, writeFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {join, resolve, extname} from 'node:path';

const [folder, runtime] = process.argv.slice(2);
if (!folder || !runtime) throw Error('Usage: node webgpu_benchmark.mjs BUNDLE_DIR ORT_WEB_DIST');
const root = resolve(folder), ortRoot = resolve(runtime);
const bundle = JSON.parse(await readFile(join(root, 'bundle.json'), 'utf8'));
assert.equal(bundle.feedback, 'candidate');
const paths = new Map([
  ...['step.onnx', 'query.onnx'].map(name => ['/' + name, join(root, name)]),
  ...['ort.webgpu.min.mjs', 'ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm']
    .map(name => ['/ort/' + name, join(ortRoot, name)]),
]);
for (const {id, inputs} of bundle.cases) {
  for (const file of [...Object.values(inputs).map(x => x.file), 'expected.bin']) {
    const path = id + '/' + file;
    paths.set('/' + path, join(root, path));
  }
}
const mime = {'.mjs': 'text/javascript', '.wasm': 'application/wasm'};
const server = createServer(async (req, res) => {
  if (req.url === '/') return res.writeHead(200, {'content-type': 'text/html'}).end('<title>AI CFD WebGPU</title>');
  if (req.url === '/favicon.ico') return res.writeHead(204).end();
  const file = paths.get(req.url);
  if (!file) return res.writeHead(404).end();
  try {
    res.writeHead(200, {'content-type': mime[extname(file)] ?? 'application/octet-stream'}).end(await readFile(file));
  } catch {
    res.end();
  }
});
await new Promise(res => server.listen(0, '127.0.0.1', res));
const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({channel: 'chrome', headless: true});
const page = await browser.newPage();
const issues = [];
page.on('pageerror', error => issues.push({error: String(error)}));
page.on('console', message => { if (message.type() === 'error') issues.push({console: message.text()}); });
page.on('response', r => { if (r.status() >= 400) issues.push({status: r.status(), url: r.url()}); });
const report = {browser: browser.version(), checkpoint_sha256: bundle.checkpoint_sha256, issues};
try {
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  Object.assign(report, await page.evaluate(async bundle => {
    const ort = await import('/ort/ort.webgpu.min.mjs');
    const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
    if (!adapter || adapter.info.isFallbackAdapter) throw Error('Hardware WebGPU is required');
    ort.env.wasm.wasmPaths = '/ort/';
    ort.env.wasm.numThreads = 1;
    ort.env.webgpu.adapter = adapter;
    const options = {executionProviders: ['webgpu'], logSeverityLevel: 3};
    const began = performance.now();
    const preferredOutputLocation = {next_state: 'gpu-buffer', query_state: 'gpu-buffer'};
    if (bundle.correction_gate) preferredOutputLocation.confidence = 'gpu-buffer';
    const step = await ort.InferenceSession.create('/step.onnx', {
      ...options, preferredOutputLocation,
    });
    const read = await ort.InferenceSession.create('/query.onnx', options);
    const session_ms = performance.now() - began;
    const device = ort.env.webgpu.device;
    device.addEventListener('uncapturederror', e => console.error(e.error.message));
    const cases = [];
    const binary = async path => {
      const response = await fetch(path);
      if (!response.ok) throw Error('Missing ' + path);
      return response.arrayBuffer();
    };
    const ctor = {float32: Float32Array, int32: Int32Array, bool: Uint8Array};
    for (const item of bundle.cases) {
      const inputs = Object.fromEntries(await Promise.all(Object.entries(item.inputs).map(async ([key, desc]) =>
        [key, new ort.Tensor(desc.type, new ctor[desc.type](await binary('/' + item.id + '/' + desc.file)), desc.shape)])));
      const dynamic = Object.fromEntries(step.inputNames.map(name => [name, inputs[name]]));
      const staticQuery = Object.fromEntries(read.inputNames.filter(x => x !== 'state').map(name => [name, inputs[name]]));
      const expected = new Float32Array(await binary('/' + item.id + '/expected.bin'));
      const times = [];
      let state = inputs.state, field;
      const t0 = performance.now();
      for (let i = 0; i < item.steps + 5; i++) {
        if (i >= item.steps && item.steps === 1) {
          state.dispose();
          state = inputs.state;
        }
        const t = performance.now();
        const {
          next_state: candidate, query_state: corrected, confidence,
        } = await step.run({...dynamic, state});
        try {
          const {field: output} = await read.run({...staticQuery, state: corrected});
          try {
            await device.queue.onSubmittedWorkDone();
            const values = await output.getData();
            times.push(performance.now() - t);
            if (i + 1 === item.steps) field = new Float32Array(values);
          } finally {
            output.dispose();
          }
          if (state !== inputs.state) state.dispose();
          state = candidate;
        } finally {
          corrected.dispose();
          confidence?.dispose();
          if (state !== candidate) candidate.dispose();
        }
      }
      state.dispose();
      const sampled_ms = performance.now() - t0;
      const noise = new ort.Tensor('float32', inputs.noise.data.map(value => -value), inputs.noise.dims);
      const first = await step.run(dynamic);
      const second = await step.run({...dynamic, noise});
      let feedback_bitwise_equal, query_changes_with_noise, gate_range = null;
      try {
        const a = await first.next_state.getData();
        const b = await second.next_state.getData();
        feedback_bitwise_equal = a.every((value, i) => value === b[i]);
        const c = await first.query_state.getData();
        const d = await second.query_state.getData();
        query_changes_with_noise = c.some((value, i) => value !== d[i]);
        if (first.confidence) {
          const values = await first.confidence.getData();
          gate_range = {
            min: Math.min(...values),
            max: Math.max(...values),
            mean: values.reduce((sum, value) => sum + value, 0) / values.length,
          };
        }
      } finally {
        noise.dispose();
        for (const tensor of [...Object.values(first), ...Object.values(second)]) tensor.dispose();
      }
      for (const tensor of Object.values(inputs)) tensor.dispose();
      if (field.length !== expected.length) throw Error('Output shape mismatch');
      let max = 0, square = 0;
      for (let i = 0; i < field.length; i++) {
        const err = field[i] - expected[i];
        if (!Number.isFinite(err)) throw Error('Nonfinite WebGPU field');
        max = Math.max(max, Math.abs(err));
        square += err * err;
      }
      const warm = times.slice(-5).sort((a, b) => a - b);
      cases.push({id: item.id, parity_steps: item.steps, max_abs: max, rmse: Math.sqrt(square / field.length),
        first_ms: times[0], warm_p50_ms: warm[2], sampled_ms, feedback_bitwise_equal,
        query_changes_with_noise, gate_range});
    }
    await Promise.all([step.release(), read.release()]);
    return {adapter: {architecture: adapter.info.architecture, vendor: adapter.info.vendor},
      latent_feedback: 'candidate in gpu-buffer', session_ms, cases};
  }, bundle));
  assert.deepEqual(issues, []);
  assert.ok(report.cases.every(row => row.max_abs < .003 && row.feedback_bitwise_equal && row.query_changes_with_noise));
  console.log(JSON.stringify(report, null, 2));
} catch (error) {
  report.failure = String(error);
  throw error;
} finally {
  await writeFile(join(root, 'webgpu.json'), JSON.stringify(report, null, 2) + '\n');
  await browser.close();
  await new Promise(res => server.close(res));
}
