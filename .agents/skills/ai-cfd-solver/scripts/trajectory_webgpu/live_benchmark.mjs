// @entry Measure synchronized one-step inference and save selected frames for CFD scoring.
import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {parseArgs} from 'node:util';

const {positionals: [url, output], values} = parseArgs({allowPositionals: true, options: {
  'all-frames': {type: 'boolean'}, 'audit-feedback': {type: 'boolean'},
}});
if (!url || !output) {
  throw Error('Usage: node live_benchmark.mjs URL OUTPUT_DIR [--all-frames] [--audit-feedback]');
}
const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({channel: 'chrome', headless: true});
const page = await browser.newPage();
const errors = [];
page.on('pageerror', error => errors.push(String(error)));
page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
page.on('requestfailed', request => errors.push(request.url() + ': ' + request.failure()?.errorText));
page.on('response', response => { if (response.status() >= 400) errors.push(response.url() + ': ' + response.status()); });
const frames = values['all-frames']
  ? Array.from({length: 121}, (_, step) => step)
  : [0, 1, 2, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100, 120];
const cases = [];
try {
  const entry = new URL('/_benchmark', url).href;
  await page.route(entry, route => route.fulfill({
    contentType: 'text/html', body: '<!doctype html><title>CFD live timing</title>',
  }));
  await page.goto(entry);
  const {cases: {transient}, fieldDecoder} = await page.evaluate(async () => (await fetch('/workbench.json')).json());
  if (!fieldDecoder) throw Error('The benchmark requires the shared field decoder');
  for (const config of transient) {
    if (!config.physicalDecoderUrl) throw Error('Missing physical decoder for ' + config.name);
    const {snapshots, ...result} = await page.evaluate(async ({config, fieldDecoder, frames, auditFeedback}) => {
      const ort = await import('/ort/ort.webgpu.min.mjs');
      const {createRunner} = await import('/workbench/runtime.mjs');
      const {liveControls} = await import('/workbench/live_controls.mjs');
      const {loadSharedFieldDecoder} = await import('/workbench/shared_field_decoder.mjs');
      ort.env.wasm.wasmPaths = '/ort/';
      ort.env.wasm.numThreads = 1;
      ort.env.webgpu.powerPreference = 'high-performance';
      const adapter = await navigator.gpu.requestAdapter({powerPreference: 'high-performance'});
      if (!adapter || adapter.info.isFallbackAdapter) throw Error('Hardware WebGPU is required');
      const adapterInfo = {vendor: adapter.info.vendor, architecture: adapter.info.architecture};
      ort.env.webgpu.adapter = adapter;
      const loadStart = performance.now();
      const base = config.bundleUrl;
      const read = async name => {
        const response = await fetch(base + name);
        if (!response.ok) throw Error('Unable to fetch ' + name);
        return response;
      };
      const [manifest, view, inputBytes, wetBytes] = await Promise.all([
        read('manifest.json').then(r => r.json()),
        read('view.json').then(r => r.json()),
        read('input.f32').then(r => r.arrayBuffer()),
        read('wet-indices.u32').then(r => r.arrayBuffer()),
      ]);
      const input = new Float32Array(inputBytes);
      const split = manifest.sites * manifest.width;
      const timeline = liveControls(input.subarray(split), view.times_s);
      const initial = input.subarray(0, split);
      const requested = new Set(frames), snapshots = [], stepMs = [];
      frames = frames.filter(step => step <= (view.max_preview_steps ?? Infinity));
      const settings = {live: true, physicalDecoderUrl: config.physicalDecoderUrl};
      const bind = await loadSharedFieldDecoder(ort, fieldDecoder);
      const decode = bind(view, new Uint32Array(wetBytes));
      const runner = await createRunner(ort, base, manifest, settings);
      ort.env.webgpu.device.addEventListener('uncapturederror', event => console.error(event.error.message));
      const setupMs = performance.now() - loadStart;
      const capture = (step, field) => snapshots.push({step, time_s: timeline.time(step),
        bytes: new Uint8Array(field.buffer, field.byteOffset, field.byteLength).toBase64()});
      let firstFailure;
      const stateDigests = {};
      try {
        const resetStart = performance.now();
        const first = await decode((await runner.reset(initial)).field);
        const initialDecodeMs = performance.now() - resetStart;
        capture(0, first);
        for (let step = 1; step <= frames.at(-1); step++) {
          try {
            const started = performance.now();
            const field = await decode((await runner.advance(timeline.at(step))).field);
            stepMs.push(performance.now() - started);
            if (auditFeedback && (step === 2 || step === frames.at(-1))) stateDigests[step] = await runner.latentDigest();
            if (requested.has(step)) capture(step, field);
          } catch (error) {
            if (!String(error).includes('预测场出现非有限值')) throw error;
            firstFailure = {step, error: String(error)};
            break;
          }
        }
        function warmTimings(samples) {
          const sorted = samples.slice(5).sort((a, b) => a - b);
          const quantile = q => sorted[Math.ceil(q * sorted.length) - 1] ?? null;
          return {n: sorted.length, p50: quantile(.5), p95: quantile(.95)};
        }
        await runner.reset(initial);
        await runner.advance(timeline.at(1));
        await new Promise(resolve => setTimeout(resolve, 450));
        const resumed = await decode((await runner.advance(timeline.at(2))).field);
        const pauseResumeMatches = snapshots.find(frame => frame.step === 2)?.bytes ===
          new Uint8Array(resumed.buffer, resumed.byteOffset, resumed.byteLength).toBase64();
        let feedbackAudit;
        if (auditFeedback && !firstFailure) {
          // Skip intermediate readouts; identical states must also decode into identical fields.
          const alternate = await createRunner(ort, base, manifest, settings);
          try {
            await alternate.reset(initial, {decode: false});
            const fresh = {}, stepOnly = [], readOnly = [];
            let matchingDecodedField = false;
            for (let step = 1; step <= frames.at(-1); step++) {
              const result = await alternate.advance(timeline.at(step), {decode: false});
              stepOnly.push(result.total_ms);
              if (Object.hasOwn(stateDigests, step)) fresh[step] = await alternate.latentDigest();
              if (step === 2) {
                const field = await decode((await alternate.decode()).field);
                matchingDecodedField = field.every((value, i) => value === resumed[i]);
              }
            }
            if (Object.keys(stateDigests).some(step => stateDigests[step] !== fresh[step]) || !matchingDecodedField) {
              throw Error('The display/feedback independence check failed');
            }
            for (let sample = 0; sample < 25; sample++) {
              const started = performance.now();
              await decode((await alternate.decode()).field);
              readOnly.push(performance.now() - started);
            }
            feedbackAudit = {decoded_latent_sha256: stateDigests, alternate_latent_sha256: fresh,
              warm_step_without_decode_ms: warmTimings(stepOnly), warm_decode_and_readback_ms: warmTimings(readOnly),
              identical_decoded_field: matchingDecodedField};
          } finally {
            await alternate.dispose();
          }
        }
        return {
          id: config.id, name: config.name, adapter: adapterInfo, manifest, field_decoder_sha256: fieldDecoder.sha256,
          coordinate_projection_sha256: config.decoderSha256, feedback_audit: feedbackAudit, snapshots,
          setup_ms: setupMs, initial_decode_ms: initialDecodeMs, first_step_ms: stepMs[0],
          warm_step_ms: warmTimings(stepMs),
          step_ms: stepMs, first_failure: firstFailure ?? null, pause_resume_bitwise_match: pauseResumeMatches,
        };
      } finally {
        await runner.dispose();
      }
    }, {config, fieldDecoder, frames, auditFeedback: values['audit-feedback']});
    assert.equal(result.adapter.vendor.toLowerCase(), 'apple');
    assert.ok(result.pause_resume_bitwise_match);
    const caseDir = join(output, config.id);
    await mkdir(caseDir, {recursive: true});
    for (const {step, bytes} of snapshots) {
      await writeFile(join(caseDir, String(step).padStart(4, '0') + '.f32'), Buffer.from(bytes, 'base64'));
    }
    cases.push({...result, frames: snapshots.map(({step, time_s}) => ({step, time_s}))});
  }
  assert.deepEqual(errors, []);
} finally {
  await mkdir(output, {recursive: true});
  await writeFile(join(output, 'inference.json'), JSON.stringify({
    browser: browser.version(), url, cases, errors,
  }, null, 2) + '\n');
  await browser.close();
}
