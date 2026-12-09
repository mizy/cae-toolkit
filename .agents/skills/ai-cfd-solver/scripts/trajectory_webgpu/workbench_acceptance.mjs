// @entry Exercise the AI workbench with both live browser inference paths.
import {mkdir, writeFile} from 'node:fs/promises';
import {dirname, resolve} from 'node:path';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';

const [url, prefixArgument] = process.argv.slice(2);
if (!url || !prefixArgument) {
  throw Error('Usage: node workbench_acceptance.mjs URL OUTPUT_PREFIX');
}
const prefix = resolve(prefixArgument);
await mkdir(dirname(prefix), {recursive: true});
const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({channel: 'chrome', headless: true});
const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
const issues = [];
const loadedGraphs = new Set();
const report = {format: 'ai-cfd-3d-workbench-acceptance-v3', browser: browser.version(), url, issues};
page.on('pageerror', error => issues.push({type: 'pageerror', message: error.stack || String(error)}));
page.on('console', message => {
  if (message.type() === 'error') issues.push({type: 'console', message: message.text()});
});
page.on('requestfailed', request => issues.push({
  type: 'requestfailed', url: request.url(), error: request.failure()?.errorText,
}));
page.on('response', response => {
  if (response.ok() && response.url().endsWith('.onnx')) {
    loadedGraphs.add(new URL(response.url()).pathname);
  }
  if (response.status() >= 400) issues.push({
    type: 'http', url: response.url(), status: response.status(),
  });
});
await page.addInitScript(() => {
  window.cfdUpdates = [];
  window.addEventListener('cfd-frame', event => {
    const view = window.cfdWorkbench;
    window.cfdUpdates.push({...event.detail, at: performance.now(), caseId: view.caseId,
      quantity: view.quantity, shown: view.frame, cutCells: view.cutCells,
      streamlineSegments: view.streamlineSegments, particles: view.particleCount});
  });
  if (!navigator.gpu) return;
  const request = navigator.gpu.requestAdapter.bind(navigator.gpu);
  navigator.gpu.requestAdapter = async (...args) => {
    const adapter = await request(...args);
    if (!adapter) return adapter;
    return new Proxy(adapter, {get(target, key) {
      const value = Reflect.get(target, key, target);
      if (key === 'requestDevice') return async (...parameters) => {
        const device = await value.apply(target, parameters);
        device.addEventListener('uncapturederror', event => {
          console.error('WebGPU validation error: ' + event.error.message);
        });
        return device;
      };
      return typeof value === 'function' ? value.bind(target) : value;
    }});
  };
});

async function ready(mode) {
  await page.waitForFunction(expected =>
    document.querySelector('#status').dataset.state === 'ready' &&
    window.cfdWorkbench?.mode === expected, mode, {timeout: 120000});
  return page.evaluate(() => structuredClone(window.cfdWorkbench));
}

async function viewState(match) {
  await page.waitForFunction(condition => Object.entries(condition).every(([name, value]) =>
    window.cfdWorkbench?.[name] === value), match, {timeout: 30000});
  return page.evaluate(() => structuredClone(window.cfdWorkbench));
}

async function screenshot(name) {
  await page.screenshot({path: prefix + '-' + name + '.png', animations: 'disabled'});
}

async function updates(caseId, quantity, from, to) {
  await page.waitForFunction(({caseId, quantity, to}) => window.cfdUpdates.some(event =>
    event.caseId === caseId && event.quantity === quantity && event.step === to),
  {caseId, quantity, to}, {timeout: 30000});
  const events = await page.evaluate(({caseId, quantity, from, to}) => window.cfdUpdates.filter(event =>
    event.caseId === caseId && event.quantity === quantity && event.step >= from && event.step <= to),
  {caseId, quantity, from, to});
  assert.deepEqual(events.map(event => event.step), Array.from({length: to - from + 1}, (_, i) => from + i));
  assert.ok(events.every(event => event.shown === event.step &&
    event.cutCells > 0 && event.streamlineSegments > 0 && event.particles > 0));
  const intervals = events.slice(1).map((event, i) => event.at - events[i].at);
  const statistics = values => {
    const sorted = [...values].sort((a, b) => a - b);
    return {p50: sorted[Math.ceil(sorted.length * .5) - 1], p95: sorted[Math.ceil(sorted.length * .95) - 1]};
  };
  return {
    events, updated_fields_per_s: intervals.length * 1000 / (events.at(-1).at - events[0].at),
    interval_ms: statistics(intervals), inference_ms: statistics(events.map(event => event.inferenceMs)),
    post_ms: statistics(events.map(event => event.postMs)),
  };
}

async function pause() {
  await page.locator('#play').click();
  await page.waitForFunction(() => document.querySelector('#status').textContent === '已暂停');
  return page.evaluate(() => window.cfdWorkbench.latestFrame);
}

async function nonblankCanvas() {
  for (let attempt = 0; attempt < 40; attempt++) {
    const png = await page.locator('#scene').screenshot({animations: 'disabled'});
    const colors = await page.evaluate(async encoded => {
      const raw = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
      const bitmap = await createImageBitmap(new Blob([raw], {type: 'image/png'}));
      const canvas = document.createElement('canvas');
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const context = canvas.getContext('2d');
      context.drawImage(bitmap, 0, 0);
      const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
      let visible = 0;
      for (let i = 0; i < pixels.length; i += 16) {
        if (Math.max(pixels[i], pixels[i + 1], pixels[i + 2]) > 90) visible++;
      }
      bitmap.close();
      return visible;
    }, png.toString('base64'));
    if (colors > 1500) return {visibleSamples: colors, sha256: createHash('sha256').update(png).digest('hex')};
    await page.waitForTimeout(250);
  }
  throw Error('The predicted 3D field did not render visible canvas pixels');
}

try {
  const open = performance.now();
  await page.goto(url, {waitUntil: 'domcontentloaded'});
  await page.waitForFunction(() => document.querySelector('#status').dataset.state === 'ready', null, {timeout: 120000});
  await page.locator('#mode button[data-value=transient]').click();
  report.transient = {initial: await ready('transient'), ready_ms: performance.now() - open};
  assert.ok(report.transient.initial.fluidPoints > 1000);
  assert.equal(report.transient.initial.adapter.vendor.toLowerCase(), 'apple');
  assert.equal(report.transient.initial.latestFrame, 0);
  assert.equal(await page.locator('#inspector').isVisible(), false);
  assert.equal(await page.locator('#mode').isVisible(), true);
  assert.equal(await page.locator('#play').isVisible(), true);
  assert.equal(await page.locator('#time').isVisible(), true);
  const layout = await page.evaluate(() => ({viewport: document.querySelector('.viewport').getBoundingClientRect().width,
    window: innerWidth}));
  assert.ok(layout.viewport >= layout.window - 2);
  await page.locator('#fullscreen').click();
  await page.waitForFunction(() => document.fullscreenElement?.id === 'workspace' ||
    document.querySelector('#workspace').classList.contains('full-viewport'));
  await page.locator('#inspector-toggle').click();
  assert.equal(await page.locator('#inspector').isVisible(), true);
  assert.equal(await page.locator('#correction').count(), 0);
  assert.equal(await page.locator('#play').isVisible(), true);
  await page.locator('#fullscreen').click();
  await page.waitForFunction(() => !document.fullscreenElement &&
    !document.querySelector('#workspace').classList.contains('full-viewport'));
  report.layout = {fullWidth: layout, fullscreenWithDock: true};
  await page.locator('#play').click();
  report.transient.speedRefresh = await updates('transient-0', 'speed', 10, 60);
  const paused = await pause();
  assert.equal(await page.locator('#play').textContent(), '继续推进');
  await page.waitForTimeout(450);
  const held = await page.evaluate(() => structuredClone(window.cfdWorkbench));
  assert.equal(held.latestFrame, paused);
  assert.equal(held.playing, false);
  assert.ok(held.timeS > .4 && held.particlesAnimated > 0);
  await page.locator('#frame').fill('8');
  report.transient.scrub = await viewState({frame: 8, latestFrame: paused, playing: false});
  await page.evaluate(() => { document.querySelectorAll('#inspector details').forEach(d => { d.open = true; }); });
  const probe = page.locator('#probe-result');
  const xyz = async values => {
    for (const [index, axis] of ['x', 'y', 'z'].entries()) await page.locator('#probe-' + axis).fill(String(values[index]));
  };
  await xyz([0.27, 0.21, 0.045]);
  assert.equal(await probe.getAttribute('data-state'), 'solid');
  await xyz([-1, 0.19, 0.045]);
  assert.equal(await probe.getAttribute('data-state'), 'outside');
  await xyz([0.55, 0.19, 0.045]);
  assert.equal(await probe.getAttribute('data-state'), 'fluid');
  const instantProbe = await probe.textContent();
  await page.locator('#time-average').check();
  const averaged = await viewState({frame: 8, fieldMode: 'average'});
  assert.equal(averaged.averageWindow.firstFrame, 0);
  assert.equal(averaged.averageWindow.lastFrame, 8);
  assert.ok(averaged.cutCells > 0 && averaged.streamlineSegments > 0);
  report.transient.probe = {instant: instantProbe, averaged: await probe.textContent(), window: averaged.averageWindow};
  assert.notEqual(report.transient.probe.averaged, instantProbe);
  await page.locator('#time-average').uncheck();
  await viewState({fieldMode: 'instantaneous'});
  assert.equal(await probe.textContent(), instantProbe);
  await page.locator('#quantity button[data-value=u]').click();
  await viewState({quantity: 'u'});
  assert.equal(await page.locator('#legend-title').textContent(), '轴向速度 · m/s');
  assert.equal(await page.locator('#color-ramp').evaluate(node => node.classList.contains('pressure')), true);
  for (const value of ['0', '1', '2']) {
    await page.locator('#axis button[data-value="' + value + '"]').click();
    const state = await viewState({axis: Number(value), quantity: 'u'});
    assert.ok(state.cutCells > 0);
  }
  report.transient.signedVelocity = await page.evaluate(() => structuredClone(window.cfdWorkbench));
  assert.deepEqual(report.transient.signedVelocity.range, [-1, 1]);
  await page.locator('#frame').fill(String(paused));
  const signedLatest = await viewState({frame: paused, quantity: 'u'});
  assert.deepEqual(signedLatest.range, report.transient.signedVelocity.range);
  await page.locator('#normal').click();
  await screenshot('transient-axial');
  await page.locator('#frame').fill('8');
  await viewState({frame: 8, quantity: 'u'});
  await page.locator('#quantity button[data-value=cp]').click();
  await viewState({quantity: 'cp'});
  for (const value of ['0', '1', '2']) {
    await page.locator('#axis button[data-value="' + value + '"]').click();
    const state = await viewState({axis: Number(value)});
    assert.ok(state.cutCells > 0);
  }
  report.transient.pressure = await page.evaluate(() => structuredClone(window.cfdWorkbench));
  await screenshot('transient-pressure');
  await page.locator('#play').click();
  report.transient.pressureRefresh = await updates('transient-0', 'cp', paused + 1, paused + 31);
  await page.waitForFunction(() => window.cfdWorkbench?.latestFrame >= 125);
  const pausedAgain = await pause();
  assert.equal((await viewState({latestFrame: pausedAgain})).historyFrames, pausedAgain + 1);
  assert.equal(Number(await page.locator('#frame').getAttribute('min')), 0);
  assert.match(await page.locator('#field-description').textContent(), /第 \d+ \/ \d+ 帧/);
  report.transient.pauseResume = {paused, held: held.latestFrame, scrubbed: 8,
    firstResumed: report.transient.pressureRefresh.events[0].step, pausedAgain};
  await page.locator('#frame').fill('20');
  await viewState({frame: 20, latestFrame: pausedAgain, playing: false});
  await page.locator('#lines').uncheck();
  await page.waitForFunction(() => window.cfdWorkbench?.streamlineSegments === 0);
  await page.locator('#lines').check();
  await page.waitForFunction(() => window.cfdWorkbench?.streamlineSegments > 0);
  for (const id of ['slice', 'body', 'particles', 'grid']) {
    const input = page.locator('#' + id);
    const prior = await input.isChecked();
    await input.setChecked(!prior);
    assert.equal(await input.isChecked(), !prior);
    await input.setChecked(prior);
  }
  await page.locator('#quantity button[data-value=speed]').click();
  await viewState({quantity: 'speed'});
  await page.locator('#normal').click();
  await page.locator('#fit').click();
  await page.locator('#particles').uncheck();
  report.transient.render = await nonblankCanvas();
  await screenshot('transient');
  const canvas = page.locator('#scene');
  const bounds = await canvas.boundingBox();
  const cx = bounds.x + bounds.width * .5, cy = bounds.y + bounds.height * .5;
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  await page.mouse.move(cx + 95, cy + 25, {steps: 8});
  await page.mouse.up();
  await page.waitForTimeout(500);
  report.transient.rotated = await nonblankCanvas();
  assert.notEqual(report.transient.rotated.sha256, report.transient.render.sha256);
  await screenshot('transient-rotated');
  await page.locator('#particles').check();
  await page.locator('#play').click();
  await page.waitForFunction(() => window.cfdWorkbench?.playing === true, {timeout: 15000});

  const switched = performance.now();
  await page.locator('#mode button[data-value=steady]').click();
  report.steady = {initial: await ready('steady'), switch_ms: performance.now() - switched};
  assert.ok(report.steady.initial.fieldDecodeMs > 0);
  assert.equal(report.steady.initial.fieldDecoderSha256, report.transient.initial.fieldDecoderSha256);
  await page.locator('#time-average').check();
  const steadyAverage = await viewState({mode: 'steady', fieldMode: 'average'});
  assert.deepEqual(steadyAverage.range, report.steady.initial.range);
  await page.locator('#time-average').uncheck();
  await viewState({fieldMode: 'instantaneous'});
  await page.locator('#quantity button[data-value=u]').click();
  const steadySigned = await viewState({quantity: 'u'});
  assert.deepEqual(steadySigned.range, [-0.02, 0.02]);
  assert.equal(report.steady.initial.frames, 1);
  assert.ok(report.steady.initial.fluidPoints > 1000);
  assert.equal(await page.locator('#timeline').isVisible(), false);
  assert.equal(await page.locator('#steady-note').isVisible(), true);
  await page.waitForFunction(() => window.cfdWorkbench?.particlesAnimated > 0, {timeout: 20000});
  const particleStart = await page.evaluate(() => window.cfdWorkbench.particlesAnimated);
  await page.waitForFunction(before => window.cfdWorkbench?.particlesAnimated > before, particleStart, {timeout: 15000});
  report.steady.motion = await page.evaluate(() => structuredClone(window.cfdWorkbench));
  assert.equal(report.steady.motion.frame, 0);
  await page.locator('#quantity button[data-value=cp]').click();
  await viewState({quantity: 'cp'});
  report.steady.render = await nonblankCanvas();
  await screenshot('steady-pressure');

  await page.locator('#case').selectOption('steady-1');
  await page.waitForFunction(() => document.querySelector('#status').dataset.state === 'ready' &&
    window.cfdWorkbench?.caseId === 'steady-1', {timeout: 120000});
  report.steady.secondCase = await page.evaluate(() => structuredClone(window.cfdWorkbench));
  report.steady.secondCaseRender = await nonblankCanvas();
  assert.equal(report.steady.secondCase.frames, 1);
  await screenshot('steady-plate');
  await page.locator('#mode button[data-value=transient]').click();
  report.transient.afterSteady = await ready('transient');
  await page.locator('#case').selectOption('transient-1');
  await page.waitForFunction(() => document.querySelector('#status').dataset.state === 'ready' &&
    window.cfdWorkbench?.caseId === 'transient-1', {timeout: 120000});
  report.transient.secondCase = await page.evaluate(() => structuredClone(window.cfdWorkbench));
  await page.locator('#play').click();
  report.transient.secondCaseRefresh = await updates('transient-1', 'alpha', 10, 40);
  // The two-phase case stops by itself at the end of its validated window.
  await page.waitForFunction(() => document.querySelector('#status').textContent === '已到验证时段末尾', null, {timeout: 30000});
  const secondPaused = await page.evaluate(() => window.cfdWorkbench.latestFrame);
  assert.equal(secondPaused, 40);
  await page.locator('#frame').fill('20');
  await viewState({frame: 20, latestFrame: secondPaused, playing: false});
  report.transient.secondCaseRender = await nonblankCanvas();
  await screenshot('transient-hex');
  await page.locator('#predict').click();
  report.transient.reset = await ready('transient');
  assert.equal(report.transient.reset.latestFrame, 0);
  assert.equal(report.transient.reset.playing, false);
  report.loadedGraphs = [...loadedGraphs].sort();
  assert.deepEqual(report.loadedGraphs, [
    '/field-decoder/decoder.onnx', '/steady/model/decoder.onnx', '/steady/model/encoder.onnx',
    '/transient/0/step.onnx', '/transient/1/step.onnx',
  ]);

  await page.setViewportSize({width: 390, height: 844});
  await page.waitForTimeout(200);
  const mobile = await page.evaluate(() => ({
    innerWidth: window.innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
    canvas: {width: document.querySelector('#scene').clientWidth,
      height: document.querySelector('#scene').clientHeight},
  }));
  assert.equal(await page.locator('#play').isVisible(), true);
  assert.equal(await page.locator('#time').isVisible(), true);
  assert.equal(await page.locator('#inspector').isVisible(), true);
  await page.locator('#inspector-toggle').click();
  assert.equal(await page.locator('#inspector').isVisible(), false);
  report.mobile = {...mobile, dockOpenedAndClosed: true};
  assert.ok(mobile.scrollWidth <= mobile.innerWidth);
  assert.ok(mobile.canvas.width > 0 && mobile.canvas.height > 0);
  await screenshot('mobile');
  assert.deepEqual(issues, []);
  report.status = 'passed';
} catch (error) {
  report.status = 'failed';
  report.error = error.stack ?? String(error);
  await screenshot('failure').catch(() => {});
  process.exitCode = 1;
} finally {
  await writeFile(prefix + '.json', JSON.stringify(report, null, 2) + '\n');
  await browser.close();
}
