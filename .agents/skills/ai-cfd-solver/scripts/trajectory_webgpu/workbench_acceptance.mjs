// @entry Exercise the shared latent AI workbench and archived result playback.
import {createHash} from 'node:crypto';
import {mkdir, writeFile} from 'node:fs/promises';
import {dirname, resolve} from 'node:path';
import assert from 'node:assert/strict';

const [urlArgument, prefixArgument] = process.argv.slice(2);
if (!urlArgument || !prefixArgument) {
  throw Error('Usage: node workbench_acceptance.mjs URL OUTPUT_PREFIX');
}
const url = urlArgument.replace(/\/$/, '');
const prefix = resolve(prefixArgument);
await mkdir(dirname(prefix), {recursive: true});

const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({channel: 'chrome', headless: true});
const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
const issues = [];
const warnings = [];
const loadedGraphs = new Set();
const report = {
  format: 'ai-cfd-3d-workbench-acceptance-v4',
  browser: browser.version(),
  url,
  issues,
  warnings,
};

page.on('pageerror', error => issues.push({type: 'pageerror', message: error.stack || String(error)}));
page.on('console', message => {
  if (message.type() !== 'error') return;
  const text = message.text();
  const plain = text.replace(/\x1b\[[0-9;]*m/g, '');
  if (plain.includes('[W:onnxruntime:')) warnings.push({type: 'onnxruntime', message: plain});
  else issues.push({type: 'console', message: text});
});
page.on('requestfailed', request => issues.push({
  type: 'requestfailed',
  url: request.url(),
  error: request.failure()?.errorText,
}));
page.on('response', response => {
  if (response.ok() && response.url().endsWith('.onnx')) {
    loadedGraphs.add(new URL(response.url()).pathname);
  }
  if (response.status() >= 400) {
    issues.push({type: 'http', url: response.url(), status: response.status()});
  }
});
await page.addInitScript(() => {
  window.cfdUpdates = [];
  window.addEventListener('cfd-frame', event => {
    window.cfdUpdates.push({
      ...event.detail,
      at: performance.now(),
      caseId: window.cfdWorkbench?.caseId,
      shown: window.cfdWorkbench?.frame,
    });
  });
});

async function screenshot(name) {
  await page.screenshot({path: prefix + '-' + name + '.png', animations: 'disabled'});
}

async function ready(match) {
  await page.waitForFunction(expected => {
    const view = window.cfdWorkbench;
    return document.querySelector('#status')?.dataset.state === 'ready' &&
      view && Object.entries(expected).every(([key, value]) => view[key] === value);
  }, match, {timeout: 120000});
  return page.evaluate(() => structuredClone(window.cfdWorkbench));
}

async function nonblankCanvas() {
  for (let attempt = 0; attempt < 40; attempt++) {
    const png = await page.locator('#scene').screenshot({animations: 'disabled'});
    const visible = await page.evaluate(async encoded => {
      const raw = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
      const bitmap = await createImageBitmap(new Blob([raw], {type: 'image/png'}));
      const canvas = document.createElement('canvas');
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const context = canvas.getContext('2d');
      context.drawImage(bitmap, 0, 0);
      const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
      let count = 0;
      for (let index = 0; index < pixels.length; index += 16) {
        if (Math.max(pixels[index], pixels[index + 1], pixels[index + 2]) > 90) count++;
      }
      bitmap.close();
      return count;
    }, png.toString('base64'));
    if (visible > 1500) {
      return {visibleSamples: visible, sha256: createHash('sha256').update(png).digest('hex')};
    }
    await page.waitForTimeout(250);
  }
  throw Error('The 3D field did not render visible canvas pixels');
}

try {
  await page.goto(url + '/', {waitUntil: 'domcontentloaded'});
  await page.waitForFunction(() => document.querySelectorAll('#case-groups .case-card').length > 0);
  assert.equal(await page.locator('#workspace-page').isHidden(), true);
  report.home = {
    libraryButtons: await page.locator('#catalogue-link').count(),
    cards: await page.locator('#case-groups .case-card').count(),
    groups: await page.locator('#case-groups .case-group').count(),
    categories: await page.locator('#case-category option').count(),
  };
  assert.ok(report.home.categories > 2);
  await page.selectOption('#case-category', {label: '可打开的案例'});
  report.home.filteredCards = await page.locator('#case-groups .case-card').count();
  assert.ok(report.home.filteredCards > 0 && report.home.filteredCards < report.home.cards);
  await page.selectOption('#case-category', '');
  await screenshot('home');

  const firstCard = page.locator('#case-groups .case-card').first();
  const firstHref = await firstCard.getAttribute('href');
  assert.match(firstHref, /\?scene=|\?preset=/);
  await firstCard.click();
  await page.waitForLoadState('domcontentloaded');
  if (firstHref.includes('?preset=')) {
    await page.waitForSelector('.case-detail');
  } else {
    await page.waitForSelector('#workspace-page:not([hidden])');
  }
  report.home.entry = firstHref;

  await page.goto(url + '/?mode=transient&case=comsol-001', {waitUntil: 'domcontentloaded'});
  const transient = await ready({caseId: 'comsol-001', mode: 'transient', latestFrame: 0});
  report.transient = {initial: transient};
  assert.ok(transient.fluidPoints > 1000);
  assert.equal(transient.adapter.vendor.toLowerCase(), 'apple');
  assert.equal(transient.checkpointSha256.length, 64);
  assert.equal(transient.stepSha256.length, 64);
  assert.equal(transient.querySha256.length, 64);
  assert.equal(transient.correctionGate, 'soft-confidence-v1');
  assert.ok(Math.abs(transient.gateScale - .6) < 1e-6);
  assert.equal(await page.locator('#mode').isVisible(), true);
  assert.equal(await page.locator('#play').isVisible(), true);
  assert.equal(await page.locator('#time').isVisible(), true);
  assert.equal(await page.locator('.field-tools [data-dock]').count(), 5);
  await page.locator('[data-dock="case"]').click();
  assert.equal(await page.locator('#dock-case').isVisible(), true);
  await page.locator('[data-dock="solve"]').click();
  assert.equal(await page.locator('#dock-case').isVisible(), false);
  assert.equal(await page.locator('#dock-solve').isVisible(), true);
  await page.locator('#dock-solve [data-dock-close]').click();
  assert.equal(await page.locator('#dock-solve').isVisible(), false);
  report.transient.shell = await page.evaluate(() => ({
    caseTitle: document.querySelector('#case-name')?.textContent,
    kicker: document.querySelector('#case-kicker')?.textContent,
    dockButtons: [...document.querySelectorAll('.field-tools [data-dock]')].map(button => button.textContent),
    stats: [...document.querySelectorAll('.stats small')].map(label => label.textContent),
  }));
  report.transient.render = await nonblankCanvas();
  await screenshot('transient');

  await page.locator('#play').click();
  await page.waitForFunction(() => window.cfdWorkbench?.latestFrame >= 3, {timeout: 60000});
  await page.locator('#play').click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent === '已暂停', {timeout: 30000});
  const paused = await ready({caseId: 'comsol-001', playing: false});
  const eventsAtPause = await page.evaluate(() => window.cfdUpdates.length);
  assert.ok(paused.latestFrame >= 3);
  assert.equal(paused.historyFrames, paused.latestFrame + 1);
  report.transient.rollout = {
    latestFrame: paused.latestFrame,
    historyFrames: paused.historyFrames,
    events: await page.evaluate(() => window.cfdUpdates.map(({step, inferenceMs, postMs}) => ({
      step, inferenceMs, postMs,
    }))),
  };

  await page.locator('#frame').fill('1');
  await page.waitForFunction(() => window.cfdWorkbench?.frame === 1, {timeout: 30000});
  await page.locator('#replay').click();
  await page.waitForFunction(() => window.cfdWorkbench?.playing === true &&
    window.cfdWorkbench?.replaying === true, {timeout: 15000});
  const replayFrom = await page.evaluate(() => window.cfdWorkbench.frame);
  await page.waitForFunction(start => window.cfdWorkbench?.frame > start, replayFrom, {timeout: 15000});
  await page.locator('#replay').click();
  await page.waitForFunction(() => window.cfdWorkbench?.playing === false, {timeout: 15000});
  const replayed = await page.evaluate(() => ({
    view: structuredClone(window.cfdWorkbench),
    events: window.cfdUpdates.length,
  }));
  assert.equal(replayed.view.latestFrame, paused.latestFrame);
  assert.equal(replayed.events, eventsAtPause);
  report.transient.replay = {
    startedAt: replayFrom,
    stoppedAt: replayed.view.frame,
    latestFrameUnchanged: replayed.view.latestFrame,
    inferenceEventsUnchanged: replayed.events,
  };

  await page.locator('#inspector-toggle').click();
  await page.locator('#quantity button[data-value=cp]').click();
  await page.waitForFunction(() => window.cfdWorkbench?.quantity === 'cp');
  let exercisedAxes = 0;
  for (const value of ['0', '1', '2']) {
    const axisButton = page.locator('#axis button[data-value="' + value + '"]');
    if (!(await axisButton.isVisible())) continue;
    await axisButton.click();
    await page.waitForFunction(axis => window.cfdWorkbench?.axis === axis, Number(value));
    assert.ok((await page.evaluate(() => window.cfdWorkbench.cutCells)) > 0);
    exercisedAxes++;
  }
  assert.ok(exercisedAxes > 0);
  report.transient.postprocess = await page.evaluate(() => ({
    quantity: window.cfdWorkbench.quantity,
    axis: window.cfdWorkbench.axis,
    slicePositionM: window.cfdWorkbench.slicePositionM,
    cutCells: window.cfdWorkbench.cutCells,
    streamlineSegments: window.cfdWorkbench.streamlineSegments,
    particleCount: window.cfdWorkbench.particleCount,
  }));
  assert.ok(report.transient.postprocess.cutCells > 0);
  assert.ok(report.transient.postprocess.streamlineSegments > 0);
  assert.ok(report.transient.postprocess.particleCount > 0);

  await page.goto(url + '/?mode=steady&case=aerozoo-2201', {waitUntil: 'domcontentloaded'});
  const steady = await ready({caseId: 'aerozoo-2201', mode: 'steady', latestFrame: 0});
  report.steady = {initial: steady};
  assert.equal(steady.checkpointSha256, transient.checkpointSha256);
  assert.equal(steady.stepSha256, transient.stepSha256);
  assert.equal(steady.querySha256, transient.querySha256);
  assert.ok(steady.fluidPoints > 1000);
  assert.equal(await page.locator('#timeline').isVisible(), false);
  report.steady.render = await nonblankCanvas();
  await screenshot('steady');

  await page.goto(url + '/?scene=result-planar-channel-startup', {waitUntil: 'domcontentloaded'});
  const archive = await ready({caseId: 'result-planar-channel-startup', mode: 'result'});
  report.archive = {initial: archive};
  assert.equal(archive.adapter, undefined);
  assert.ok(archive.frames > 1);
  report.archive.render = await nonblankCanvas();
  await page.locator('#play').click();
  await page.waitForFunction(() => window.cfdWorkbench?.playing === true, {timeout: 15000});
  await page.waitForFunction(() => window.cfdWorkbench?.frame > 0, {timeout: 15000});
  await page.locator('#play').click();
  await page.waitForFunction(() => window.cfdWorkbench?.playing === false, {timeout: 15000});
  report.archive.frame = await page.evaluate(() => window.cfdWorkbench.frame);
  await screenshot('archive');

  report.loadedGraphs = [...loadedGraphs].sort();
  assert.deepEqual(report.loadedGraphs, ['/latent/query.onnx', '/latent/step.onnx']);

  await page.goto(url + '/?mode=transient&case=comsol-003', {waitUntil: 'domcontentloaded'});
  await ready({caseId: 'comsol-003', mode: 'transient'});
  await page.setViewportSize({width: 390, height: 844});
  await page.waitForTimeout(250);
  const mobile = await page.evaluate(() => ({
    innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
    canvasWidth: document.querySelector('#scene').clientWidth,
    canvasHeight: document.querySelector('#scene').clientHeight,
  }));
  assert.ok(mobile.scrollWidth <= mobile.innerWidth);
  assert.ok(mobile.canvasWidth > 0 && mobile.canvasHeight > 0);
  assert.equal(await page.locator('#play').isVisible(), true);
  assert.equal(await page.locator('#inspector').isVisible(), false);
  await page.locator('#inspector-toggle').click();
  assert.equal(await page.locator('#inspector').isVisible(), true);
  report.mobile = {...mobile, dockOpened: true};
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
