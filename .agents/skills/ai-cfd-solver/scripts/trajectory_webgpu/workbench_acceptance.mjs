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
const page = await browser.newPage({viewport: {width: 1440, height: 900}});
const issues = [];
const warnings = [];
const loadedGraphs = new Set();
const loadedRenderers = new Set();
const report = {
  format: 'ai-cfd-workbench-acceptance-v5',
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
  if (response.ok() && response.url().endsWith('/field_scene.mjs')) {
    loadedRenderers.add(new URL(response.url()).pathname);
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

async function openFromCatalogue(scene, type) {
  await page.locator('#catalogue-link').click();
  const href = '/?scene=' + scene + '&type=' + type;
  await page.locator('#case-groups a[href="' + href + '"]').click();
}

async function dragPanel(selector, touch = false) {
  const panel = page.locator(selector);
  const head = panel.locator(':scope > header');
  await head.scrollIntoViewIfNeeded();
  const before = await panel.boundingBox();
  const rect = await head.boundingBox();
  const x = Math.round(rect.x + 36), y = Math.round(rect.y + rect.height / 2);
  const dx = x > 90 ? -42 : 42, dy = y > 200 ? -36 : 36;
  if (touch) {
    const session = await page.context().newCDPSession(page);
    await session.send('Input.dispatchTouchEvent', {type: 'touchStart', touchPoints: [{x, y}]});
    await session.send('Input.dispatchTouchEvent', {type: 'touchMove', touchPoints: [{x: x + dx, y: y + dy}]});
    await session.send('Input.dispatchTouchEvent', {type: 'touchEnd', touchPoints: []});
    await session.detach();
  } else {
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + dx, y + dy, {steps: 4});
    await page.mouse.up();
  }
  const moved = await panel.boundingBox();
  assert.equal(await panel.getAttribute('data-positioned'), '', selector + ' can float');
  assert.ok(Math.hypot(moved.x - before.x, moved.y - before.y) >= 8, selector + ' moves');
  await head.press('Home');
  assert.equal(await panel.getAttribute('data-positioned'), null, selector + ' resets');
  await head.blur();
}

async function legendEndpoints() {
  const endpoints = await page.locator('#legend').evaluate(legend => {
    const ramp = legend.querySelector('#color-ramp').getBoundingClientRect();
    const [low, high] = ['#low', '#high'].map(selector => legend.querySelector(selector));
    return {
      values: [low.textContent, high.textContent],
      leftOffset: low.getBoundingClientRect().left - ramp.left,
      rightOffset: high.getBoundingClientRect().right - ramp.right,
    };
  });
  assert.ok(Math.abs(endpoints.leftOffset) < 1, 'Low tick aligns with the left end');
  assert.ok(Math.abs(endpoints.rightOffset) < 1, 'High tick aligns with the right end');
  return endpoints;
}

async function nonblankCanvas(selector = '#scene', threshold = 1500) {
  for (let attempt = 0; attempt < 40; attempt++) {
    const png = await page.locator(selector).screenshot({animations: 'disabled'});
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
    if (visible > threshold) {
      return {visibleSamples: visible, sha256: createHash('sha256').update(png).digest('hex')};
    }
    await page.waitForTimeout(250);
  }
  throw Error('No visible plot pixels in ' + selector);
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
  await page.locator('#theme').click();
  await page.waitForFunction(() => document.documentElement.dataset.theme === 'light');
  report.home.lightTheme = await page.evaluate(() => getComputedStyle(document.querySelector('.catalogue')).backgroundImage);
  await screenshot('home-light');
  await page.locator('#theme').click();

  const firstCard = page.locator('#case-groups .case-card').first();
  const firstHref = await firstCard.getAttribute('href');
  assert.match(firstHref, /\?scene=|\?preset=/);
  await firstCard.click();
  await page.waitForLoadState('domcontentloaded');
  if (firstHref.includes('?preset=')) {
    await page.waitForSelector('#preset-page iframe');
  } else {
    await page.waitForSelector('#workspace-page:not([hidden])');
  }
  report.home.entry = firstHref;

  await page.goto(url + '/?preset=ahmed', {waitUntil: 'domcontentloaded'});
  await page.waitForSelector('#preset-page iframe');
  await page.getByText('其他工况', {exact: true}).click();
  report.preset = {
    title: await page.locator('.preset-bar h1').textContent(),
    related: await page.locator('.preset-bar .case-card').count(),
  };
  assert.match(report.preset.title, /Ahmed/);
  assert.ok(report.preset.related > 0);
  await screenshot('preset');

  await page.goto(url + '/?preset=mit-square-piv', {waitUntil: 'domcontentloaded'});
  const experiment = page.frameLocator('#preset-page iframe');
  await experiment.getByText('PIV 实测 · 时间平均', {exact: true}).waitFor();
  await experiment.getByRole('tab', {name: '实验相位回放'}).click();
  await experiment.getByText('PIV 实测 · 相位平均', {exact: true}).waitFor();
  assert.equal(await experiment.locator('#interval').getAttribute('max'), '23');
  await experiment.locator('#interval').press('ArrowRight');
  assert.equal(await experiment.locator('#interval').inputValue(), '1');
  await screenshot('mit-phase');
  await page.getByRole('link', {name: 'AI 与 PIV 平均尾迹对照'}).click();
  const mit = await ready({caseId: 'result-mit-square-piv', dimension: 2, referenceVisible: true});
  assert.equal(await page.locator('#field-quantity option[value="cp"]').count(), 0);
  assert.ok(mit.fluidPoints > 5000);
  assert.equal(await page.locator('#reference-benchmark').isVisible(), true);
  await screenshot('mit-ai');

  loadedRenderers.clear();
  await page.goto(url + '/?scene=result-poiseuille-1d&type=steady', {waitUntil: 'domcontentloaded'});
  const one = await ready({dimension: 1, caseId: 'result-poiseuille-1d', mode: 'result', quantity: 'u'});
  assert.equal(one.adapter, undefined);
  assert.equal(await page.locator('#case-name').locator('..').getAttribute('id'), 'active-case');
  assert.equal(await page.locator('#scene').isHidden(), true);
  assert.equal(await page.locator('#timeline').isHidden(), true);
  assert.equal(await page.locator('.results-dock').count(), 0);
  assert.equal(await page.locator('#predict').isDisabled(), true);
  assert.equal(await page.locator('#predict').textContent(), 'AI 未接入');
  assert.equal(await page.locator('.shell-actions #predict').count(), 1);
  assert.equal(await page.locator('.solver-bar #predict').count(), 0);
  await page.evaluate(() => {window.sameWorkbenchPage = true;});
  await page.locator('#mode [data-value=transient]').click();
  await ready({dimension: 1, caseId: 'result-poiseuille-1d-startup', mode: 'result'});
  assert.equal(await page.evaluate(() => window.sameWorkbenchPage), true);
  await page.locator('#frame').fill('24');
  await ready({frame: 24});
  assert.match(await page.locator('#section-probe-values').textContent(), /启动解析解.*稳态解析解/);
  const startProbe = await page.locator('#section-probe-position').textContent();
  await page.locator('#section-canvas').press('ArrowUp');
  await page.waitForFunction(start => document.querySelector('#section-probe-position').textContent !== start, startProbe);
  report.profile = {steady: one, render: await nonblankCanvas('#section-canvas', 400), probe: await page.locator('#section-probe-position').textContent()};
  await page.locator('#section-canvas').blur();
  await screenshot('profile');
  assert.deepEqual([...loadedGraphs], []);
  assert.deepEqual([...loadedRenderers], []);

  await page.locator('[data-dock="bc"]').click();
  await page.locator('[data-dock="case"]').click();
  assert.equal(await page.locator('#dock-case select').count(), 0);
  assert.match(await page.locator('#dock-case-name').textContent(), /Poiseuille/);
  assert.equal(await page.getByRole('button', {name: '切换案例'}).count(), 0);
  await dragPanel('#dock-case');
  await page.locator('#dock-case [data-dock-close]').click();
  await dragPanel('#section-probe');
  await openFromCatalogue('comsol-001', 'transient');
  const transient = await ready({caseId: 'comsol-001', mode: 'transient', latestFrame: 0, dimension: 2, quantity: 'omega_z'});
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
  assert.equal(await page.locator('.solver-bar [data-dock]').count(), 3);
  await page.locator('[data-dock="bc"]').click();
  assert.equal(await page.locator('#dock-bc').isVisible(), true);
  await dragPanel('#dock-bc');
  await page.locator('[data-dock="solve"]').click();
  assert.equal(await page.locator('#dock-bc').isVisible(), false);
  assert.equal(await page.locator('#dock-solve').isVisible(), true);
  await dragPanel('#dock-solve');
  await page.locator('#dock-solve [data-dock-close]').click();
  assert.equal(await page.locator('#dock-solve').isVisible(), false);
  report.transient.shell = await page.evaluate(() => ({
    caseTitle: document.querySelector('#case-name')?.textContent,
    dimension: document.querySelector('#case-dimension')?.textContent,
    dockButtons: [...document.querySelectorAll('.field-tools [data-dock]')].map(button => button.textContent),
    stats: [...document.querySelectorAll('.stats small')].map(label => label.textContent),
  }));
  report.transient.render = await nonblankCanvas('#section-canvas');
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

  await page.locator('#frame').fill('1');
  await ready({frame: 1});
  await page.locator('#play').click();
  await page.waitForFunction(latest => window.cfdWorkbench?.latestFrame > latest, paused.latestFrame);
  await page.locator('#play').click();
  await page.waitForFunction(() => document.querySelector('#status')?.textContent === '已暂停');
  const resumed = await page.evaluate(start => window.cfdUpdates.slice(start).map(item => item.step), eventsAtPause);
  assert.equal(resumed[0], paused.latestFrame + 1);
  report.transient.resumedFirstFrame = resumed[0];

  await page.locator('#inspector-toggle').click();
  await page.selectOption('#field-quantity', 'cp');
  await page.waitForFunction(() => window.cfdWorkbench?.quantity === 'cp');
  assert.equal(await page.locator('#field-quantity').inputValue(), 'cp');
  assert.equal(await page.locator('#slice-controls').isHidden(), true);
  await page.locator('#lines').check();
  await page.locator('#particles').check();
  await page.waitForFunction(() => window.cfdWorkbench?.streamlineSegments > 0 && window.cfdWorkbench?.particleCount > 0);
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
  assert.deepEqual([...loadedRenderers], []);

  await openFromCatalogue('aerozoo-2201', 'steady');
  const steady = await ready({caseId: 'aerozoo-2201', mode: 'steady', latestFrame: 0});
  report.steady = {initial: steady};
  assert.equal(steady.checkpointSha256, transient.checkpointSha256);
  assert.deepEqual([...loadedRenderers], ['/workbench/field_scene.mjs']);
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
  report.archive.render = await nonblankCanvas('#section-canvas');
  await page.locator('#play').click();
  await page.waitForFunction(() => window.cfdWorkbench?.playing === true, {timeout: 15000});
  await page.waitForFunction(() => window.cfdWorkbench?.frame > 0, {timeout: 15000});
  await page.locator('#play').click();
  await page.waitForFunction(() => window.cfdWorkbench?.playing === false, {timeout: 15000});
  report.archive.frame = await page.evaluate(() => window.cfdWorkbench.frame);
  await screenshot('archive');

  await page.goto(url + '/?scene=result-openfoam-ahmed35&type=steady', {waitUntil: 'domcontentloaded'});
  const three = await ready({dimension: 3, mode: 'result', referenceVisible: true});
  assert.equal(await page.locator('#section-view').isHidden(), true);
  assert.equal(await page.locator('#timeline').isHidden(), true);
  assert.equal(await page.locator('#legend').isVisible(), true);
  assert.equal(await page.locator('.results-dock').count(), 0);
  await page.locator('[data-dock="results"]').click();
  assert.match(await page.locator('#dock-result-metric').textContent(), /Cp RMSE/);
  await dragPanel('#dock-results');
  await page.locator('#dock-results [data-dock-close]').click();
  const desktopScene = await page.locator('.stage-scene').boundingBox();
  await page.locator('#inspector-toggle').click();
  const desktopPanel = await page.locator('#inspector').boundingBox();
  assert.deepEqual(await page.locator('.stage-scene').boundingBox(), desktopScene);
  assert.ok(desktopPanel.x + desktopPanel.width < desktopScene.x + desktopScene.width);
  assert.ok(desktopPanel.y + desktopPanel.height < desktopScene.y + desktopScene.height);
  await dragPanel('#inspector');
  await page.locator('#axis [data-value="1"]').click();
  await ready({axis: 1});
  const pos = await page.locator('#position').inputValue();
  await page.locator('#position').press('ArrowRight');
  await page.waitForFunction(before => document.querySelector('#position').value !== before, pos);
  await page.locator('#axis [data-value="2"]').click();
  await ready({axis: 2});
  report.three = {initial: three, render: await nonblankCanvas()};
  await screenshot('three');

  report.loadedGraphs = [...loadedGraphs].sort();
  assert.deepEqual(report.loadedGraphs, ['/latent/query.onnx', '/latent/step.onnx']);

  loadedGraphs.clear();
  const writes = [];
  page.on('request', request => {
    if (request.method() === 'POST') writes.push(request.url());
  });
  await page.goto(url + '/?scene=result-aerozoo-open-1382&type=steady', {waitUntil: 'domcontentloaded'});
  await ready({dimension: 3, caseId: 'result-aerozoo-open-1382', quantity: 'speed', referenceVisible: true});
  assert.equal(await page.locator('#predict').isEnabled(), true);
  assert.deepEqual([...loadedGraphs], []);
  assert.deepEqual(writes, []);
  report.legend = {desktop: await legendEndpoints()};
  assert.equal(report.legend.desktop.values[0], '0');
  assert.ok(Number(report.legend.desktop.values[1]) > 0);
  await page.locator('#legend').screenshot({path: prefix + '-legend.png'});

  // Match the narrow 3D comparison in the design reference.
  await page.setViewportSize({width: 699, height: 733});
  const scene = await page.locator('.stage-scene').boundingBox();
  const ai = await page.locator('#scene').boundingBox();
  const reference = await page.locator('#reference-scene').boundingBox();
  assert.ok(reference.y + reference.height <= ai.y);
  await page.locator('#inspector-toggle').click();
  const panel = await page.locator('#inspector').boundingBox();
  assert.deepEqual(await page.locator('.stage-scene').boundingBox(), scene);
  assert.deepEqual(await page.locator('#scene').boundingBox(), ai);
  assert.deepEqual(await page.locator('#reference-scene').boundingBox(), reference);
  assert.ok(panel.x >= ai.x && panel.x + panel.width <= ai.x + ai.width);
  assert.ok(panel.y >= ai.y && panel.y + panel.height <= ai.y + ai.height);
  const analysis = await page.locator('#analysis > summary').boundingBox();
  assert.ok(analysis.y + analysis.height <= panel.y + panel.height);
  assert.equal(await page.evaluate(() => document.documentElement.scrollHeight), 733);
  assert.ok(await page.locator('#legend').evaluate(legend => legend.getBoundingClientRect().bottom <= innerHeight));
  await nonblankCanvas('#reference-scene');
  await nonblankCanvas();
  await screenshot('stacked-post');
  await dragPanel('#inspector');
  await page.locator('#inspector [data-dock-close]').click();
  assert.equal(await page.locator('#inspector').isHidden(), true);
  report.stacked = {scene, ai, reference, panel};
  await page.setViewportSize({width: 1440, height: 900});

  await page.goto(url + '/?mode=transient&case=comsol-003', {waitUntil: 'domcontentloaded'});
  await ready({caseId: 'comsol-003', mode: 'transient'});
  await page.setViewportSize({width: 390, height: 844});
  await page.waitForTimeout(250);
  const mobile = await page.evaluate(() => ({
    innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
    canvasWidth: document.querySelector('#section-canvas').clientWidth,
    canvasHeight: document.querySelector('#section-canvas').clientHeight,
  }));
  assert.ok(mobile.scrollWidth <= mobile.innerWidth);
  assert.ok(mobile.canvasWidth > 0 && mobile.canvasHeight > 0);
  report.legend.mobile = await legendEndpoints();
  assert.equal(await page.locator('#play').isVisible(), true);
  assert.equal(await page.locator('#inspector').isVisible(), false);
  await page.locator('#inspector-toggle').click();
  assert.equal(await page.locator('#inspector').isVisible(), true);
  const mobilePanel = await page.locator('#inspector').boundingBox();
  const mobileScene = await page.locator('.stage-scene').boundingBox();
  assert.ok(mobilePanel.y >= mobileScene.y + mobileScene.height - 1);
  assert.ok(mobilePanel.width <= 248 && mobilePanel.height <= 190);
  await dragPanel('#inspector', true);
  report.mobile = {...mobile, dockOpened: true, touchDrag: true, inspectorSize: [mobilePanel.width, mobilePanel.height]};
  await screenshot('mobile');
  await page.goto(url + '/?scene=result-poiseuille-1d&type=transient', {waitUntil: 'domcontentloaded'});
  await ready({dimension: 1});
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  await screenshot('mobile-profile');
  await page.goto(url + '/?scene=result-openfoam-ahmed35&type=steady', {waitUntil: 'domcontentloaded'});
  await ready({dimension: 3, referenceVisible: true});
  await nonblankCanvas();
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  const rerun = await page.locator('.shell-actions #predict').boundingBox();
  assert.ok(rerun.width <= 100);
  await screenshot('mobile-three');
  await page.locator('#view-mode [data-value="difference"]').click();
  await ready({viewMode: 'difference'});
  await page.locator('#inspector-toggle').click();
  await dragPanel('#inspector', true);
  await screenshot('mobile-difference');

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
