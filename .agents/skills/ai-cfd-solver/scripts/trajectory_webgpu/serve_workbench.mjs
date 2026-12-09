// @entry Serve local steady and transient AI model cases in the 3D workbench.
import {createHash} from 'node:crypto';
import {createServer} from 'node:http';
import {readFile, stat} from 'node:fs/promises';
import {basename, dirname, extname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {publishedResult} from './result_catalog.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const skill = resolve(here, '../..');
const repository = resolve(skill, '../../..');
const light = resolve(skill, '../lightweight-cfd/web');
const outputs = join(repository, 'outputs/ai-cfd-solver');
const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
const current = await readJson(join(here, 'current.json'));
const {values} = parseArgs({options: {
  transient: {type: 'string', multiple: true},
  steady: {type: 'string', multiple: true},
  'steady-model': {type: 'string', default: join(skill, current.steady.model)},
  'physical-decoder': {type: 'string', default: join(outputs, current.transient.physicalDecoder)},
  gallery: {type: 'string'},
  result: {type: 'string', multiple: true},
  'results-only': {type: 'boolean'},
  ort: {type: 'string', default: join(outputs, 'mac-feedback/runtime/node_modules/onnxruntime-web/dist')},
  port: {type: 'string', default: String(current.port)},
}});
const port = Number(values.port);
if (!Number.isInteger(port) || port < 0 || port > 65535) throw Error('Invalid --port');

const useCurrent = !values.transient && !values.steady && !values.gallery;
if (values['results-only'] && !useCurrent) throw Error('--results-only cannot include live cases');
if (!values['results-only'] && (useCurrent || values.gallery)) {
  values.steady ??= current.steady.cases.map(id => join(outputs, 'mac-feedback', id, 'sample.json'));
}
const galleryPath = values.gallery && resolve(values.gallery);
const galleryRoot = galleryPath ? dirname(galleryPath) : outputs;
let gallery = useCurrent && !values['results-only'] ? current.workbench.transient : [];
if (galleryPath) {
  gallery = await readJson(galleryPath);
}

const routes = new Map();
const data = new Map();
function addFiles(url, folder, names) {
  for (const name of names) routes.set(url + name, join(folder, name));
}
routes.set('/', join(here, 'volume_workbench.html'));
addFiles('/workbench/', here, [
  'volume_workbench.mjs', 'volume_workbench.css', 'volume_postprocess.mjs', 'field_scene.mjs',
  'field_steady.mjs', 'runtime.mjs', 'live_controls.mjs', 'live_history.mjs', 'result_archive.mjs', 'shared_field_decoder.mjs',
]);
addFiles('/mac/', resolve(here, '../mac'), ['browser.mjs', 'geometry.mjs']);
addFiles('/lightweight/', light, [
  'volume-tracers.js', 'volume-stl-slice.js', 'vof-surface.js', 'history-store.js',
  'viewer/nav-cube.css', 'vendor/mz-3d-viewer/scene.js',
]);
addFiles('/ort/', resolve(values.ort), [
  'ort.webgpu.min.mjs', 'ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm',
]);
addFiles('/steady/model/', resolve(values['steady-model']), ['model.json', 'encoder.onnx', 'decoder.onnx']);
const steadyModel = values.steady?.length && await readJson(join(values['steady-model'], 'model.json'));
const cases = {transient: [], steady: []};
let fieldDecoder;
if (!values['results-only']) {
  const {directory, sha256: releasedDigest} = current.workbench.fieldDecoder;
  const dir = resolve(skill, directory);
  const {format, sha256, phaseLabels} = await readJson(join(dir, 'decoder.json'));
  const graphDigest = createHash('sha256').update(await readFile(join(dir, 'decoder.onnx'))).digest('hex');
  if (format !== 'ai-cfd-shared-field-diffusion-v1' || sha256 !== releasedDigest || sha256 !== graphDigest) {
    throw Error('Invalid shared field diffusion checkpoint');
  }
  addFiles('/field-decoder/', dir, ['decoder.onnx']);
  fieldDecoder = {url: '/field-decoder/decoder.onnx', sha256, phaseLabels};
}
const names = {
  'cylinder-1.0': '圆柱绕流', 'hex-prism-1.0': '六边形柱绕流',
  block_validation: '有限展向方块', plate_validation: '分流板通道',
};
const transientEntries = [...gallery.map(entry => ({
  ...entry, bundle: resolve(galleryRoot, entry.bundle), readouts: entry.readouts && resolve(galleryRoot, entry.readouts),
})), ...(values.transient ?? []).map(bundle => ({
  bundle, readouts: values['physical-decoder'],
}))];
for (const [index, entry] of transientEntries.entries()) {
  const {bundle: path, readouts, checkpointSha256, coordinateBasisSha256, surface} = entry;
  const folder = resolve(path);
  const bundleUrl = '/transient/' + index + '/';
  const manifest = await readJson(join(folder, 'manifest.json'));
  const view = await readJson(join(folder, 'view.json'));
  const input = await readFile(join(folder, 'input.f32'));
  const last = 4 * (manifest.sites * manifest.width + (manifest.frames - 2) * 6);
  const name = basename(folder);
  if (useCurrent && manifest.checkpoint_sha256 !== checkpointSha256) {
    throw Error('Unexpected trajectory checkpoint for ' + name);
  }
  const physicalUrl = bundleUrl + 'physical/';
  const priorDigest = manifest.sha256['decoder_single.onnx'];
  let physicalDigest = priorDigest;
  if (priorDigest) {
    const {checkpoint_sha256, case_sha256, points, width} = manifest;
    data.set(physicalUrl + 'decoder.json', {format: 'ai-cfd-coordinate-prior-v1',
      model: 'decoder_single.onnx', sha256: priorDigest, checkpoint_sha256, case_sha256, points, width});
    addFiles(physicalUrl, folder, ['decoder_single.onnx']);
  } else {
    if (!readouts) throw Error('Missing coordinate basis for ' + name);
    const decoderDir = join(resolve(readouts), name);
    const basis = await readJson(join(decoderDir, 'decoder.json'));
    if (basis.format !== 'ai-cfd-global-coordinate-decoder-v1' ||
        basis.checkpoint_sha256 !== manifest.checkpoint_sha256 || basis.case_sha256 !== manifest.case_sha256 ||
        (useCurrent && basis.sha256 !== coordinateBasisSha256)) {
      throw Error('Coordinate basis does not match the trajectory checkpoint and geometry for ' + name);
    }
    physicalDigest = basis.sha256;
    addFiles(physicalUrl, decoderDir, ['decoder.json', 'basis.f32']);
  }
  let surfaceUrl;
  if (surface) {
    const file = resolve(galleryRoot, surface.file);
    const sha = createHash('sha256').update(await readFile(file)).digest('hex');
    if (sha !== surface.sha256) throw Error('Unexpected solid surface for ' + name);
    surfaceUrl = bundleUrl + 'surface.stl';
    routes.set(surfaceUrl, file);
  }
  cases.transient.push({
    id: 'transient-' + index, name: entry.name ?? view.name ?? names[name] ?? name, bundleUrl,
    inlet: view.phase_model === 'water-air' ? null :
      Number((input.readFloatLE(last) * view.velocity_scale_m_s).toPrecision(4)),
    phaseModel: view.phase_model,
    initialLabel: view.initial_label,
    model: '非稳态 AI 预测 · WebGPU',
    physicalDecoderUrl: physicalUrl + 'decoder.json', surfaceUrl,
    checkpointSha256: manifest.checkpoint_sha256, caseSha256: manifest.case_sha256, decoderSha256: physicalDigest,
  });
  const liveAssets = ['input.f32', 'step.onnx', ...(priorDigest ? ['indices.i32', 'fractions.f32'] : [])];
  const sha256 = Object.fromEntries(liveAssets.map(file => [file, manifest.sha256[file]]));
  data.set(bundleUrl + 'manifest.json', {...manifest, sha256});
  addFiles(bundleUrl, folder, ['view.json', 'wet-indices.u32', ...liveAssets]);
}
for (const [index, path] of (values.steady ?? []).entries()) {
  const envelope = await readJson(resolve(path));
  const config = envelope.sourceCase ?? envelope;
  const name = envelope.name ?? basename(dirname(resolve(path)));
  const caseUrl = '/steady/cases/' + index + '.json';
  data.set(caseUrl, config);
  cases.steady.push({
    id: 'steady-' + index, name: names[name] ?? name, caseUrl, modelUrl: '/steady/model',
    caseSha256: createHash('sha256').update(JSON.stringify(config)).digest('hex'),
    inlet: config.inlet_speed_m_s, model: '稳态 AI 预测 · WebGPU',
    checkpointSha256: steadyModel.source_sha256,
  });
}
const resultLibrary = join(outputs, 'workbench-results');
const resultSources = values.result ? [...new Set(values.result.map(path => resolve(path)))].map(folder => ({folder})) :
  useCurrent ? current.workbench.results.map((entry, order) => {
    const archive = entry.archive ?? entry.id;
    if (![entry.id, archive].every(key => typeof key === 'string' && /^[a-z][a-z0-9_-]*$/.test(key))) {
      throw Error('Invalid published case or archive name');
    }
    return {folder: join(resultLibrary, archive), entry, order};
  }) : [];
async function discoverResults() {
  const archiveIds = new Set();
  const results = [];
  const assets = new Map();
  for (const {folder, entry, order: publishedOrder} of resultSources) {
    const manifest = await readJson(join(folder, 'result.json')).catch(error => {
      if (entry && error.code === 'ENOENT') return null;
      throw error;
    });
    if (!manifest) continue;
    const {name, detail, order, view, points, reference, variants} = manifest;
    const archiveId = 'result-' + basename(folder);
    const channels = view?.phase_model === 'water-air' ? 5 : 4;
    const frames = view?.times_s?.length;
    const keys = variants?.map(series => series.id);
    if (manifest.format !== 'ai-cfd-workbench-result-v1' ||
        !name || !Number.isSafeInteger(points) || points < 1 || !frames ||
        !keys?.length || keys.some(key => !/^[a-z][a-z0-9-]*$/.test(key)) ||
        keys.length !== new Set(keys).size || (reference && !keys.includes(reference))) {
      throw Error('Invalid result archive ' + folder);
    }
    const published = entry ? publishedResult(entry, manifest, publishedOrder) : null;
    const id = published?.id ?? archiveId;
    if (archiveIds.has(id)) throw Error('Duplicate result case ' + id);
    archiveIds.add(id);
    const root = '/result/' + encodeURIComponent(id) + '/';
    const files = new Map([['wet-indices.u32', 'wet-indices.u32']]);
    for (const [key, source] of published?.files ?? keys.map(key => [key, key])) {
      files.set(key + '.f32', source + '.f32');
    }
    for (const [alias, file] of files) {
      const length = alias === 'wet-indices.u32' ? 4 * points : 4 * frames * points * channels;
      if ((await stat(join(folder, file))).size !== length) throw Error('Unexpected result data size for ' + file);
      assets.set(root + alias, join(folder, file));
    }
    if (manifest.surface) assets.set(root + 'surface.stl', join(folder, 'surface.stl'));
    results.push({id, name: published?.name ?? name, detail: published?.detail ?? detail,
      order: published?.order ?? order, view, points,
      reference: published ? published.reference : reference, variants: published?.variants ?? variants, root,
      phaseModel: view.phase_model,
      surfaceUrl: manifest.surface ? root + 'surface.stl' : undefined});
  }
  results.sort((a, b) => (a.order ?? 100) - (b.order ?? 100) || a.name.localeCompare(b.name));
  return {results, assets};
}
let resultAssets = new Map();
async function workbenchDescriptor() {
  const {results, assets} = await discoverResults();
  resultAssets = assets;
  return {format: 'ai-cfd-3d-workbench-v2', cases: {...cases, result: results}, fieldDecoder};
}
const descriptor = await workbenchDescriptor();

const mime = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css',
  '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm',
};
const server = createServer(async (request, response) => {
  const path = new URL(request.url, 'http://localhost').pathname;
  if (path === '/workbench.json') {
    try {
      const current = await workbenchDescriptor();
      return response.writeHead(200, {'content-type': 'application/json', 'cache-control': 'no-cache'})
        .end(JSON.stringify(current));
    } catch (error) {
      console.error(error.message);
      return response.writeHead(500).end('Unable to read result archive');
    }
  }
  if (path === '/favicon.ico') return response.writeHead(204).end();
  if (data.has(path)) return response.writeHead(200, {'content-type': 'application/json'})
    .end(JSON.stringify(data.get(path)));
  const file = routes.get(path) ?? resultAssets.get(path);
  if (!file) return response.writeHead(404).end('Not found');
  try {
    const body = await readFile(file);
    response.writeHead(200, {
      'content-type': mime[extname(file)] ?? 'application/octet-stream',
      'cache-control': 'no-cache',
    }).end(body);
  } catch (error) {
    response.writeHead(error.code === 'ENOENT' ? 404 : 500).end('Unable to serve asset');
  }
});
server.listen(port, '127.0.0.1', () => {
  console.log('AI CFD 3D: http://127.0.0.1:' + server.address().port + '/');
});
server.on('error', async error => {
  const url = 'http://127.0.0.1:' + port + '/';
  if (error.code === 'EADDRINUSE' && useCurrent) {
    try {
      const running = await fetch(url + 'workbench.json', {signal: AbortSignal.timeout(1500)});
      if (running.ok && JSON.stringify(await running.json()) === JSON.stringify(descriptor)) {
        console.log('AI CFD 工作台已运行 ' + url);
        return;
      }
    } catch { /* Report the original listen error when the port belongs to another service. */ }
  }
  console.error(error.message);
  process.exitCode = 1;
});
