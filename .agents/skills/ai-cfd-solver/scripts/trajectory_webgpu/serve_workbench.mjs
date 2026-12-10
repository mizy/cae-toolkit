// @entry Serve the shared latent AI model and archived results in the 3D workbench.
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
  result: {type: 'string', multiple: true},
  ort: {type: 'string', default: join(outputs, 'mac-feedback/runtime/node_modules/onnxruntime-web/dist')},
  port: {type: 'string', default: String(current.port)},
}});
const port = Number(values.port);
if (!Number.isInteger(port) || port < 0 || port > 65535) throw Error('Invalid --port');

const routes = new Map();
const data = new Map();
function addFiles(url, folder, names) {
  for (const name of names) routes.set(url + name, join(folder, name));
}
addFiles('/workbench/', here, [
  'case_library.mjs', 'case_library.css', 'result_catalog.mjs',
  'volume_workbench.mjs', 'volume_workbench.css', 'volume_postprocess.mjs', 'field_scene.mjs',
  'latent_live.mjs', 'live_history.mjs', 'result_archive.mjs',
]);
addFiles('/mac/', resolve(here, '../mac'), ['browser.mjs', 'geometry.mjs']);
addFiles('/lightweight/', light, [
  'workbench.css', 'workbench-cases.js', 'cases.js', 'case-library.js',
  'volume-tracers.js', 'volume-stl-slice.js', 'vof-surface.js', 'history-store.js',
  'viewer/nav-cube.css', 'vendor/mz-3d-viewer/scene.js',
]);
addFiles('/ort/', resolve(values.ort), [
  'ort.webgpu.min.mjs', 'ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm',
]);
const cases = {transient: [], steady: []};
let latentModel;
const live = resolve(outputs, current.live.directory);
const manifest = await readFile(join(live, 'bundle.json'));
const digest = body => createHash('sha256').update(body).digest('hex');
if (digest(manifest) !== current.live.sha256) throw Error('Unexpected shared latent model bundle');
const bundle = JSON.parse(manifest);
if (bundle.feedback !== 'candidate') throw Error('The workbench requires candidate-state feedback');
for (const name of ['step', 'query']) {
  if (digest(await readFile(join(live, name + '.onnx'))) !== bundle[name + '_sha256']) {
    throw Error('Unexpected shared latent ' + name + ' graph');
  }
}
addFiles('/latent/', live, ['step.onnx', 'query.onnx']);
latentModel = {stepUrl: '/latent/step.onnx', queryUrl: '/latent/query.onnx',
  checkpointSha256: bundle.checkpoint_sha256, stepSha256: bundle.step_sha256, querySha256: bundle.query_sha256,
  correctionGate: bundle.correction_gate, gateScale: bundle.gate_scale};
if (bundle.warp) {
  const {file, sha256} = bundle.warp;
  if (file !== 'warp_inverse.onnx' || digest(await readFile(join(live, file))) !== sha256) {
    throw Error('Unexpected inverse coordinate graph');
  }
  addFiles('/latent/', live, [file]);
  latentModel.warp = {...bundle.warp, url: '/latent/' + file};
}
const liveCaseIds = new Set();
for (const {id, view, reference, ...binding} of bundle.cases) {
  if (!/^[a-z0-9-]+$/.test(id) || !Object.hasOwn(current.live.cases, id) || liveCaseIds.has(id)) {
    throw Error('Unknown or duplicate shared latent case');
  }
  liveCaseIds.add(id);
  const root = `/latent/${id}/`;
  const mode = binding.steady ? 'steady' : 'transient';
  const archive = current.workbench.results.find(entry => (entry.archive ?? entry.id) === reference);
  const assets = [...Object.values(binding.inputs), ...Object.values(binding.warp_tables ?? {})]
    .map(input => input.file);
  if (assets.some(file => !/^[a-zA-Z0-9_-]+\.bin$/.test(file))) throw Error('Invalid case binding asset');
  addFiles(root, join(live, id), ['surface.stl', 'wet-indices.u32', ...assets]);
  cases[mode].push({id, name: current.live.cases[id], view, latent: {root, ...binding},
    model: '高维流场 + 条件扩散 · WebGPU', inlet: view.velocity_scale_m_s,
    initialLabel: binding.steady ? '三维外流 · OpenFOAM 对照' : `公开二维场 · ${view.times_s[0].toFixed(2)} s 初场`,
    surfaceUrl: root + 'surface.stl', caseSha256: view.case_sha256,
    referenceId: archive ? 'result-' + archive.id : undefined});
}
if (liveCaseIds.size !== Object.keys(current.live.cases).length) throw Error('Shared release case list is incomplete');
if (!cases.steady.length || !cases.transient.length) throw Error('The shared release needs both live modes');
const resultLibrary = join(outputs, 'workbench-results');
const resultSources = values.result ? [...new Set(values.result.map(path => resolve(path)))].map(folder => ({folder})) :
  current.workbench.results.map((entry, order) => {
    const archive = entry.archive ?? entry.id;
    if (![entry.id, archive].every(key => typeof key === 'string' && /^[a-z][a-z0-9_-]*$/.test(key))) {
      throw Error('Invalid published case or archive name');
    }
    return {folder: join(resultLibrary, archive), entry, order};
  });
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
      sceneId: entry?.sceneId,
      order: published?.order ?? order, view, points,
      reference: published ? published.reference : reference, variants: published?.variants ?? variants, root,
      referenceOnly: published?.referenceOnly,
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
  return {format: 'ai-cfd-3d-workbench-v3', cases: {...cases, result: results}, latentModel};
}
const descriptor = await workbenchDescriptor();

const mime = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css',
  '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm',
};
const server = createServer(async (request, response) => {
  const {pathname: path} = new URL(request.url, 'http://localhost');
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
  let file = routes.get(path) ?? resultAssets.get(path);
  if (path === '/') file = join(here, 'volume_workbench.html');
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
  if (error.code === 'EADDRINUSE') {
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
