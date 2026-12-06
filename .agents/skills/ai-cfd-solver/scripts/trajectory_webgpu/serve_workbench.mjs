// @entry Serve local steady and transient AI model cases in the 3D workbench.
import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';
import {basename, dirname, extname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';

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
  'steady-corrector': {type: 'string'},
  'physical-decoder': {type: 'string', default: join(outputs, current.transient.physicalDecoder)},
  ort: {type: 'string', default: join(outputs, 'mac-feedback/runtime/node_modules/onnxruntime-web/dist')},
  port: {type: 'string', default: String(current.port)},
}});
const port = Number(values.port);
if (!Number.isInteger(port) || port < 0 || port > 65535) throw Error('Invalid --port');

const useCurrent = !values.transient && !values.steady;
if (useCurrent) {
  values.transient = current.transient.cases.map(id => join(outputs, current.transient.bundles, id));
  values.steady = current.steady.cases.map(id => join(outputs, 'mac-feedback', id, 'sample.json'));
  values['steady-corrector'] ??= join(outputs, current.steady.corrector);
}

const routes = new Map();
const data = new Map();
function addFiles(url, folder, names) {
  for (const name of names) routes.set(url + name, join(folder, name));
}
routes.set('/', join(here, 'volume_workbench.html'));
addFiles('/workbench/', here, [
  'volume_workbench.mjs', 'volume_workbench.css', 'volume_postprocess.mjs', 'field_scene.mjs',
  'field_steady.mjs', 'runtime.mjs', 'live_controls.mjs',
]);
addFiles('/mac/', resolve(here, '../mac'), ['browser.mjs', 'geometry.mjs']);
addFiles('/lightweight/', light, ['volume-tracers.js', 'viewer/nav-cube.css', 'vendor/mz-3d-viewer/scene.js']);
addFiles('/ort/', resolve(values.ort), [
  'ort.webgpu.min.mjs', 'ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm',
]);
addFiles('/steady/model/', resolve(values['steady-model']), ['model.json', 'encoder.onnx', 'decoder.onnx']);
let steadyModel, steadyCorrection;
if (values.steady?.length) steadyModel = await readJson(join(values['steady-model'], 'model.json'));
if (values['steady-corrector']) {
  const dir = resolve(values['steady-corrector']);
  steadyCorrection = await readJson(join(dir, 'corrector.json'));
  if (steadyModel?.source_sha256 !== steadyCorrection.base_sha256) throw Error('Steady corrector requires another base checkpoint');
  addFiles('/steady/diffusion/', dir, ['corrector.json', 'corrector.onnx']);
}

const cases = {transient: [], steady: []};
const names = {
  'cylinder-1.0': '圆柱绕流', 'hex-prism-1.0': '六边形柱绕流',
  block_validation: '有限展向方块', plate_validation: '分流板通道',
};
for (const [index, path] of (values.transient ?? []).entries()) {
  const folder = resolve(path);
  const bundleUrl = '/transient/' + index + '/';
  const manifest = await readJson(join(folder, 'manifest.json'));
  const view = await readJson(join(folder, 'view.json'));
  const input = await readFile(join(folder, 'input.f32'));
  const last = 4 * (manifest.sites * manifest.width + (manifest.frames - 2) * 6);
  const name = basename(folder);
  if (useCurrent && manifest.checkpoint_sha256 !== current.transient.checkpoint_sha256) {
    throw Error('Unexpected C checkpoint for ' + name);
  }
  const decoderDir = join(resolve(values['physical-decoder']), name);
  const decoder = await readJson(join(decoderDir, 'decoder.json'));
  if (useCurrent && decoder.weights_sha256 !== current.transient.decoder_weights_sha256) {
    throw Error('Unexpected physical decoder checkpoint for ' + name);
  }
  if (decoder.format !== 'ai-cfd-physical-diffusion-decoder-v1' ||
      decoder.checkpoint_sha256 !== manifest.checkpoint_sha256 || decoder.case_sha256 !== manifest.case_sha256) {
    throw Error('Physical decoder does not match the trajectory checkpoint and geometry for ' + name);
  }
  const physicalUrl = bundleUrl + 'physical/';
  addFiles(physicalUrl, decoderDir, ['decoder.json', 'decoder.onnx']);
  cases.transient.push({
    id: 'transient-' + index, name: view.name ?? names[name] ?? name, bundleUrl,
    inlet: Number((input.readFloatLE(last) * view.velocity_scale_m_s).toPrecision(4)),
    model: '非稳态 · 高维场闭环 · 单帧扩散解码 · WebGPU',
    physicalDecoderUrl: physicalUrl + 'decoder.json',
    checkpointSha256: manifest.checkpoint_sha256, caseSha256: manifest.case_sha256, decoderSha256: decoder.sha256,
  });
  const liveAssets = ['input.f32', 'step.onnx', 'indices.i32', 'fractions.f32'];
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
    inlet: config.inlet_speed_m_s, model: steadyCorrection ? '稳态 · 单次扩散修正 · WebGPU' : '稳态 · WebGPU',
    correctorUrl: values['steady-corrector'] ? '/steady/diffusion' : undefined,
    checkpointSha256: steadyModel.source_sha256, correctorSha256: steadyCorrection?.corrector_sha256,
  });
}
const descriptor = {format: 'ai-cfd-3d-workbench-v2', cases};
data.set('/workbench.json', descriptor);

const mime = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css',
  '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm',
};
const server = createServer(async (request, response) => {
  const path = new URL(request.url, 'http://localhost').pathname;
  if (path === '/favicon.ico') return response.writeHead(204).end();
  if (data.has(path)) return response.writeHead(200, {'content-type': 'application/json'})
    .end(JSON.stringify(data.get(path)));
  const file = routes.get(path);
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
