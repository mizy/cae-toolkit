import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import test from 'node:test';

const serverScript = new URL(
  '../scripts/trajectory_webgpu/serve_workbench.mjs',
  import.meta.url,
).pathname;

test('the workbench serves only the shared latent model and archived results', async t => {
  const child = spawn(process.execPath, [serverScript, '--port', '0'], {
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  t.after(() => child.kill());
  let stderr = '';
  child.stderr.setEncoding('utf8');
  child.stderr.on('data', chunk => {stderr += chunk;});
  child.stdout.setEncoding('utf8');
  const address = await new Promise((resolve, reject) => {
    let stdout = '';
    child.stdout.on('data', chunk => {
      stdout += chunk;
      const match = stdout.match(/http:\/\/127\.0\.0\.1:(\d+)\//);
      if (match) resolve(`http://127.0.0.1:${match[1]}`);
    });
    child.once('exit', code => reject(Error(
      `workbench exited with ${code} before listening\n${stderr}`,
    )));
  });
  const descriptorResponse = await fetch(address + '/workbench.json');
  assert.equal(descriptorResponse.status, 200);
  const descriptor = await descriptorResponse.json();
  assert.equal(descriptor.format, 'ai-cfd-3d-workbench-v3');
  assert.equal(descriptor.fieldDecoder, undefined);
  assert.equal(descriptor.latentModel.stepUrl, '/latent/step.onnx');
  assert.equal(descriptor.latentModel.queryUrl, '/latent/query.onnx');
  assert.equal(descriptor.latentModel.correctionGate, 'soft-confidence-v1');
  assert.ok(Math.abs(descriptor.latentModel.gateScale - .6) < 1e-6);
  assert.ok(descriptor.cases.steady.length > 0);
  assert.ok(descriptor.cases.transient.length > 0);
  assert.ok(descriptor.cases.result.length > 0);
  for (const mode of ['steady', 'transient']) {
    for (const entry of descriptor.cases[mode]) {
      assert.ok(entry.latent, `${entry.id} must use the shared latent model`);
    }
  }
  for (const path of [
    '/workbench/runtime.mjs',
    '/workbench/field_steady.mjs',
    '/workbench/live_controls.mjs',
    '/workbench/shared_field_decoder.mjs',
    '/field-decoder/decoder.onnx',
  ]) {
    assert.equal((await fetch(address + path)).status, 404, path);
  }
  child.kill();
  await once(child, 'exit');
});
