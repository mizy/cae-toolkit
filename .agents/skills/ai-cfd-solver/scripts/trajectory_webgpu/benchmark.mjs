// @entry Measure unchanged C trajectory graphs with browser hardware WebGPU.
import {createHash} from "node:crypto";
import {once} from "node:events";
import {readFile, mkdir, writeFile} from "node:fs/promises";
import {createServer} from "node:http";
import {dirname, extname, join, resolve} from "node:path";
import {fileURLToPath} from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const argument = (name, fallback) => {
  const i = process.argv.indexOf(name);
  return i === -1 ? fallback : process.argv[i + 1];
};
const bundleArg = process.argv[2];
if (!bundleArg || bundleArg.startsWith("--")) throw Error("Expected bundle directory");
const bundle = resolve(bundleArg);
const modes = argument("--modes", "baseline,resident,capture").split(",");
const rounds = Number(argument("--rounds", "10"));
const report = resolve(argument("--output", join(bundle, "browser-benchmark.json")));
const ortDist = resolve(argument("--ort", join(
  bundle, "../../mac-feedback/runtime/node_modules/onnxruntime-web/dist",
)));
const supported = new Set([
  "baseline", "dense", "resident", "capture", "fused", "fused-capture",
  "compact", "compact-capture", "folded", "folded-capture",
]);
if (!modes.length || modes.some(mode => !supported.has(mode))) {
  throw Error("Unknown trajectory benchmarking mode");
}
if (!Number.isInteger(rounds) || rounds < 1) throw Error("Rounds must be positive");

// Restrict the local server to this benchmark's graphs, runtime and dependencies.
const routes = new Map();
for (const name of ["manifest.json", "input.f32", "reference.f32", "truth.f32",
  "step.onnx", "decoder.onnx", "decoder_all.onnx", "decoder_local_all.onnx",
  "indices.i32", "fractions.f32", "step_fused.onnx", "step_compact.onnx",
  "decoder_folded.onnx"]) {
  routes.set(`/bundle/${name}`, join(bundle, name));
}
for (const name of ["runtime.mjs", "benchmark_page.mjs"]) {
  routes.set(`/runtime/${name}`, join(here, name));
}
for (const name of ["ort.webgpu.min.mjs", "ort-wasm-simd-threaded.jsep.mjs",
  "ort-wasm-simd-threaded.jsep.wasm", "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm"]) {
  routes.set(`/ort/${name}`, join(ortDist, name));
}
const types = {".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json"};
const server = createServer(async (req, res) => {
  if (req.url === "/") {
    res.writeHead(200, {"content-type": "text/html"});
    res.end('<title>Trajectory benchmark</title><link rel="icon" href="data:,">');
    return;
  }
  const path = routes.get(req.url);
  if (!path) { res.writeHead(404).end(); return; }
  try {
    const bytes = await readFile(path);
    res.writeHead(200, {"content-type": types[extname(path)] || "application/octet-stream"});
    res.end(bytes);
  } catch (error) {
    res.writeHead(500).end(String(error));
  }
});
server.listen(0, "127.0.0.1");
await once(server, "listening");
let browser;
try {
  const playwright = await import(process.env.PLAYWRIGHT_MODULE || "playwright");
  browser = await playwright.chromium.launch({channel: "chrome", headless: true});
  const hashes = {};
  for (const name of ["manifest.json", "input.f32", "reference.f32", "truth.f32",
    "step.onnx", "decoder.onnx", "decoder_all.onnx", "decoder_local_all.onnx",
    "indices.i32", "fractions.f32", "step_fused.onnx", "step_compact.onnx",
    "decoder_folded.onnx"]) {
    try { hashes[name] = createHash("sha256").update(await readFile(join(bundle, name))).digest("hex"); }
    catch (error) { if (error.code !== "ENOENT") throw error; }
  }
  const result = {
    format: "ai-cfd-trajectory-webgpu-benchmark-v1", browser: browser.version(),
    bundle, ort_dist: ortDist, rounds, hashes, modes: {},
  };
  for (const mode of modes) {
    const page = await browser.newPage();
    const messages = [];
    page.on("pageerror", error => messages.push({type: "pageerror", message: String(error)}));
    page.on("requestfailed", request => messages.push({
      type: "requestfailed", url: request.url(), reason: request.failure()?.errorText,
    }));
    page.on("response", response => {
      if (response.status() >= 400) messages.push({
        type: "http-error", url: response.url(), status: response.status(),
      });
    });
    page.on("console", message => {
      if (["warning", "error"].includes(message.type())) {
        messages.push({type: message.type(), message: message.text()});
      }
    });
    const pageStart = performance.now();
    try {
      await page.goto(`http://127.0.0.1:${server.address().port}/`);
      const pageLoadMs = performance.now() - pageStart;
      const measured = await page.evaluate(async options => {
        const {benchmark} = await import("/runtime/benchmark_page.mjs");
        return benchmark(options);
      }, {mode, rounds});
      const checks = [measured.first, ...measured.warm];
      const maxAbs = Math.max(...checks.map(run => run.metrics.reference_max_abs));
      const valid = maxAbs <= 2e-4 &&
        !messages.some(message => ["pageerror", "requestfailed", "http-error"].includes(message.type));
      result.modes[mode] = {
        status: valid ? "ok" : "parity-failed", parity_threshold: 2e-4,
        page_load_ms: pageLoadMs, ...measured, messages,
      };
    } catch (error) {
      result.modes[mode] = {status: "error", error: String(error), messages};
    } finally {
      await page.close();
    }
    console.log(`${mode}: ${result.modes[mode].status}`);
    await mkdir(dirname(report), {recursive: true});
    await writeFile(report, JSON.stringify(result, null, 2) + "\n");
  }
  if (process.argv.includes("--audit")) {
    const page = await browser.newPage();
    const logs = [];
    page.on("console", message => logs.push(message.text().replace(/\x1b\[[0-9;]*m/g, "")));
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    try {
      const measured = await page.evaluate(async () => {
        const {audit} = await import("/runtime/benchmark_page.mjs");
        return audit();
      });
      const placements = {};
      let current, target;
      for (const line of logs) {
        const header = line.match(/^=== AUDIT SESSION (\w+) ===$/);
        if (header) {
          current = placements[header[1]] = {
            webgpu_nodes: null, cpu_node_count: 0, cpu_nodes: [], missing_webgpu_ops: [],
          };
          target = null;
          continue;
        }
        if (!current) continue;
        const missing = line.match(/webgpu kernel not found in registries for Op type: ([^ ]+) node name: (.+)$/);
        if (missing) current.missing_webgpu_ops.push({op: missing[1], node: missing[2]});
        const allGpu = line.match(/All nodes placed on \[JsExecutionProvider\]\. Number of nodes: (\d+)/);
        if (allGpu) current.webgpu_nodes = Number(allGpu[1]);
        const cpu = line.match(/Node\(s\) placed on \[CPUExecutionProvider\]\. Number of nodes: (\d+)/);
        if (cpu) { current.cpu_node_count = Number(cpu[1]); target = "cpu"; }
        const gpu = line.match(/Node\(s\) placed on \[JsExecutionProvider\]\. Number of nodes: (\d+)/);
        if (gpu) { current.webgpu_nodes = Number(gpu[1]); target = "gpu"; }
        const node = line.match(/VerifyEachNodeIsAssignedToAnEp\]\s{3}(.+)$/);
        if (node && target === "cpu") current.cpu_nodes.push(node[1]);
      }
      result.operator_audit = {status: "ok", ...measured, placements};
    } catch (error) {
      result.operator_audit = {status: "error", error: String(error)};
      process.exitCode = 1;
    } finally {
      await page.close();
    }
    await writeFile(report, JSON.stringify(result, null, 2) + "\n");
  }
  if (Object.values(result.modes).some(mode => mode.status !== "ok")) process.exitCode = 1;
} finally {
  if (browser) await browser.close();
  await new Promise(resolveClose => server.close(resolveClose));
}
