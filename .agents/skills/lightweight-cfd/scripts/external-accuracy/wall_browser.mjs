// @entry Compare cold-start wall schemes in Chrome WebGPU using the native validation window schedule.
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {readFile, writeFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const [caseFile, output, repetitions = '3'] = process.argv.slice(2);
if (!output || !Number.isInteger(+repetitions) || +repetitions < 1) {
  throw Error('wall_browser.mjs CASE.json REPORT.json [rounds]');
}
const cfg = JSON.parse(await readFile(caseFile, 'utf8'));
// The pressure planes and mid-block gap quadrature below belong to this one geometry.
const [nx, ny, nz] = cfg.grid_cells;
const scale = nx / 96;
assert.ok((scale === 1 || scale === 2) && ny === 40*scale && nz === 8*scale && Math.abs(cfg.cell_size_m*scale-.01)<1e-8);
const expectedRuns = [];
for (let z=scale; z<7*scale; z++) for (let y=16*scale; y<26*scale; y++) {
  expectedRuns.push([32*scale+nx*(y+ny*z),14*scale]);
}
assert.deepEqual(cfg.geometry.solid_runs,expectedRuns,'expected the centered laminar-gap block');
assert.equal(cfg.inlet,'uniform');
const pkg = scale === 2 ? 'pkg-refined' : 'pkg';
const dir = fileURLToPath(new URL('../../web/'+pkg+'/', import.meta.url));
const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const server = createServer(async (req,res) => {
  if (req.url === '/') {
    res.setHeader('Content-Type','text/html');
    return res.end('<title>Wall flux validation</title><link rel="icon" href="data:,">');
  }
  const file = req.url.slice(1);
  if (!['lightweight_cfd.js','lightweight_cfd_bg.wasm'].includes(file)) {
    res.writeHead(404).end(); return;
  }
  try {
    res.setHeader('Content-Type',file.endsWith('.js')?'text/javascript':'application/wasm');
    res.end(await readFile(join(dir,file)));
  } catch (e) { res.writeHead(500).end(String(e)); }
});
server.listen(0,'127.0.0.1');
await once(server,'listening');
let browser;
try {
  browser = await chromium.launch({channel:'chrome',headless:true});
  const page = await browser.newPage(), errors = [];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('console',m=>{if (m.type()==='error') errors.push(m.text());});
  page.on('requestfailed',r=>errors.push(r.url()));
  page.on('response',r=>{if (r.status()>=400) errors.push(r.url());});
  await page.goto('http://127.0.0.1:'+server.address().port);
  const gpu = await page.evaluate(async () => {
    const a = await navigator.gpu.requestAdapter();
    if (!a || a.info.isFallbackAdapter) throw Error('hardware WebGPU required');
    const lib = await import('/lightweight_cfd.js');
    await lib.default();
    return {vendor:a.info.vendor, architecture:a.info.architecture, revision:lib.solver_revision()};
  });
  const report = {gpu,chrome:browser.version(),case:cfg,trials:[]};
  for (let round=0;round<+repetitions;round++) {
    for (const mode of round%2 ? ['quadratic','linear'] : ['linear','quadratic']) {
      const trial = await page.evaluate(async ({cfg,mode})=>{
        const {Solver} = await import('/lightweight_cfd.js');
        const [nx,ny,nz] = cfg.grid_cells, h = cfg.cell_size_m, dt = cfg.time_step_s;
        const start = performance.now();
        const solver = await Solver.from_case_json(JSON.stringify({...cfg,wall_flux:mode}));
        const device = solver.gpu_device();
        const setupMs = performance.now()-start;
        const windows = [];
        let step=0, peakDiv=0, lastDrag=0;
        try {
          for (let w=0;w<2;w++) {
            const sum = new Float64Array(nx*ny*nz*4);
            let drag=0;
            for (let sample=1;sample<=6;sample++) {
              const target = Math.round((24+w*3+sample*.5)/dt);
              while (step<target) {
                const count=Math.min(32,target-step);
                const frame = await solver.frames(cfg.inlet_speed_m_s,Math.floor(nz/2),cfg.pressure!=='baseline',count);
                const stride=frame.length/count;
                lastDrag=frame.at(-stride);
                for (let i=4;i<frame.length;i+=stride) peakDiv=Math.max(peakDiv,frame[i]);
                step += count;
              }
              drag += lastDrag*nz*h;
              const field = await solver.volume_frame();
              for (let i=0;i<sum.length;i++) sum[i]+=field[i]/6;
            }
            let dp=0,gap=0;
            for (let z=0;z<nz;z++) for (let y=0;y<ny;y++) {
              const row=4*nx*(y+ny*z);
              const p=x=>(sum[row+4*Math.round(x/h)+3]+sum[row+4*(Math.round(x/h)-1)+3])/2;
              dp+=p(.10)-p(.86);
              if ((y+.5)*h>.16 && (y+.5)*h<.26 && ((z+.5)*h<.01 || (z+.5)*h>.07)) {
                let u=cfg.inlet_speed_m_s;
                for (let i=0;i<Math.round(.39/h);i++) u=2*sum[row+4*i]-u;
                gap+=u*h*h;
              }
            }
            windows.push({dpPa:dp/(ny*nz),gapM3s:gap,dragN:drag/6});
          }
          return {setupMs,totalMs:performance.now()-start,step,peakDiv,windows};
        } finally {solver.free();device.destroy();}
      },{cfg,mode});
      assert(Number.isFinite(trial.totalMs) && trial.peakDiv<=1.001*cfg.max_fractional_volume_imbalance_per_step/cfg.time_step_s);
      assert(trial.windows.every(w=>Object.values(w).every(Number.isFinite)));
      report.trials.push({round,mode,...trial});
      console.log(round,mode,Math.round(trial.totalMs),trial.windows.at(-1));
      await writeFile(output,JSON.stringify(report,null,2)+'\n');
    }
  }
  assert.deepEqual(errors,[]);
} finally {await browser?.close(); server.close();}
