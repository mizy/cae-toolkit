// @entry Exercise gas-pocket contours, fixed-volume diagnostics and the native/WebGPU case.
import assert from 'node:assert/strict';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const root=fileURLToPath(new URL('../../',import.meta.url));
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const base=process.env.CFD_URL||'http://127.0.0.1:8741';
const out=process.env.CFD_DEGAS_FRAMES;
if(out)await mkdir(out,{recursive:true});
const browser=await chromium.launch({channel:'chrome',headless:true});
try {
  const page=await browser.newPage({viewport:{width:1160,height:790},reducedMotion:'reduce'});
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('console',e=>{if(e.type()==='error')errors.push(e.text());});
  page.on('requestfailed',r=>errors.push(r.url()));
  page.on('response',r=>{if(r.status()>=400)errors.push(r.url());});
  await page.goto(base+'/vof.html?example=degas');
  const scene=page.locator('#scene');
  await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='0');
  assert.equal(await page.textContent('#plot-title'),'监测区气量');
  const initial=parseFloat(await page.textContent('#lower-gas'));
  assert.ok(Math.abs(initial-329.84)<1);
  if(out)await scene.screenshot({path:join(out,'frame-000.png')});
  await page.click('#play');
  for(let i=1;i<=(out?17:1);i++){
    await page.waitForFunction(n=>Number(document.querySelector('#scene').dataset.step)>=n, out?i*80:800,{timeout:90000});
    if(out)await scene.screenshot({path:join(out,'frame-'+String(i).padStart(3,'0')+'.png')});
  }
  await page.click('#play');
  await page.waitForFunction(()=>!document.querySelector('#save').disabled);
  const step=Number(await scene.getAttribute('data-step'));
  const end=parseFloat(await page.textContent('#lower-gas'));
  assert.ok(end<.65*initial);
  await page.selectOption('#curve','void');
  assert.equal(await page.textContent('#plot-units'),'%');
  await page.selectOption('#quantity','gas');
  assert.match(await page.textContent('#range'),/0 液体.*1 空气/);
  assert.ok(await page.locator('#layer-row').isVisible());
  if(out)await page.screenshot({path:join(out,'fraction.png')});
  const save=page.waitForEvent('download');await page.click('#save');
  const r=JSON.parse(await readFile(await(await save).path(),'utf8'));
  const fieldSave=page.waitForEvent('download');await page.click('#save-field');
  const bytes=await readFile(await(await fieldSave).path());
  const field=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4);
  const [nx,ny,nz]=r.case.grid,h=r.case.size_m.map((s,a)=>s/r.case.grid[a]);
  let gas=0;
  for(let k=0;k<nz;k++)for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
    const fraction=field[4*(i+nx*(j+ny*k))+3];
    gas+=(1-fraction)*Math.max(0,Math.min(1,r.case.entrainment.monitor_height_m/h[1]-j))*h[0]*h[1]*h[2];
  }
  const m=r.history.at(-1);
  assert.ok(Math.abs(gas-m.lower_gas_m3)<2e-10);
  assert.ok(m.max_div_dt<=r.case.max_div_dt && Math.abs(m.water_relative_error)<.001);
  const native=JSON.parse(execFileSync(join(root,'target/release/lightweight-cfd'),
    ['--case',join(root,'web/samples/vof-degas.json'),'--steps',String(step),'--json'],{encoding:'utf8',maxBuffer:5e6}));
  assert.equal(native.revision,r.revision);
  const nativeGas=native.history.at(-1).lower_gas_m3;
  assert.ok(Math.abs(nativeGas-gas)<.02*r.history[0].lower_gas_m3);
  await page.click('#reset');await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='0');
  assert.equal(parseFloat(await page.textContent('#lower-gas')),initial);
  await page.selectOption('#case','rest');
  await page.waitForFunction(()=>document.querySelector('#lower-gas-row').hidden);
  assert.equal(await page.textContent('#plot-title'),'水位 H4');
  assert.deepEqual(errors,[]);
  const result={revision:r.revision,step,time_s:m.time_s,gas_ml:gas*1e6,native_gas_ml:nativeGas*1e6,initial_ml:initial,errors};
  if(out)await writeFile(join(out,'browser.json'),JSON.stringify(result,null,2));
  console.log(JSON.stringify(result));
} finally { await browser.close(); }
