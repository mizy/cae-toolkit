// @entry Exercise the vehicle preset, moving water markers and probes on real WebGPU.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile, mkdir} from 'node:fs/promises';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const {chromium}=await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const base=process.env.CFD_URL || 'http://127.0.0.1:8741';
const root=fileURLToPath(new URL('../../',import.meta.url));
const out=process.env.CFD_CAR_FRAMES;
if(out)await mkdir(out,{recursive:true});
const browser=await chromium.launch({channel:'chrome',headless:true});
try {
  const page=await browser.newPage({viewport:{width:1180,height:790},reducedMotion:'reduce'});
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  page.on('requestfailed',r=>errors.push(r.url()));
  page.on('response',r=>{if(r.status()>=400)errors.push(r.url());});
  await page.goto(base+'/vof.html?example=car');
  const scene=page.locator('#scene');
  await page.waitForFunction(()=>document.querySelector('#scene').dataset.waterTracers==='700');
  assert.equal(await page.locator('#plot-title').textContent(),'前轮前方水深');
  const nextFrame=()=>page.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))));
  await nextFrame();
  if(out)await scene.screenshot({path:join(out,'frame-000.png')});
  await page.click('#play');
  for(let frame=1;frame<=(out?16:1);frame++){
    await page.waitForFunction(target=>Number(document.querySelector('#scene').dataset.step)>=target,out?frame*26:216,{timeout:90000});
    if(out)await scene.screenshot({path:join(out,'frame-'+String(frame).padStart(3,'0')+'.png')});
  }
  await page.click('#play');await page.waitForFunction(()=>!document.querySelector('#save').disabled);
  const step=Number(await scene.getAttribute('data-step'));
  if(out)await page.screenshot({path:join(out,'car.png')});
  const snapshot=await scene.screenshot(); await page.waitForTimeout(150);
  assert.ok(snapshot.equals(await scene.screenshot()),'paused particles continued to move');
  await page.uncheck('#tracers');await nextFrame();
  assert.equal(await scene.getAttribute('data-water-tracers'),'0');
  assert.ok(!snapshot.equals(await scene.screenshot()),'particle toggle did not change rendered scene');
  await page.selectOption('#quantity','contact');
  assert.ok(Number((await page.textContent('#range')).match(/([0-9.]+) m²/)[1])>0);
  assert.ok(await page.locator('#layer-row').isHidden());
  if(out)await scene.screenshot({path:join(out,'contact.png')});
  await page.check('#tracers'); await page.selectOption('#quantity','speed');
  await page.locator('#layer').fill('9');assert.ok((await page.textContent('#range')).endsWith('m/s'));
  const pending=page.waitForEvent('download');await page.click('#save');
  const report=JSON.parse(await readFile(await(await pending).path(),'utf8'));
  assert.equal(report.history.at(-1).step,step);
  const native=JSON.parse(execFileSync(join(root,'target/release/lightweight-cfd'),
    ['--case',join(root,'web/samples/vof-car.json'),'--steps',String(step),'--json'],{encoding:'utf8',maxBuffer:8e6}));
  assert.equal(report.revision,native.revision);
  const a=report.history.at(-1),b=native.history.at(-1);
  assert.ok(a.front_wheel_water_depth_m>.01 && Math.abs(b.front_wheel_water_depth_m-a.front_wheel_water_depth_m)<.001);
  assert.ok(Math.abs(a.force_x_n-b.force_x_n)<.005*Math.max(1,Math.abs(b.force_x_n)));
  await page.selectOption('#case','rest');
  await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='0' && document.querySelector('#scene').dataset.waterTracers==='0');
  await page.selectOption('#case','car');
  await page.waitForFunction(()=>document.querySelector('#scene').dataset.waterTracers==='700');
  assert.equal(await scene.getAttribute('data-step'),'0');
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({step,time:a.time_s,depth_m:a.front_wheel_water_depth_m,force_n:a.force_x_n,
    volume_error:a.water_relative_error,native_depth_m:b.front_wheel_water_depth_m,native_force_n:b.force_x_n,revision:report.revision,errors}));
} finally {await browser.close();}
