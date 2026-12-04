// @entry Exercise the real water-tank page and compare accepted Chrome fields with native output.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtemp, readFile,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const root=fileURLToPath(new URL('../../',import.meta.url));
const base=process.env.CFD_URL||'http://127.0.0.1:8741';
const cli=process.env.CFD_BIN||join(root,'target/release/lightweight-cfd');
const dir=await mkdtemp(join(tmpdir(),'vof-browser-'));
const browser=await chromium.launch({channel:'chrome',headless:true});
const errors=[];
try{
  const page=await browser.newPage({viewport:{width:1250,height:820},reducedMotion:'reduce'});
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  page.on('requestfailed',r=>errors.push(r.url()));
  page.on('response',r=>{if(r.status()>=400)errors.push(r.status()+' '+r.url());});
  await page.goto(base+'/vof.html');
  await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='0',null,{timeout:45000});
  assert.equal(await page.inputValue('#momentum-scheme'),'muscl_minmod');
  await page.click('#single');await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='1');
  await page.click('#play');
  await page.waitForFunction(()=>Number(document.querySelector('#scene').dataset.step)>=200);
  await page.click('#play');await page.waitForFunction(()=>!document.querySelector('#save').disabled);
  for(const q of ['pressure','speed','alpha']){
    await page.selectOption('#quantity',q);assert.ok((await page.textContent('#range')).includes('–'));
  }
  await page.selectOption('#quantity','surface');
  if(process.env.CFD_SCREENSHOT)await page.screenshot({path:process.env.CFD_SCREENSHOT});
  const download=page.waitForEvent('download');await page.click('#save');
  const saved=JSON.parse(await readFile(await (await download).path(),'utf8'));
  assert.equal(saved.case.momentum_scheme,'muscl_minmod');
  assert.ok(saved.history.length>=201 && saved.history.at(-1).step===saved.history.length-1);
  const snap=page.waitForEvent('download');await page.click('#save-field');
  const bytes=await readFile(await(await snap).path());
  assert.equal(bytes.length,32*saved.case.grid.reduce((a,b)=>a*b,1));
  await page.selectOption('#curve','H2');assert.equal(await page.textContent('#plot-title'),'水位 H2');
  await page.locator('#baffle summary').click();await page.fill('#baffle-x','2.12');
  await page.click('#apply-baffle');await page.waitForFunction(()=>document.querySelector('#case').value==='custom' && document.querySelector('#scene').dataset.step==='0');
  const changed=page.waitForEvent('download');await page.click('#save');
  const revised=JSON.parse(await readFile(await(await changed).path(),'utf8'));assert.equal(revised.case.obstacle_m[0][0],2.12);
  await page.click('#single');await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='1');
  await page.selectOption('#momentum-scheme','upwind');
  await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='0' && !document.querySelector('#single').disabled);
  await page.click('#single');await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='1');
  await page.click('#reset');await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='0' && !document.querySelector('#single').disabled);
  assert.equal(await page.inputValue('#momentum-scheme'),'upwind');
  const first=page.waitForEvent('download');await page.click('#save');
  const firstRun=JSON.parse(await readFile(await(await first).path(),'utf8'));
  assert.equal(firstRun.case.momentum_scheme,'upwind');
  assert.deepEqual(firstRun.case.obstacle_m,revised.case.obstacle_m);
  await page.selectOption('#case','rest');
  await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='0' && !document.querySelector('#single').disabled);
  assert.equal(await page.inputValue('#momentum-scheme'),'muscl_minmod');
  await page.click('#single');await page.waitForFunction(()=>document.querySelector('#scene').dataset.step==='1');
  await page.locator('#file').setInputFiles({name:'upwind.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(firstRun.case))});
  await page.waitForFunction(()=>document.querySelector('#case').value==='custom' && document.querySelector('#scene').dataset.step==='0' && !document.querySelector('#single').disabled);
  assert.equal(await page.inputValue('#momentum-scheme'),'upwind');
  const ref=join(dir,'dam.f32'),steps=192;
  const native=JSON.parse(execFileSync(cli,['--case',join(root,'web/samples/vof-dam.json'),'--steps',String(steps),'--field',ref],{encoding:'utf8',maxBuffer:4e6}));
  const result=await page.evaluate(async ({cfg,steps})=>{
    const adapter=await navigator.gpu.requestAdapter();
    if(!adapter||adapter.info.isFallbackAdapter)throw Error('hardware WebGPU required');
    const {VofTank}=await import('./pkg-vof/lightweight_cfd_vof.js');
    const start=performance.now();
    const s=await VofTank.from_json(JSON.stringify(cfg));
    try{
      let m;
      for(let i=0;i<steps;i+=16)m=JSON.parse(await s.advance_json(Math.min(16,steps-i))).at(-1);
      const f=await s.volume_field();
      return {m,field:Array.from(f),revision:s.revision(),bytes:s.allocated_bytes(),seconds:(performance.now()-start)/1000,
        adapter:adapter.info.architecture};
    } finally{s.free();}
  },{cfg:native.case,steps});
  assert.equal(result.revision,native.revision);assert.equal(result.bytes,native.gpu_buffer_bytes);
  const raw=await readFile(ref),v=new Float32Array(raw.buffer,raw.byteOffset,raw.length/4);
  const n=native.case.grid.reduce((a,b)=>a*b,1),max={alpha:0,pressurePa:0,faceSpeed:0},sum={alpha:0,pressurePa:0,faceSpeed:0};
  let fluid=0;assert.equal(v.length,result.field.length);
  for(let i=0;i<n;i++){
    assert.equal(result.field[4*(n+i)+1],v[4*(n+i)+1]);
    if(v[4*(n+i)+1])continue;
    fluid++;
    for(const [key,idx] of [['alpha',4*i+3],['pressurePa',4*(n+i)],['faceSpeed',4*i],['faceSpeed',4*i+1],['faceSpeed',4*i+2]]){
      const d=Math.abs(v[idx]-result.field[idx]);max[key]=Math.max(max[key],d);sum[key]+=d*d;
    }
  }
  const rms=Object.fromEntries(Object.entries(sum).map(([k,v])=>[k,Math.sqrt(v/(fluid*(k==='faceSpeed'?3:1)))]));
  assert.ok(rms.alpha<.002 && rms.faceSpeed<.01 && rms.pressurePa<10,JSON.stringify({rms,max}));
  assert.ok(Math.abs(result.m.water_relative_error)<.001 && result.m.max_div_dt<=native.case.max_div_dt);
  assert.deepEqual(errors,[]);
  const summary={browser:browser.version(),adapter:result.adapter,revision:result.revision,step:steps,fluid_cells:fluid,
    allocated_gpu_bytes:result.bytes,rms,max,web:result.m,native:native.history.at(-1),browser_wall_s:result.seconds,native_wall_s:native.wall_s,
    ui_export_steps:saved.history.length-1};
  if(process.env.CFD_WEB_REPORT)await writeFile(process.env.CFD_WEB_REPORT,JSON.stringify(summary,null,2)+'\n');
  console.log(JSON.stringify(summary));
}finally{await browser.close();}
