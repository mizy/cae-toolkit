// @entry Repeat a counterbalanced hardware WebGPU study with fresh solver state for each trial.
import {createServer} from 'node:http';
import {readFile,writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {once} from 'node:events';
import {createHash} from 'node:crypto';
import {heldout,key} from './geometry.mjs';
const dir=resolve(process.argv[2]), output=resolve(process.argv[3]);
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const files=new Map(),steadyInlet=Boolean(process.env.STEADY_INLET);
for(const [folder,names] of [['duct-warm',['geometry','seeds','trial']],['duct-webgpu',['case','study','lbm']]]) {
  for(const name of names) files.set('/'+folder+'/'+name+'.mjs',new URL('../'+folder+'/'+name+'.mjs',import.meta.url));
}
for(const [route,path] of [['pkg','full'],['half','half']]) for(const f of ['lightweight_cfd.js','lightweight_cfd_bg.wasm'])
  files.set('/'+route+'/'+f,dir+'/'+path+(steadyInlet?'-steady':'')+'/'+f);
for(const f of ['model.json','modes.f32','y0a0.f32'])files.set('/asset/'+f,dir+'/'+f);
const server=createServer(async(req,res)=>{
  if(req.url==='/'){res.writeHead(200,{'Content-Type':'text/html'}).end('<title>3D MAC held-out benchmark</title><link rel="icon" href="data:,">');return;}
  if(!files.has(req.url)){res.writeHead(404).end();return;}
  try {
    const ext=req.url.split('.').pop();
    res.writeHead(200,{'Content-Type':({json:'application/json',f32:'application/octet-stream',wasm:'application/wasm'})[ext]??'text/javascript',
      'Cache-Control':'no-store'}).end(await readFile(files.get(req.url)));
  }catch(e){res.destroy(e);}
});
server.listen(0,'127.0.0.1');await once(server,'listening');
let browser;
try{
  browser=await chromium.launch({channel:'chrome',headless:true});
  const page=await browser.newPage(),errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  page.on('requestfailed',r=>errors.push(r.url()+' '+r.failure()?.errorText));
  await page.goto('http://127.0.0.1:'+server.address().port);
  const report=await page.evaluate(async()=>{
    const a=await navigator.gpu.requestAdapter();
    if(!a||a.info.isFallbackAdapter)throw Error('hardware WebGPU unavailable');
    const {vendor,architecture,device,description,isFallbackAdapter}=a.info;
    return {...await (await import('/duct-warm/trial.mjs')).prepare(),adapter:{vendor,architecture,device,description,isFallbackAdapter}};
  });
  const measures=JSON.parse(await readFile(dir+'/labels.json','utf8'));
  report.chrome=browser.version();report.heldout=heldout;report.trials=[];report.errors=errors;
  const methods=process.env.METHODS?.split(',')??['cold','old','coarse','ai'];
  const resident=Boolean(process.env.RESIDENT);report.resident=resident;report.steadyInlet=steadyInlet;
  if(resident)report.preloadMs=await page.evaluate(async()=>(await import('/duct-warm/trial.mjs')).preload());
  const rounds=Number(process.env.ROUNDS??8), poses=process.env.SMOKE?[heldout[0]]:heldout;
  if(!process.env.SMOKE)report.hashes=Object.fromEntries(await Promise.all([...files].map(async([label,path])=>
    [label,createHash('sha256').update(await readFile(path)).digest('hex')])));
  for(let r=0;r<=rounds;r++) for(let p=0;p<poses.length;p++) for(let m=0;m<methods.length;m++){
    const method=methods[(m+2*r+p)%methods.length], pose=poses[(p+r)%poses.length];
    const reference=measures[key(pose)].at(-1);
    try {
      const result=await page.evaluate(async({pose,method,reference,resident,steadyInlet})=>
        (await import('/duct-warm/trial.mjs')).trial(pose,method,reference,resident,steadyInlet),{pose,method,reference,resident,steadyInlet});
      report.trials.push({r,pose,method,...result});
      console.log(r,key(pose),method,result.status,result.step,result.totalMs.toFixed(1),result.result.dp,result.result.share);
    } catch(e) {
      report.trials.push({r,pose,method,status:'failed',error:String(e)});
      console.error('failed',key(pose),method,String(e));
    }
    await writeFile(output,JSON.stringify(report));
  }
  if(errors.length || report.trials.some(t=>t.status==='failed'))process.exitCode=1;
}finally{await browser?.close();server.close();}
