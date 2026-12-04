// @entry Serve the isolated experiment and exercise actual WebGPU in local Chrome.
// Pass the benchmark reference JSON and output path; set PLAYWRIGHT_MODULE if installed elsewhere.
import {createServer} from 'node:http';
import {readFile,writeFile} from 'node:fs/promises';
import {once} from 'node:events';
import {createHash} from 'node:crypto';
import {ductCase} from './case.mjs';

if(process.argv[2]==='--case'){
  process.stdout.write(JSON.stringify(ductCase(Number(process.argv[3]??1))));process.exit(0);
}
const [refFile,output]=process.argv.slice(2);
if(!output)throw Error('run.mjs reference.json output.json');
const refs=JSON.parse(await readFile(refFile,'utf8')), reference=refs.at(-1);
if(refs.length<2 || !reference.dp || reference.grid.join(',')!=='192,80,16' ||
   Math.abs(reference.dp/refs[0].dp-1)>.001 || Math.abs(reference.share-refs[0].share)>.0001){
  throw Error('provide two extended and stationary 5 mm reference snapshots');
}
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const base=new URL('./',import.meta.url),pkg=new URL('../../web/pkg/',base);
const allowed=new Map(['study.mjs','case.mjs','lbm.mjs','pressure-profile.mjs'].map(s=>['/'+s,new URL(s,base)]));
for(const s of ['lightweight_cfd.js','lightweight_cfd_bg.wasm'])allowed.set('/pkg/'+s,new URL(s,pkg));
const server=createServer(async(req,res)=>{
  if(req.url==='/'){res.writeHead(200,{'Content-Type':'text/html'}).end('<title>MAC and LBM duct benchmark</title><link rel="icon" href="data:,">');return;}
  const file=allowed.get(req.url);
  if(!file){res.writeHead(404).end();return;}
  try{res.writeHead(200,{'Content-Type':file.pathname.endsWith('.wasm')?'application/wasm':'text/javascript'}).end(await readFile(file));}
  catch{res.end();}
});
server.listen(0,'127.0.0.1');await once(server,'listening');
let browser;
try{
  browser=await chromium.launch({channel:'chrome',headless:true, ...(process.env.CHROME_BIN?{executablePath:process.env.CHROME_BIN}:{})});
  const page=await browser.newPage(),errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  page.on('requestfailed',r=>errors.push(r.url()+' '+r.failure()?.errorText));
  await page.goto('http://127.0.0.1:'+server.address().port);
  const info=await page.evaluate(async()=>{
    const a=await navigator.gpu.requestAdapter();if(!a||a.info.isFallbackAdapter)throw Error('hardware WebGPU unavailable');
    const {vendor,architecture,device,description,isFallbackAdapter}=a.info;
    const {policy}=await import('/study.mjs');
    return {userAgent:navigator.userAgent,adapter:{vendor,architecture,device,description,isFallbackAdapter},policy};
  });
  const report={...info,chrome:browser.version(),config:ductCase(),reference:refs,trials:[],
    sources:Object.fromEntries(await Promise.all([...allowed].map(async ([name,file])=>
      [name,createHash('sha256').update(await readFile(file)).digest('hex')])) )};
  const rounds=Number(process.env.ROUNDS??5);
  for(let round=0;round<=rounds;round++){
    for(const method of round%2?['LBM','MAC']:['MAC','LBM']){
      const row=await page.evaluate(async({method,reference})=>(await import('/study.mjs')).solve(method,{reference}),{method,reference});
      report.trials.push({round,...row});
      console.log(round,method,row.status,row.step,row.totalMs.toFixed(1),row.result.dp,row.result.share,row.result.volumeError);
      await writeFile(output,JSON.stringify(report));
    }
  }
  if(process.env.STUDIES==='1'){
    report.pressureProfile=await page.evaluate(async()=>(await import('/pressure-profile.mjs')).pressureProfile());
    console.log('GPU stage profile',JSON.stringify(report.pressureProfile));
    report.extra=[];
    const studies=[
      ['mac-extended','MAC',{extendS:3}],
      ['lbm-extended','LBM',{extendS:3}],
      ['lbm-larger-step','LBM',{lbmDt:.0025}],
      ['lbm-refined','LBM',{refinement:2}],
      ['mac-longer-step-warmup','MAC',{macDt:.2/28}],['lbm-mid-step-warmup','LBM',{lbmDt:.2/120}],
    ];
    for(let r=0;r<8;r++){
      const alternatives=[['mac-longer-step','MAC',{macDt:.2/28}],['lbm-mid-step','LBM',{lbmDt:.2/120}]];
      studies.push(...(r%2?alternatives.reverse():alternatives));
    }
    for(let r=0;r<3;r++)for(const scale of r%2?[true,false]:[false,true]){
      studies.push([scale?'scaled-neighbour':'neighbour','LBM',{previousSpeed:.019,scale,lbmDt:.2/120}]);
    }
    for(const [name,method,options] of studies){
      const row=await page.evaluate(async({method,options,reference})=>
        (await import('/study.mjs')).solve(method,{...options,reference}),{method,options,reference});
      report.extra.push({name,...row});
      console.log(name,row.status,row.step,row.result.dp,row.result.share,row.warm?.incrementalMs);
      await writeFile(output,JSON.stringify(report));
    }
  }
  if(errors.length)throw Error(errors.join('\n'));
}finally{await browser?.close();server.close();}
