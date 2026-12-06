// @entry Run independent model inference and MAC correction entirely inside hardware Chrome.
// node run.mjs DATA collect|benchmark|solve [CASE.json] (see README)
import {createServer} from 'node:http';
import {once} from 'node:events';
import {readFile,writeFile,mkdir,mkdtemp,rename,rm} from 'node:fs/promises';
import {resolve,dirname,basename,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
import {prepareGeometry} from '../../../ai-cfd-solver/scripts/mac/geometry.mjs';
import {solidMask} from '../duct-webgpu/case.mjs';

const [data,mode,custom]=process.argv.slice(2);
if(!data||!['collect','benchmark','solve','audit'].includes(mode)||mode==='solve'&&!custom)throw Error('run.mjs DATA collect|benchmark|solve [CASE.json]');
const dir=resolve(data),here=dirname(fileURLToPath(import.meta.url)),scripts=dirname(here);
const pkg=resolve(process.env.MAC_PACKAGES||join(dir,'../../lightweight-cfd/duct-warm'));
const ramp=process.env.RAMP==='1';
const ort=resolve(process.env.ORT_DIST||join(dir,'runtime/node_modules/onnxruntime-web/dist'));
const ortBackend=process.env.ORT_BACKEND||'wasm';
if(!['wasm','webgpu'].includes(ortBackend))throw Error('ORT_BACKEND must be wasm or webgpu');
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const solverNames=mode==='collect'?['parent']:mode==='solve'?[process.env.PREDICTOR||'trained']:['parent','trained'];
const methods=mode==='benchmark'?['cold',...solverNames]:solverNames;
await mkdir(dir,{recursive:true});
const routes=new Map();
function allow(prefix,folder,names){for(const n of names)routes.set('/'+prefix+'/'+n,join(folder,n));}
allow('field-feedback',here,['page.mjs']);
allow('duct-warm',join(scripts,'duct-warm'),['trial.mjs','geometry.mjs','seeds.mjs']);
allow('duct-webgpu',join(scripts,'duct-webgpu'),['study.mjs','case.mjs','lbm.mjs']);
allow('mac',resolve(scripts,'../../ai-cfd-solver/scripts/mac'),['geometry.mjs','browser.mjs']);
allow('ort',ort,[
  'ort.wasm.min.mjs',
  'ort.webgpu.min.mjs',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
]);
allow('pkg',process.env.WASM_PACKAGE||join(pkg,ramp?'full':'full-steady'),['lightweight_cfd.js','lightweight_cfd_bg.wasm']);
for(const name of solverNames)allow('models/'+name,(mode==='solve'?(process.env.MODEL_DIR||resolve(scripts,'../../ai-cfd-solver/assets/mac-steady-v1')):join(dir,name)),['model.json','encoder.onnx','decoder.onnx']);
const server=createServer(async(req,res)=>{
  if(req.url==='/'){res.writeHead(200,{'Content-Type':'text/html'}).end('<title>AI CFD and MAC</title><link rel="icon" href="data:,">');return;}
  if(!routes.has(req.url)){res.writeHead(404).end();return;}
  try{const file=await readFile(routes.get(req.url));
    const ext=req.url.split('.').pop(),mime={mjs:'text/javascript',js:'text/javascript',wasm:'application/wasm',json:'application/json'};
    res.writeHead(200,{'Content-Type':mime[ext]||'application/octet-stream'}).end(file);
  }catch(e){res.writeHead(500).end(String(e));}
});

async function publishSample(path,cfg,row,run,model,solver) {
  const final=run.history.at(-1),p=solver.policy;
  if(run.status!=='passed'||!final.accurate||final.streak<p.streak||!(run.maxDiv<=.0005)
    ||!['velocity','pressure','share','drop'].every(k=>final.delta[k]<=p[k])
    ||final.massImbalance>p.massImbalance||final.volumeError>p.volumeError)throw Error('Unaccepted feedback');
  const bytes=Buffer.from(run.field,'base64'),field=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.length/4);
  const g=prepareGeometry(cfg,model.side),speed=cfg.inlet_speed_m_s;
  if(field.length!==4*g.solid.length+1||!field.every(Number.isFinite)||field.at(-1)>.0005)
    throw Error('Invalid accepted MAC field');
  const volume=new Float32Array(4*g.wet.length);
  for(let q=0;q<g.wet.length;q++){
    const i=g.wet[q]*4;
    for(let d=0;d<3;d++)volume[4*q+d]=field[i+d]/speed;
    volume[4*q+3]=2*(field[i+3]-cfg.outlet_pressure_pa)/(cfg.density_kg_m3*speed**2);
  }
  const temp=await mkdtemp(path+'.partial-');
  try{
    const hashes={};
    for(const [name,array] of Object.entries({upper:g.upper,conditions:g.conditions,surface:g.surface,
      coords:g.coords,features:g.features,volume})){
      const raw=Buffer.from(array.buffer,array.byteOffset,array.byteLength);
      hashes[name]=hash(raw);await writeFile(join(temp,name+'.f32'),raw);
    }
    const maskHash=hash(solidMask(cfg));
    if(maskHash!==row.maskHash)throw Error('Case geometry changed during solve');
    await writeFile(join(temp,'sample.json'),JSON.stringify({...row,target_kind:'accepted_steady_volume',
      status:run.status,verification:{basis:'MAC steady windows and per-step conservation',fineReference:null},sourceCase:cfg,caseSha256:hash(JSON.stringify(cfg)),solver:solver.full,policy:p,
      producingCheckpoint:model.source_sha256,fallback:run.fallback??false,rejectedReason:run.rejectedReason,
      sha256:hashes,acceptedFieldSha256:hash(bytes),side:model.side,step:run.step,dt:cfg.time_step_s,
      maxDiv:run.maxDiv,lastWindow:final,geometryEncoder:'sampled',referenceSpeed:speed,referenceLength:cfg.grid_cells[1]*cfg.cell_size_m},null,2));
    try{await rename(temp,path);}
    catch(e){
      if(!['EEXIST','ENOTEMPTY'].includes(e.code))throw e;
      const existing=JSON.parse(await readFile(join(path,'sample.json'),'utf8'));
      if(existing.caseSha256!==hash(JSON.stringify(cfg))||existing.producingCheckpoint!==model.source_sha256||
        existing.solver!==solver.full||existing.acceptedFieldSha256!==hash(bytes))
        throw Error('A different accepted sample already occupies '+path+'; choose another SAMPLE_OUT or corpus');
    }
    return path;
  }finally{await rm(temp,{recursive:true,force:true});}
}
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
server.listen(0,'127.0.0.1');await once(server,'listening');
let browser;
try{
  browser=await chromium.launch({channel:'chrome',headless:true});
  const page=await browser.newPage(),errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  page.on('requestfailed',r=>errors.push(r.url()+' '+r.failure()?.errorText));
  await page.goto('http://127.0.0.1:'+server.address().port);
  const info=await page.evaluate(async options=>{
    const adapter=await navigator.gpu.requestAdapter();
    if(!adapter||adapter.info.isFallbackAdapter)throw Error('Hardware WebGPU unavailable');
    let inferenceAdapter=adapter;
    const trace={request_device:0,queue_submit:0,buffers_created:0,compute_pipelines_created:0};
    if(options.backend==='webgpu') {
      inferenceAdapter=new Proxy(adapter,{get(target,property){
        const value=Reflect.get(target,property,target);
        if(property==='requestDevice')return async(...args)=>{
          trace.request_device++;
          const device=await value.apply(target,args);
          const submit=device.queue.submit.bind(device.queue);
          device.queue.submit=commands=>{trace.queue_submit++;return submit(commands);};
          const createBuffer=device.createBuffer.bind(device);
          device.createBuffer=descriptor=>{trace.buffers_created++;return createBuffer(descriptor);};
          const createPipeline=device.createComputePipelineAsync?.bind(device);
          if(createPipeline)device.createComputePipelineAsync=async(...pipeline)=>{
            trace.compute_pipelines_created++;
            return createPipeline(...pipeline);
          };
          return device;
        };
        return typeof value==='function'?value.bind(target):value;
      }});
    }
    const started=performance.now();
    const page=await import('/field-feedback/page.mjs');
    const initialized=await page.init(options.names,{backend:options.backend,adapter:inferenceAdapter});
    return {
      adapter:[adapter.info.vendor,adapter.info.architecture],
      webgpuTrace:{...trace,init_ms:performance.now()-started},
      ...initialized,
    };
  },{names:solverNames,backend:ortBackend});
  let cases;
  if(custom){
    const c=JSON.parse(await readFile(custom,'utf8'));c.grid_cells??=[96,40,8];
    cases=[{name:basename(custom,'.json'),split:'unassigned',family:'user',maskHash:hash(solidMask(c)),config:c}];
  }else cases=JSON.parse(await readFile(join(dir,'cases.json'),'utf8')).filter(c=>
    mode==='collect'?['train','validation'].includes(c.split):c.split==='test');
  const refs=mode==='benchmark'?JSON.parse(await readFile(join(dir,'fine.json'),'utf8')):{};
  const report={...info,ramp,ortBackend,chrome:browser.version(),trials:[],errors};
  const reportFile=process.env.REPORT||join(dir,mode+'.json'),rounds=mode==='benchmark'?Number(process.env.ROUNDS||5):0;
  for(let round=0;round<=rounds;round++)for(let i=0;i<cases.length;i++){
    const row=cases[(i+round)%cases.length],cfg=row.config||JSON.parse(await readFile(join(dir,row.name+'.json'),'utf8'));
    cfg.grid_cells??=[96,40,8];
    cfg.outlet_pressure_pa??=0;cfg.density_kg_m3??=1;
    if(cfg.grid_cells.join(',')!=='96,40,8')throw Error('This MAC package expects a 96 × 40 × 8 grid');
    if(!custom)cfg.time_step_s=.2/28;
    if(!(cfg.time_step_s>0 && cfg.time_step_s<=.2))throw Error('Set a finite stable physical time step up to the monitoring interval');
    cfg.max_fractional_volume_imbalance_per_step=Math.min(cfg.max_fractional_volume_imbalance_per_step??Infinity,
      cfg.time_step_s*.0005);
    if(mode==='audit'){
      const result=await page.evaluate(async({cfg,first})=>(await import('/field-feedback/page.mjs')).audit(cfg,
        {parity:true,fallback:first}),{cfg,first:i===0});
      for(const method of solverNames){
        await writeFile(join(dir,row.name+'-'+method+'.parity.f32'),Buffer.from(result[method].values,'base64'));
        delete result[method].values;
      }
      report.trials.push({name:row.name,status:'passed',...result});
      await writeFile(reportFile,JSON.stringify(report));
      continue;
    }
    for(let j=0;j<methods.length;j++){
      const method=methods[(j+2*round+i)%methods.length],capture=mode!=='benchmark';
      const series=refs[row.name];
      if(series){
        const first=series.at(-2),last=series.at(-1);
        if(!first||Math.abs(first.dp/last.dp-1)>.001||Math.abs(first.share-last.share)>.0001)
          throw Error('Reference still changing for '+row.name);
      }
      const t=await page.evaluate(async args=>(await import('/field-feedback/page.mjs')).run(...args),
        [cfg,method,series?.at(-1)||null,capture,ramp]);
      if(t.status==='passed'&&capture)t.feedbackDirectory=await publishSample(mode==='solve'?
        (process.env.SAMPLE_OUT||join(dir,row.name+'-feedback')):join(dir,row.name),cfg,row,t,info.startup[method],info.solver);
      delete t.field;
      report.trials.push({round,name:row.name,family:row.family,method,...t});
      console.log(round,row.name,method,t.status,t.fallback,t.step,Math.round(t.totalMs),t.result.dp,t.result.share,t.rejectedReason??'');
      await writeFile(reportFile,JSON.stringify(report));
    }
  }
  if(errors.length || report.trials.some(t=>t.status!=='passed'))process.exitCode=1;
}finally{await browser?.close();server.close();}
