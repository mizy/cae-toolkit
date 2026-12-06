// @entry Compare base and diffusion-corrected steady fields in hardware-browser ORT.
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createServer} from 'node:http';
import {dirname,extname,join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const [dataArg,modelArg,correctorArg]=process.argv.slice(2);
if(!dataArg||!modelArg||!correctorArg) {
  throw Error(
    'node browser_benchmark.mjs DATA MODEL CORRECTOR ' +
    '[--backends webgpu,wasm] [--rounds N] [--case NAME]',
  );
}

function argument(name,fallback) {
  const index=process.argv.indexOf(name);
  return index<0?fallback:process.argv[index+1];
}

const data=resolve(dataArg),model=resolve(modelArg),corrector=resolve(correctorArg);
const here=dirname(fileURLToPath(import.meta.url));
const ort=resolve(process.env.ORT_DIST||
  join(data,'runtime/node_modules/onnxruntime-web/dist'));
const reportPath=resolve(process.env.REPORT||
  join(data,'steady-webgpu-benchmark.json'));
const backends=argument('--backends',process.env.ORT_BACKENDS||'webgpu')
  .split(',').filter(Boolean);
const rounds=Number(argument('--rounds',process.env.ROUNDS||10));
const caseFilter=argument('--case',process.env.CASE||'');

if(!backends.length||backends.some(name=>!['wasm','webgpu'].includes(name)))
  throw Error('Backends must be wasm or webgpu');
if(!Number.isInteger(rounds)||rounds<1)throw Error('rounds must be positive');

const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const rows=JSON.parse(await readFile(join(data,'cases.json'),'utf8'))
  .filter(row=>row.split==='validation'&&(!caseFilter||row.name===caseFilter));
if(!rows.length)throw Error('No matching validation cases');

const cases=[];
for(const row of rows) {
  const sampleDir=join(data,row.name);
  const sample=JSON.parse(await readFile(join(sampleDir,'sample.json'),'utf8'));
  const target=await readFile(join(sampleDir,'volume.f32'));
  if(sample.status!=='passed'||sample.split!==row.split||
      sample.maskHash!==row.maskHash)
    throw Error('Invalid validation sample metadata for '+row.name);
  if(hash(target)!==sample.sha256.volume)
    throw Error('Validation target checksum mismatch for '+row.name);
  cases.push({...row,cfg:sample.sourceCase,sampleDir,targetBytes:target.length});
}

const routes=new Map();
function allow(prefix,folder,names) {
  for(const name of names)routes.set('/'+prefix+'/'+name,join(folder,name));
}
allow('mac',here,['browser.mjs','geometry.mjs']);
allow('ort',ort,[
  'ort.wasm.min.mjs',
  'ort.webgpu.min.mjs',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
]);
allow('model',model,['model.json','encoder.onnx','decoder.onnx']);
allow('corrector',corrector,['corrector.json','corrector.onnx']);
for(const row of cases) {
  allow('samples/'+row.name,row.sampleDir,[
    'sample.json',
    'upper.f32',
    'conditions.f32',
    'surface.f32',
    'coords.f32',
    'features.f32',
    'volume.f32',
  ]);
}

const mime={
  '.mjs':'text/javascript',
  '.js':'text/javascript',
  '.wasm':'application/wasm',
  '.json':'application/json',
};
const server=createServer(async(request,response)=>{
  if(request.url==='/') {
    response.writeHead(200,{'content-type':'text/html'});
    response.end('<title>AI CFD WebGPU benchmark</title><link rel="icon" href="data:,">');
    return;
  }
  const path=routes.get(request.url);
  if(!path) {
    response.writeHead(404).end();
    return;
  }
  try {
    const bytes=await readFile(path);
    response.writeHead(200,{
      'content-type':mime[extname(path)]??'application/octet-stream',
    }).end(bytes);
  } catch(error) {
    response.writeHead(500).end(String(error));
  }
});

server.listen(0,'127.0.0.1');
await once(server,'listening');
const playwright=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const browser=await playwright.chromium.launch({channel:'chrome',headless:true});

function median(values) {
  const sorted=[...values].sort((a,b)=>a-b);
  const middle=Math.floor(sorted.length/2);
  return sorted.length%2?
    sorted[middle]:(sorted[middle-1]+sorted[middle])/2;
}

try {
  const report={
    format:'ai-cfd-mac-steady-webgpu-benchmark-v1',
    chrome:browser.version(),
    ort_dist:ort,
    model,
    corrector,
    rounds,
    cases:cases.map(row=>row.name),
    backends:{},
    errors:[],
  };
  for(const backend of backends) {
    const page=await browser.newPage();
    const messages=[];
    page.on('pageerror',error=>messages.push(['pageerror',String(error)]));
    page.on('console',message=>{
      if(['error','warning'].includes(message.type()))
        messages.push([message.type(),message.text()]);
    });
    await page.goto('http://127.0.0.1:'+server.address().port);
    let result;
    try {
      result=await page.evaluate(async options=>{
        const adapter=await navigator.gpu.requestAdapter({
          powerPreference:'high-performance',
          forceFallbackAdapter:false,
        });
        if(!adapter||adapter.info.isFallbackAdapter)
          throw Error('Hardware WebGPU adapter unavailable');

        const trace={
          request_device:0,
          queue_submit:0,
          buffers_created:0,
          compute_pipelines_created:0,
        };
        const inferenceAdapter=new Proxy(adapter,{get(target,property){
          const value=Reflect.get(target,property,target);
          if(property==='requestDevice')return async(...args)=>{
            trace.request_device++;
            const device=await value.apply(target,args);
            const submit=device.queue.submit.bind(device.queue);
            device.queue.submit=commands=>{
              trace.queue_submit++;
              return submit(commands);
            };
            const createBuffer=device.createBuffer.bind(device);
            device.createBuffer=descriptor=>{
              trace.buffers_created++;
              return createBuffer(descriptor);
            };
            const createPipeline=device.createComputePipeline.bind(device);
            device.createComputePipeline=descriptor=>{
              trace.compute_pipelines_created++;
              return createPipeline(descriptor);
            };
            if(device.createComputePipelineAsync) {
              const createAsync=device.createComputePipelineAsync.bind(device);
              device.createComputePipelineAsync=async descriptor=>{
                trace.compute_pipelines_created++;
                return createAsync(descriptor);
              };
            }
            return device;
          };
          return typeof value==='function'?value.bind(target):value;
        }});

        const moduleStart=performance.now();
        const ort=await import('/ort/ort.'+options.backend+'.min.mjs');
        const moduleMs=performance.now()-moduleStart;
        ort.env.wasm.numThreads=1;
        ort.env.wasm.wasmPaths='/ort/';
        ort.env.webgpu.adapter=inferenceAdapter;
        ort.env.webgpu.powerPreference='high-performance';
        const {loadPredictor}=await import('/mac/browser.mjs');
        const {macSeed}=await import('/mac/geometry.mjs');

        const startupStart=performance.now();
        const predictor=await loadPredictor(ort,'/model',{
          executionProviders:[options.backend],
          correctorBase:'/corrector',
        });
        const startupMs=performance.now()-startupStart;
        const gpuDevice=options.backend==='webgpu'?ort.env.webgpu.device:null;

        function median(values) {
          const sorted=[...values].sort((a,b)=>a-b);
          const middle=Math.floor(sorted.length/2);
          return sorted.length%2?
            sorted[middle]:(sorted[middle-1]+sorted[middle])/2;
        }

        function metrics(values,target) {
          let velocity=0,u=0,v=0,w=0,pressure=0;
          const count=target.length/4;
          for(let index=0;index<count;index++) {
            const errorU=values[4*index]-target[4*index];
            const errorV=values[4*index+1]-target[4*index+1];
            const errorW=values[4*index+2]-target[4*index+2];
            const errorP=values[4*index+3]-target[4*index+3];
            velocity+=errorU*errorU+errorV*errorV+errorW*errorW;
            u+=errorU*errorU;
            v+=errorV*errorV;
            w+=errorW*errorW;
            pressure+=errorP*errorP;
          }
          return {
            points:count,
            velocity_vector_rmse_over_U:Math.sqrt(velocity/count),
            velocity_component_rmse_over_U:Math.sqrt(velocity/(3*count)),
            velocity_vector_norm_rmse_over_U:Math.sqrt(velocity/count),
            u_over_U:Math.sqrt(u/count),
            v_over_U:Math.sqrt(v/count),
            w_over_U:Math.sqrt(w/count),
            Cp:Math.sqrt(pressure/count),
          };
        }

        function base64(values) {
          const bytes=new Uint8Array(values.buffer,values.byteOffset,values.byteLength);
          let text='';
          for(let offset=0;offset<bytes.length;offset+=0x8000)
            text+=String.fromCharCode(...bytes.subarray(offset,offset+0x8000));
          return btoa(text);
        }

        async function sameArray(path,actual) {
          const expected=new Float32Array(await (await fetch(path)).arrayBuffer());
          if(expected.length!==actual.length)return false;
          for(let index=0;index<actual.length;index++)
            if(Object.is(expected[index],actual[index])===false&&
                expected[index]!==actual[index])return false;
          return true;
        }

        const cases={};
        for(const row of options.cases) {
          const target=new Float32Array(
            await (await fetch('/samples/'+row.name+'/volume.f32')).arrayBuffer(),
          );
          async function once(correct) {
            const start=performance.now();
            const {g,values,timings}=await predictor.field(row.cfg,{correct});
            const fieldEnd=performance.now();
            const syncStart=performance.now();
            if(gpuDevice)await gpuDevice.queue.onSubmittedWorkDone();
            const syncMs=performance.now()-syncStart;
            const seedStart=performance.now();
            const seed=macSeed(row.cfg,g,values);
            const macSeedMs=performance.now()-seedStart;
            if(!seed.every(Number.isFinite))throw Error('Nonfinite MAC seed');
            const totalEnd=performance.now();
            const inferOnlyMs=timings.encoder_ms+timings.corrector_ms+timings.decoder_ms+syncMs;
            return {
              ms:fieldEnd-start+syncMs,
              end_to_end_ms:totalEnd-start,
              infer_only_ms:inferOnlyMs,
              stages:{
                ...timings,
                sync_ms:syncMs,
                mac_seed_ms:macSeedMs,
                field_total_ms:fieldEnd-start+syncMs,
                end_to_end_ms:totalEnd-start,
                infer_only_ms:inferOnlyMs,
              },
              g,
              values,
              field_metrics:metrics(values,target),
              trace:{...trace},
            };
          }

          const base=await once(false);
          const corrected=await once(true);
          const baseWarm=[],correctedWarm=[],baseRuns=[],correctedRuns=[];
          for(let round=0;round<options.rounds;round++) {
            const baseRun=await once(false);
            baseWarm.push(baseRun.ms);
            baseRuns.push(baseRun.stages);
            const correctedRun=await once(true);
            correctedWarm.push(correctedRun.ms);
            correctedRuns.push(correctedRun.stages);
          }
          function stageMedians(runs) {
            const keys=[
              'prepare_ms',
              'encoder_ms',
              'corrector_ms',
              'decoder_ms',
              'sync_ms',
              'mac_seed_ms',
              'infer_only_ms',
              'field_total_ms',
              'end_to_end_ms',
            ];
            return Object.fromEntries(keys.map(key=>[key,median(runs.map(item=>item[key]))]));
          }
          const sample={
            points:base.g.wet.length,
            chunks:base.stages.chunks,
            geometry_matches_archived:{
              upper:await sameArray('/samples/'+row.name+'/upper.f32',
                base.g.upper),
              conditions:await sameArray('/samples/'+row.name+'/conditions.f32',
                base.g.conditions),
              surface:await sameArray('/samples/'+row.name+'/surface.f32',
                base.g.surface),
              coords:await sameArray('/samples/'+row.name+'/coords.f32',
                base.g.coords),
              features:await sameArray('/samples/'+row.name+'/features.f32',
                base.g.features),
            },
            base:{
              first_ms:base.ms,
              first_stages:base.stages,
              metrics:base.field_metrics,
              trace:base.trace,
              warm_ms:baseWarm,
              warm_median_ms:median(baseWarm),
              warm_stage_medians_ms:stageMedians(baseRuns),
            },
            corrected:{
              first_ms:corrected.ms,
              first_stages:corrected.stages,
              metrics:corrected.field_metrics,
              trace:corrected.trace,
              warm_ms:correctedWarm,
              warm_median_ms:median(correctedWarm),
              warm_stage_medians_ms:stageMedians(correctedRuns),
            },
            outputs:{
              base:base64(base.values),
              corrected:base64(corrected.values),
            },
          };
          cases[row.name]=sample;
        }
        const startupBreakdown=predictor.startup;
        await predictor.close();
        return {
          adapter:{
            vendor:adapter.info.vendor,
            architecture:adapter.info.architecture,
            device:adapter.info.device,
            description:adapter.info.description,
            features:Array.from(adapter.features),
          },
          versions:ort.env.versions,
          module_ms:moduleMs,
          startup_ms:startupMs,
          startup_breakdown_ms:startupBreakdown,
          trace,
          cases,
        };
      },{
        backend,
        rounds,
        cases:cases.map(({name,cfg})=>({name,cfg})),
      });
    } finally {
      await page.close();
    }
    if(backend==='webgpu') {
      const auditPage=await browser.newPage();
      const auditLogs=[];
      auditPage.on('console',message=>auditLogs.push(message.text().replace(/\x1b\[[0-9;]*m/g,'')));
      await auditPage.goto('http://127.0.0.1:'+server.address().port);
      try {
        const auditData=await auditPage.evaluate(async sampleCase=>{
          const adapter=await navigator.gpu.requestAdapter({
            powerPreference:'high-performance',
            forceFallbackAdapter:false,
          });
          const ort=await import('/ort/ort.webgpu.min.mjs');
          ort.env.wasm.numThreads=1;
          ort.env.wasm.wasmPaths='/ort/';
          ort.env.webgpu.adapter=adapter;
          ort.env.logLevel='verbose';
          const gpuEvents=[];
          ort.env.webgpu.profiling={mode:'default',ondata:event=>gpuEvents.push(event)};
          const {prepareGeometry}=await import('/mac/geometry.mjs');
          const modelManifest=await (await fetch('/model/model.json')).json();
          const correctorManifest=await (await fetch('/corrector/corrector.json')).json();
          const sessionOptions={
            executionProviders:['webgpu'],
            logSeverityLevel:0,
            logVerbosityLevel:1,
          };
          console.log('=== AUDIT SESSION encoder ===');
          const enc=await ort.InferenceSession.create(
            await (await fetch('/model/encoder.onnx')).arrayBuffer(),
            sessionOptions,
          );
          console.log('=== AUDIT SESSION corrector ===');
          const cor=await ort.InferenceSession.create(
            await (await fetch('/corrector/corrector.onnx')).arrayBuffer(),
            sessionOptions,
          );
          console.log('=== AUDIT SESSION decoder ===');
          const dec=await ort.InferenceSession.create(
            await (await fetch('/model/decoder.onnx')).arrayBuffer(),
            sessionOptions,
          );
          const g=prepareGeometry(sampleCase.cfg,modelManifest.side);
          const tensor=(data,dims)=>new ort.Tensor('float32',data,dims);
          const upper=tensor(g.upper,[3]);
          const surface=tensor(g.surface,[modelManifest.side**3,10]);
          const conditions=tensor(g.conditions,[5]);
          const noise=tensor(Float32Array.from(correctorManifest.initial_noise.reference_values),[correctorManifest.rank]);
          const encStart=gpuEvents.length;
          const latent=await enc.run({surface,upper,conditions});
          await ort.env.webgpu.device?.queue.onSubmittedWorkDone();
          await new Promise(resolve=>setTimeout(resolve,120));
          const encEvents=gpuEvents.slice(encStart);
          const corStart=gpuEvents.length;
          const corOut=await cor.run({...latent,surface,conditions,upper,initial_noise:noise});
          await ort.env.webgpu.device?.queue.onSubmittedWorkDone();
          await new Promise(resolve=>setTimeout(resolve,120));
          const corEvents=gpuEvents.slice(corStart);
          const decStart=gpuEvents.length;
          for(let i=0;i<g.wet.length;i+=2048) {
            const end=Math.min(i+2048,g.wet.length);
            const xyz=tensor(g.coords.subarray(3*i,3*end),[end-i,3]);
            const detail=tensor(g.features.subarray(13*i,13*end),[end-i,13]);
            const {volume}=await dec.run({
              ...latent,
              state:corOut.corrected_state,
              upper,
              xyz,
              detail,
            });
            volume.dispose();xyz.dispose();detail.dispose();
          }
          await ort.env.webgpu.device?.queue.onSubmittedWorkDone();
          await new Promise(resolve=>setTimeout(resolve,120));
          const decEvents=gpuEvents.slice(decStart);
          function summarize(events) {
            let totalNs=0;
            const byType={};
            for(const event of events) {
              const ns=Math.max(0,event.endTime-event.startTime);
              totalNs+=ns;
              byType[event.kernelType]=(byType[event.kernelType]||0)+1;
            }
            return {dispatches:events.length,gpu_kernel_ms:totalNs/1e6,kernel_types:byType};
          }
          await enc.release();await cor.release();await dec.release();
          return {
            timestamp_query_supported:adapter.features.has('timestamp-query'),
            case_name:sampleCase.name,
            kernels:{
              encoder:summarize(encEvents),
              corrector:summarize(corEvents),
              decoder:summarize(decEvents),
            },
          };
        },{name:cases[0].name,cfg:cases[0].cfg});
        const placements={};
        let current=null;
        let targetEp=null;
        for(const line of auditLogs) {
          const header=line.match(/^=== AUDIT SESSION (\w+) ===$/);
          if(header){current=header[1];placements[current]={webgpu_nodes:null,cpu_nodes:[],missing_webgpu_ops:[],memcpy_nodes:[]};targetEp=null;continue;}
          if(!current)continue;
          const cap=line.match(/webgpu kernel not found in registries for Op type: ([^ ]+) node name: (.+)$/);
          if(cap){placements[current].missing_webgpu_ops.push({op:cap[1],node:cap[2]});continue;}
          const allWebgpu=line.match(/All nodes placed on \[JsExecutionProvider\]\. Number of nodes: (\d+)/);
          if(allWebgpu){placements[current].webgpu_nodes=Number(allWebgpu[1]);continue;}
          const cpuCount=line.match(/Node\(s\) placed on \[CPUExecutionProvider\]\. Number of nodes: (\d+)/);
          if(cpuCount){targetEp='cpu';continue;}
          const gpuCount=line.match(/Node\(s\) placed on \[JsExecutionProvider\]\. Number of nodes: (\d+)/);
          if(gpuCount){placements[current].webgpu_nodes=Number(gpuCount[1]);targetEp='webgpu';continue;}
          const nodeLine=line.match(/VerifyEachNodeIsAssignedToAnEp\]\s{3}(.+)$/);
          if(nodeLine&&targetEp==='cpu'){placements[current].cpu_nodes.push(nodeLine[1]);continue;}
          if(nodeLine&&targetEp==='webgpu'&&nodeLine[1].startsWith('Memcpy')){placements[current].memcpy_nodes.push(nodeLine[1]);}
        }
        for(const item of Object.values(placements)) {
          const seen=new Set();
          item.missing_webgpu_ops=item.missing_webgpu_ops.filter(entry=>{
            const key=entry.op+':'+entry.node;
            if(seen.has(key))return false;
            seen.add(key);
            return true;
          });
        }
        result.operator_audit={...auditData,placements};
      } finally {
        await auditPage.close();
      }
    }
    const outputs={};
    for(const [name,row] of Object.entries(result.cases)) {
      outputs[name]={
        base:Buffer.from(row.outputs.base,'base64'),
        corrected:Buffer.from(row.outputs.corrected,'base64'),
      };
      delete row.outputs;
    }
    report.backends[backend]={
      ...result,
      cases:Object.fromEntries(Object.entries(result.cases).map(([name,row])=>[
        name,
        {
          ...row,
          timings:{
            base_median_ms:median(row.base.warm_ms),
            corrected_median_ms:median(row.corrected.warm_ms),
            corrected_over_base:
              median(row.corrected.warm_ms)/median(row.base.warm_ms)-1,
          },
        },
      ])),
      messages,
    };
    report.backends[backend]._outputs=outputs;
    if(messages.length)report.errors.push({backend,messages});
  }

  if(backends.includes('wasm')&&backends.includes('webgpu')) {
    report.backend_parity={};
    for(const row of cases) {
      report.backend_parity[row.name]={};
      for(const kind of ['base','corrected']) {
        const expected=report.backends.wasm._outputs[row.name][kind];
        const actual=report.backends.webgpu._outputs[row.name][kind];
        let max=0,sum=0;
        for(let offset=0;offset<expected.length;offset+=4) {
          const delta=Math.abs(
            actual.readFloatLE(offset)-expected.readFloatLE(offset),
          );
          max=Math.max(max,delta);
          sum+=delta*delta;
        }
        report.backend_parity[row.name][kind]={
          max_abs_delta:max,
          rms_delta:Math.sqrt(sum/(expected.length/4)),
        };
      }
    }
  }

  const outputDirectory=dirname(reportPath);
  await mkdir(outputDirectory,{recursive:true});
  for(const [backend,backendResult] of Object.entries(report.backends)) {
    for(const [name,outputs] of Object.entries(backendResult._outputs)) {
      for(const [kind,bytes] of Object.entries(outputs)) {
        const path=join(outputDirectory,'predictions',backend,name+'-'+kind+'.f32');
        await mkdir(dirname(path),{recursive:true});
        await writeFile(path,bytes);
      }
    }
    delete backendResult._outputs;
  }
  await writeFile(reportPath,JSON.stringify(report,null,2)+'\n');
  console.log(reportPath);
} finally {
  await browser.close();
  server.close();
}
