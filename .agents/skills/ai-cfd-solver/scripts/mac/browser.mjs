import {prepareGeometry,macSeed} from './geometry.mjs';

async function digest(bytes) {
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
    value=>value.toString(16).padStart(2,'0')).join('');
}

async function fetchGraph(path,expectedSha) {
  const response=await fetch(path);
  if(!response.ok)throw Error('Missing '+path);
  const graph=await response.arrayBuffer();
  if(await digest(graph)!==expectedSha)throw Error('Model asset checksum mismatch: '+path);
  return graph;
}

async function loadCorrector(ort,base,manifest,executionProviders,sessionOptions) {
  const response=await fetch(base+'/corrector.json');
  if(!response.ok)throw Error('Missing steady diffusion manifest');
  const corrector=await response.json();
  if(corrector.format!=='ai-cfd-mac-steady-diffusion-onnx-v1'||
      corrector.base_sha256!==manifest.source_sha256)
    throw Error('Steady diffusion manifest does not match the base model');
  const graph=await fetchGraph(base+'/corrector.onnx',corrector.corrector_sha256);
  const session=await ort.InferenceSession.create(graph,{...sessionOptions,executionProviders});
  const noise=corrector.initial_noise.reference_values;
  if(!Array.isArray(noise)||noise.length!==corrector.initial_noise.shape[0])
    throw Error('Invalid reference noise in steady diffusion manifest');
  return {manifest:corrector,session,noise:Float32Array.from(noise)};
}

// @entry Load the frozen independent AI CFD checkpoint once. Only geometry and BCs enter predict().
export async function loadPredictor(ort,base,options={}) {
  const response=await fetch(base+'/model.json');
  if(!response.ok)throw Error('Missing model manifest');
  const manifest=await response.json();
  if(manifest.format!=='ai-cfd-mac-steady-v1')throw Error('Unknown AI model contract');
  const executionProviders=options.executionProviders??['wasm'];
  const sessionOptions=options.sessionOptions??{};
  async function session(name) {
    const graph=await fetchGraph(base+'/'+name+'.onnx',manifest[name+'_sha256']);
    return ort.InferenceSession.create(graph,{...sessionOptions,executionProviders});
  }
  const totalStart=performance.now();
  const encStart=performance.now();
  const enc=await session('encoder');
  const encoderMs=performance.now()-encStart;
  const decStart=performance.now();
  const dec=await session('decoder');
  const decoderMs=performance.now()-decStart;
  const corrStart=performance.now();
  const correction=options.correctorBase?
    await loadCorrector(ort,options.correctorBase,manifest,executionProviders,sessionOptions):null;
  const correctorMs=correction?performance.now()-corrStart:0;
  const startup={
    encoder_ms:encoderMs,
    decoder_ms:decoderMs,
    corrector_ms:correctorMs,
    base_ms:encoderMs+decoderMs,
    total_ms:performance.now()-totalStart,
  };
  const tensor=(data,dims)=>new ort.Tensor('float32',data,dims);
  async function field(cfg,settings={}){
    const prepStart=performance.now();
    const g=prepareGeometry(cfg,manifest.side);
    const prepareMs=performance.now()-prepStart;
    const upper=tensor(g.upper,[3]);
    const surface=tensor(g.surface,[manifest.side**3,10]);
    const conditions=tensor(g.conditions,[5]);
    const encRunStart=performance.now();
    const latent=await enc.run({surface,upper,conditions});
    const encRunMs=performance.now()-encRunStart;
    let correctionOutput=null;
    let noise=null;
    let corrRunMs=0;
    if(settings.correct){
      if(!correction)throw Error('A steady diffusion corrector was not loaded');
      const corrRunStart=performance.now();
      noise=tensor(settings.noise??correction.noise,[correction.manifest.rank]);
      correctionOutput=await correction.session.run({
        state:latent.state,
        geometry:latent.geometry,
        a:latent.a,
        b:latent.b,
        surface,
        conditions,
        upper,
        initial_noise:noise,
      });
      corrRunMs=performance.now()-corrRunStart;
    }
    const decRunStart=performance.now();
    const values=new Float32Array(g.wet.length*4);
    let chunks=0;
    for(let i=0;i<g.wet.length;i+=2048) {
      chunks++;
      const end=Math.min(i+2048,g.wet.length);
      const xyz=tensor(g.coords.subarray(3*i,3*end),[end-i,3]),detail=tensor(g.features.subarray(13*i,13*end),[end-i,13]);
      const {volume}=await dec.run({
        ...latent,
        ...(correctionOutput?{state:correctionOutput.corrected_state}:{}),
        upper,
        xyz,
        detail,
      });
      values.set(volume.data,4*i);volume.dispose();xyz.dispose();detail.dispose();
    }
    const decRunMs=performance.now()-decRunStart;
    for(const output of Object.values(correctionOutput??{}))output.dispose();
    for(const output of Object.values(latent))output.dispose();
    surface.dispose();conditions.dispose();upper.dispose();noise?.dispose();
    return {
      g,
      values,
      timings:{
        prepare_ms:prepareMs,
        encoder_ms:encRunMs,
        corrector_ms:corrRunMs,
        decoder_ms:decRunMs,
        chunks,
      },
    };
  }
  return {
    manifest,
    executionProviders,
    corrector:correction?.manifest??null,
    startup,
    field,
    async predict(cfg,settings){const {g,values}=await field(cfg,settings);return macSeed(cfg,g,values);},
    async close(){
      await correction?.session.release();
      await enc.release();
      await dec.release();
    },
  };
}
