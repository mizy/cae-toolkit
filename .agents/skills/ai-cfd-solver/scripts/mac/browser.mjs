import {prepareGeometry,macSeed} from './geometry.mjs';

// @entry Load the frozen independent AI CFD checkpoint once. Only geometry and BCs enter predict().
export async function loadPredictor(ort,base) {
  const manifest=await (await fetch(base+'/model.json')).json();
  if(manifest.format!=='ai-cfd-mac-steady-v1')throw Error('Unknown AI model contract');
  async function session(name){
    const res=await fetch(base+'/'+name+'.onnx');
    if(!res.ok)throw Error('Missing '+name+' graph');
    const graph=await res.arrayBuffer();
    const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',graph)),v=>v.toString(16).padStart(2,'0')).join('');
    if(sha!==manifest[name+'_sha256'])throw Error('Model asset checksum mismatch');
    return ort.InferenceSession.create(graph,{executionProviders:['wasm']});
  }
  const enc=await session('encoder'),dec=await session('decoder');
  const tensor=(data,dims)=>new ort.Tensor('float32',data,dims);
  async function field(cfg){
    const g=prepareGeometry(cfg,manifest.side),upper=tensor(g.upper,[3]);
    const latent=await enc.run({surface:tensor(g.surface,[manifest.side**3,10]),upper,conditions:tensor(g.conditions,[5])});
    const values=new Float32Array(g.wet.length*4);
    for(let i=0;i<g.wet.length;i+=2048) {
      const end=Math.min(i+2048,g.wet.length);
      const xyz=tensor(g.coords.subarray(3*i,3*end),[end-i,3]),detail=tensor(g.features.subarray(13*i,13*end),[end-i,13]);
      const {volume}=await dec.run({...latent,upper,xyz,detail});
      values.set(volume.data,4*i);volume.dispose();xyz.dispose();detail.dispose();
    }
    for(const output of Object.values(latent))output.dispose();
    return {g,values};
  }
  return {manifest,field,async predict(cfg){const {g,values}=await field(cfg);return macSeed(cfg,g,values);},
    async close(){await enc.release();await dec.release();}};
}
