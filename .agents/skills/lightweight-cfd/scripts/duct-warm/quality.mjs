// @entry Blind same-grid field audit against native long-time test fields.
import {readFile,writeFile} from 'node:fs/promises';
import {geometry,key,heldout} from './geometry.mjs';
import {solidMask} from '../duct-webgpu/case.mjs';
import {resample,imposeWalls,infer} from './seeds.mjs';
const dir=process.argv[2], refs=JSON.parse(await readFile(dir+'/labels.json','utf8'));
async function load(name) {
  const buf=await readFile(dir+'/'+name);
  return new Float32Array(buf.buffer,buf.byteOffset,buf.length/4);
}
const [old,modes,model]=await Promise.all([load('y0a0.f32'),load('modes.f32'),
  readFile(dir+'/model.json','utf8').then(JSON.parse)]);
const result={};
for(const pose of heldout) {
  const name=key(pose), cfg=geometry(pose), [nx,ny,nz]=cfg.grid_cells, mask=solidMask(cfg);
  const reference=await load(name+'.audit.f32');
  const base=imposeWalls(resample(old,geometry([0,0]),cfg,pose),cfg,mask);
  const ai=imposeWalls(infer(base.slice(),pose,model,modes),cfg,mask);
  function error(seed) {
    let p2=0,u2=0,wet=0;
    for(let k=0;k<nz;k++) for(let j=0;j<ny;j++) for(let i=0;i<nx;i++) {
      const n=i+nx*(j+ny*k);
      if(mask[n])continue;
      const prev=[i>0?n-1:-1,j>0?n-nx:-1,(n-nx*ny+mask.length)%mask.length];
      for(let a=0;a<3;a++) {
        const positive=seed[4*n+a]-reference[4*n+a];
        const negative=prev[a]<0?0:seed[4*prev[a]+a]-reference[4*prev[a]+a];
        u2+=((positive+negative)/2)**2;
      }
      p2+=(seed[4*n+3]-reference[4*n+3])**2;wet++;
    }
    return {velocityRmsOverInlet:Math.sqrt(u2/wet)/cfg.inlet_speed_m_s,
      pressureRmsPa:Math.sqrt(p2/wet),pressureRmsOver5mmDrop:Math.sqrt(p2/wet)/refs[name].at(-1).dp};
  }
  if(pose===heldout.at(-1) && process.argv[3]) {
    const slice={pose,z:.045,shape:[ny,nx],fields:{}},k=4;
    for(const [label,field] of Object.entries({old:base,ai,reference})) {
      slice.fields[label]=[];
      for(let j=0;j<ny;j++)for(let i=0;i<nx;i++) {
        const n=i+nx*(j+ny*k);
        const u=.5*(field[4*n]+(i===0?cfg.inlet_speed_m_s:field[4*(n-1)]));
        slice.fields[label].push(mask[n]?null:u);
      }
    }
    await writeFile(process.argv[3],JSON.stringify(slice));
  }
  result[name]={old:error(base),ai:error(ai)};
}
await writeFile(dir+'/quality.json',JSON.stringify(result,null,2));
