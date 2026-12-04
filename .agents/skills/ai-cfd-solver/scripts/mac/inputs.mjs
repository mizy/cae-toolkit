// @entry Share the exact browser geometry encoder and MAC face conversion with native PyTorch.
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {join} from 'node:path';
import {prepareGeometry,macSeed} from './geometry.mjs';
const [caseFile,dir,side]=process.argv.slice(2),cfg=JSON.parse(await readFile(caseFile,'utf8'));
if(side==='--pack'){
  const input=await readFile(join(dir,'volume.f32')),indices=await readFile(join(dir,'wet.bin'));
  const wet=new Uint32Array(indices.buffer,indices.byteOffset,indices.byteLength/4);
  const solid=new Uint8Array(cfg.grid_cells.reduce((a,b)=>a*b,1)).fill(1);
  for(const i of wet)solid[i]=0;
  const seed=macSeed(cfg,{wet,solid},new Float32Array(input.buffer,input.byteOffset,input.length/4));
  await writeFile(join(dir,'seed.f32'),Buffer.from(seed.buffer));
}else{
  const g=prepareGeometry(cfg,Number(side));
  await mkdir(dir,{recursive:true});
  for(const k of ['surface','upper','conditions','coords','features','wet','solid'])
    await writeFile(join(dir,k+'.bin'),Buffer.from(g[k].buffer));
}
