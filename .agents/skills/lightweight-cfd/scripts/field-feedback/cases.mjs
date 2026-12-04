// @entry Fixed geometry-group splits. The tandem layout is held out as a family.
import {writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {geometry} from '../duct-warm/geometry.mjs';
import {solidMask} from '../duct-webgpu/case.mjs';

function bluff(factor,boxes){
  const c=geometry([0,0],factor),[nx,ny,nz]=c.grid_cells,h=c.cell_size_m,runs=[];
  for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++) {
    const pos=[x,y,z].map(i=>(i+.5)*h);
    if(!boxes.some(b=>pos.every((v,d)=>v>b[d] && v<b[d+3])))continue;
    const i=x+nx*(y+ny*z),last=runs.at(-1);
    if(last && last[0]+last[1]===i)last[1]++;else runs.push([i,1]);
  }
  return {...c,wall:'slip',geometry:{type:'voxel_body',solid_runs:runs}};
}
const samples=[];
function add(name,split,family,generate){samples.push({name,split,family,generate});}
for(const [y,a] of [[-20,-4],[-20,4],[-10,-2],[-10,2],[0,0],[10,-2],[10,2],[20,-4],[20,4]])
  add('plate_'+y+'_'+a,'train','splitter',f=>geometry([y,a],f));
add('plate_validation','validation','splitter',f=>geometry([-5,-1],f));
add('plate_unseen','test','splitter',f=>geometry([22,-4.5],f));
for(const [index,y,length,height] of [[0,.13,.10,.08],[1,.18,.16,.10],[2,.22,.12,.08],[3,.15,.14,.12],[4,.21,.10,.10],[5,.12,.16,.12],[6,.17,.12,.08],[7,.20,.14,.10]]) {
  const x=.30;
  add('body_'+index,'train','finite_block',f=>bluff(f,[[x,y,.01,x+length,y+height,.07]]));
}
add('block_validation','validation','finite_block',f=>bluff(f,[[.32,.12,.01,.44,.22,.07]]));
add('block_unseen','test','finite_block',f=>bluff(f,[[.32,.16,.01,.46,.26,.07]]));
add('tandem_unseen','test','tandem',f=>bluff(f,[[.24,.12,.01,.36,.22,.07],[.60,.18,.01,.72,.28,.07]]));
const dir=process.argv[2];await mkdir(dir,{recursive:true});
const manifest=[],seen=new Set();
for(const {name,split,family,generate} of samples){
  const cfg=generate(1),maskHash=createHash('sha256').update(solidMask(cfg)).digest('hex');
  if(seen.has(maskHash))throw Error('duplicate geometry');seen.add(maskHash);
  await writeFile(dir+'/'+name+'.json',JSON.stringify(cfg));
  if(split==='test')await writeFile(dir+'/'+name+'-fine.json',JSON.stringify(generate(2)));
  manifest.push({name,split,family,maskHash});
}
await writeFile(dir+'/cases.json',JSON.stringify(manifest,null,2));
