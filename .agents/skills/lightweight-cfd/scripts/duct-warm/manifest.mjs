// @entry Write independent voxelizations and reject duplicate train/test masks.
import {mkdir, writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {geometry, key, training, validation, heldout} from './geometry.mjs';
import {solidMask} from '../duct-webgpu/case.mjs';
const dir=process.argv[2];
await mkdir(dir,{recursive:true});
const groups={training,validation,heldout}, hashes={};
for(const [group,poses] of Object.entries(groups)) for(const pose of poses) {
  const name=key(pose);
  for(const factor of group==='heldout'?[.5,1,2]:[1]) {
    const cfg=geometry(pose,factor), hash=createHash('sha256').update(solidMask(cfg)).digest('hex');
    if(hashes[hash]) throw Error('duplicate voxel mask '+name+' '+hashes[hash]);
    hashes[hash]=[name,factor];
    await writeFile(dir+'/'+name+'-'+factor+'.json',JSON.stringify(cfg));
  }
}
await writeFile(dir+'/manifest.json',JSON.stringify({groups,hashes},null,2));
