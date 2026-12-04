// @entry Produce the exact runtime old-field map for supervised residual labels.
import {readFile,writeFile} from 'node:fs/promises';
import {geometry,key,training,validation} from './geometry.mjs';
import {resample,imposeWalls} from './seeds.mjs';
import {solidMask} from '../duct-webgpu/case.mjs';
const dir=process.argv[2], buf=await readFile(dir+'/y0a0.f32');
const old=new Float32Array(buf.buffer,buf.byteOffset,buf.length/4), base=geometry([0,0]);
for(const pose of [...training,...validation]) {
  const cfg=geometry(pose);
  await writeFile(dir+'/'+key(pose)+'.map',Buffer.from(imposeWalls(resample(old,base,cfg,pose),cfg,solidMask(cfg)).buffer));
}
