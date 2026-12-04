// @entry Predeclared geometry groups; positions in mm, angles in degrees about +z.
import {ductCase} from '../duct-webgpu/case.mjs';

export const training = [-20,-10,0,10,20].flatMap(y => [-4,-2,0,2,4].map(a => [y,a]));
export const validation = [[-5,-1],[15,1]];
export const heldout = [[-14,1],[6,-3],[14,3],[22,-4.5]];
export const key = ([y,a]) => 'y'+y+'a'+a;

export function geometry(pose, factor=1) {
  const cfg = ductCase(factor);
  if (pose.every(v => v === 0)) return cfg;
  const [nx,ny,nz]=cfg.grid_cells, h=cfg.cell_size_m;
  const theta=pose[1]*Math.PI/180, c=Math.cos(theta), s=Math.sin(theta), runs=[];
  for(let k=0;k<nz;k++) for(let j=0;j<ny;j++) for(let i=0;i<nx;i++) {
    const x=(i+.5)*h-.48, y=(j+.5)*h-.22-pose[0]/1000, z=(k+.5)*h;
    const bx=c*x+s*y+.48, by=-s*x+c*y+.22;
    const bottom=bx>=.30 && bx<.66 && z>=.02 && z<.06 ? .11 : .14;
    if(bx<.14 || bx>=.82 || by<bottom || by>=.30) continue;
    const index=i+nx*(j+ny*k), last=runs.at(-1);
    if(last && last[0]+last[1]===index) last[1]++;
    else runs.push([index,1]);
  }
  return {...cfg,geometry:{type:'voxel_body',solid_runs:runs}};
}
