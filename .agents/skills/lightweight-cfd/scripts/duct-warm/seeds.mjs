// Sample each MAC face at its own physical location; pressure is cell centred.
const offsets=[[1,.5,.5],[.5,1,.5],[.5,.5,1],[.5,.5,.5]];
const clamp=(v,min,max)=>Math.max(min,Math.min(v,max));
function sample(field,[nx,ny,nz],h,x,y,z,c) {
  const [ox,oy,oz]=offsets[c];
  const fx=clamp(x/h-ox,0,nx-1), fy=clamp(y/h-oy,0,ny-1), fz=z/h-oz;
  const i=Math.floor(fx), j=Math.floor(fy), k=Math.floor(fz);
  const tx=fx-i, ty=fy-j, tz=fz-k;
  let value=0;
  for(let dz=0;dz<2;dz++) for(let dy=0;dy<2;dy++) {
    const base=nx*(Math.min(j+dy,ny-1)+ny*((k+dz+nz)%nz));
    const v0=field[4*(base+i)+c], v1=field[4*(base+Math.min(nx-1,i+1))+c];
    value+=(dz?tz:1-tz)*(dy?ty:1-ty)*(v0+tx*(v1-v0));
  }
  return value;
}

// @entry Map the old reference flow by an invertible transverse deformation.
// Keep channel walls and ports fixed. Normal flux scales with local section stretch.
export function resample(source,from,to,pose=null) {
  const [nx,ny,nz]=to.grid_cells, h=to.cell_size_m, out=new Float32Array(4*nx*ny*nz);
  const tan=pose?Math.tan(pose[1]*Math.PI/180):0;
  for(let c=0;c<4;c++) for(let i=0;i<nx;i++) {
    const x=(i+offsets[c][0])*h;
    const taper=clamp(Math.min(x/.14,(.96-x)/.14),0,1);
    const delta=pose?taper*(pose[0]/1000+(x-.48)*tan):0;
    const deriv=pose?taper*tan+(x<.14?1/.14:x>.82?-1/.14:0)*(pose[0]/1000+(x-.48)*tan):0;
    for(let j=0;j<ny;j++) {
      const y=(j+offsets[c][1])*h, low=y<=.22+delta;
      const jac=low?(.22+delta)/.22:(.18-delta)/.18;
      const ys=low?y/jac:.4-(.4-y)/jac;
      for(let k=0;k<nz;k++) {
        const z=(k+offsets[c][2])*h, idx=4*(i+nx*(j+ny*k))+c;
        let v=sample(source,from.grid_cells,from.cell_size_m,x,ys,z,c);
        if(c===0 || c===2) v/=jac;
        if(c===1 && pose) v+=deriv*(low?ys/.22:(.4-ys)/.18)
          *sample(source,from.grid_cells,from.cell_size_m,x,ys,z,0)/jac;
        out[idx]=v;
      }
    }
  }
  return out;
}

export function imposeWalls(seed,cfg,solid) {
  const [nx,ny,nz]=cfg.grid_cells, plane=nx*ny;
  for(let k=0;k<nz;k++) for(let j=0;j<ny;j++) for(let i=0;i<nx;i++) {
    const n=i+nx*j+plane*k, b=4*n;
    if(solid[n]) {seed.fill(0,b,b+4);continue;}
    if(i<nx-1 && solid[n+1]) seed[b]=0;
    if(j===ny-1 || solid[n+nx]) seed[b+1]=0;
    if(solid[(n+plane)%(plane*nz)]) seed[b+2]=0;
  }
  return seed;
}

// Small tanh network predicts POD coefficients. Modes are stored in physical units.
export function infer(seed,pose,model,asset) {
  let layer=[pose[0]/20,pose[1]/4];
  for(const {weights,bias,activation} of model.layers) {
    const input=layer;
    layer=weights.map((row,i)=>{
      let v=bias[i];for(let j=0;j<input.length;j++) v+=row[j]*input[j];
      return activation==='tanh'?Math.tanh(v):v;
    });
  }
  if(asset.length!==seed.length*(1+layer.length)) throw Error('inconsistent POD assets');
  for(let i=0;i<seed.length;i++) seed[i]+=asset[i];
  for(let m=0;m<layer.length;m++) {
    const base=(m+1)*seed.length, weight=layer[m];
    for(let i=0;i<seed.length;i++) seed[i]+=weight*asset[base+i];
  }
  return seed;
}
