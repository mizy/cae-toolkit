// Geometry-only sampled input for the LatentSolver. Arrays are x-fastest on the MAC grid.
// Boundary sites use doubled integer grid coordinates so nearest-site ties are deterministic.
// Separable squared Euclidean distance transform. A fraction smaller than one
// selects the first boundary site on exact ties without changing the nearest distance.
function nearestSiteGrid(sites,dims){
  const shape=dims.map(n=>2*n+1),step=[1,shape[0],shape[0]*shape[1]];
  const count=step[2]*shape[2],ids=new Int32Array(count),cost=new Float64Array(count).fill(Infinity);
  for(const p of sites){
    const i=p[0]+p[1]*step[1]+p[2]*step[2];
    const v=p[6]/(sites.length+1);
    if(v<cost[i]){cost[i]=v;ids[i]=p[6];}
  }
  const max=Math.max(...shape),centres=new Int32Array(max),edges=new Float64Array(max+1);
  const oldCost=new Float64Array(max),oldId=new Int32Array(max);
  for(let axis=0;axis<3;axis++){
    const stride=step[axis],length=shape[axis],block=stride*length;
    for(let start=0;start<count;start+=block)for(let offset=0;offset<stride;offset++){
      const base=start+offset;
      let last=-1;
      for(let q=0;q<length;q++){
        const i=base+q*stride, v=cost[i];
        if(!Number.isFinite(v))continue;
        oldCost[q]=v;oldId[q]=ids[i];
        let cross=-Infinity;
        while(last>=0){
          const c=centres[last];
          cross=((v+q*q)-(oldCost[c]+c*c))/(2*(q-c));
          if(cross>edges[last])break;
          last--;
        }
        last++;centres[last]=q;edges[last]=last===0?-Infinity:cross;
      }
      if(last<0)continue;
      edges[last+1]=Infinity;
      let k=0;
      for(let q=0;q<length;q++){
        while(edges[k+1]<q)k++;
        const c=centres[k],i=base+q*stride;
        cost[i]=oldCost[c]+(q-c)*(q-c);ids[i]=oldId[c];
      }
    }
  }
  return {ids,step};
}

export function prepareGeometry(cfg,side) {
  const external=cfg.boundary_profile==='external-freestream';
  const boundarySupported=external ? cfg.span===undefined && cfg.wall===undefined && cfg.inlet===undefined :
    cfg.boundary_profile===undefined && cfg.span==='full' && cfg.inlet==='uniform' && ['slip','no_slip'].includes(cfg.wall);
  if(cfg.geometry.type!=='voxel_body'||!boundarySupported||cfg.cell_edges_m||cfg.thermal||cfg.particles||
      cfg.initial_flow||!(cfg.inlet_speed_m_s>0)||!(cfg.kinematic_viscosity_m2_s>0)||
      !(cfg.density_kg_m3>0)||!(cfg.cell_size_m>0)){
    throw Error('Expected an isothermal Cartesian voxel case with external freestream or a full-span velocity-inlet');
  }
  const dims=cfg.grid_cells;
  if(!Array.isArray(dims)||dims.length!==3||dims.some(n=>!Number.isInteger(n)||n<2)||
      !Number.isInteger(side)||side<4||side%2)throw Error('Invalid domain or latent grid');
  const window=cfg.query_window;
  const offset=window?.offset??[0,0,0], shape=window?.grid_cells??dims;
  if(window!==undefined && (!external || !Array.isArray(window?.offset) || !Array.isArray(window?.grid_cells) ||
      offset.length!==3 || shape.length!==3 || dims.some((n,d)=>!Number.isInteger(offset[d]) ||
      !Number.isInteger(shape[d]) || offset[d]<0 || shape[d]<2 || offset[d]+shape[d]>n))){
    throw Error('Invalid external-freestream query window');
  }
  const [nx,ny,nz]=dims, n=nx*ny*nz, stride=[1,nx,nx*ny],solid=new Uint8Array(n);
  let end=0;
  for(const [i,count] of cfg.geometry.solid_runs) {
    if(!Number.isInteger(i)||!Number.isInteger(count)||count<=0||i<end||i+count>n)throw Error('Invalid voxel runs');
    solid.fill(1,i,i+count);end=i+count;
  }
  const sites=[],wet=[];
  const [x0,y0,z0]=offset,[sx,sy,sz]=shape;
  const surfaceWidth=external?11:10,detailWidth=external?15:13,massOffset=surfaceWidth-1;
  const surface=new Float32Array(side**3*surfaceWidth),spacing=1/ny;
  const upper=dims.map(d=>d*spacing), area=spacing**2;
  function append(xyz,axis,sign,tag){
    if(!external || tag===0)sites.push([...xyz,axis,sign,tag,sites.length]);
    const f=xyz.map((v,d)=>v/(2*dims[d])*(side-1));
    const b=f.map(v=>Math.min(Math.floor(v),side-2));
    for(let i=0;i<2;i++)for(let j=0;j<2;j++)for(let k=0;k<2;k++){
      const b0=surfaceWidth*((b[0]+i)*side*side+(b[1]+j)*side+b[2]+k);
      const w=area*(i?f[0]-b[0]:1-f[0]+b[0])*(j?f[1]-b[1]:1-f[1]+b[1])*(k?f[2]-b[2]:1-f[2]+b[2]);
      surface[b0+axis]+=sign*w;surface[b0+3+tag]+=w;surface[b0+massOffset]+=w;
    }
  }
  for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
    const cell=x+nx*(y+ny*z);
    if(solid[cell]){
      if(external && (x===0||x===nx-1||y===0||y===ny-1||z===0||z===nz-1)){
        throw Error('External freestream requires the body to be inside the fluid box');
      }
      continue;
    }
    if(x>=x0&&x<x0+sx&&y>=y0&&y<y0+sy&&z>=z0&&z<z0+sz)wet.push(cell);
    const xyz=[2*x+1,2*y+1,2*z+1];
    for(let d=0;d<3;d++)for(const dir of [-1,1]){
      const v=[x,y,z][d]+dir, outside=v<0||v>=dims[d];
      let tag;
      if(outside && external) tag=6;
      else if(outside && d!==2) tag=d===0?(dir<0?2:3):(cfg.wall==='slip'?4:1);
      else {
        const neighbor=outside?(cell+dir*stride[d]+n)%n:cell+dir*stride[d];
        if(solid[neighbor])tag=0;
        else if(outside)tag=5;
        else continue;
      }
      const p=xyz.slice();p[d]+=dir;append(p,d,-dir,tag);
    }
  }
  if(!wet.length)throw Error('Empty fluid domain');
  for(let b=0;b<surface.length;b+=surfaceWidth){
    const mass=surface[b+massOffset];
    if(mass)for(let j=0;j<massOffset;j++)surface[b+j]/=mass;
    surface[b+massOffset]=Math.log1p(mass);
  }
  const lookup=sites.length?nearestSiteGrid(sites,dims):null;
  const coords=new Float32Array(wet.length*3), features=new Float32Array(wet.length*detailWidth);
  const indices=new Uint32Array(wet.length);
  for(let q=0;q<wet.length;q++){
    const cell=wet[q],x=cell%nx,y=Math.floor(cell/nx)%ny,z=Math.floor(cell/(nx*ny));
    indices[q]=x-x0+sx*(y-y0+sy*(z-z0));
    const xyz=[2*x+1,2*y+1,2*z+1],offset=detailWidth*q;
    if(external)features[offset+14]=Math.min(x+.5,nx-x-.5,y+.5,ny-y-.5,z+.5,nz-z-.5)*spacing;
    const nearest=lookup && sites[lookup.ids[xyz[0]+lookup.step[1]*xyz[1]+lookup.step[2]*xyz[2]]];
    let distance2=0;
    for(let d=0;d<3;d++){
      coords[3*q+d]=xyz[d]*spacing/2;
      if(nearest){
        const delta=xyz[d]-nearest[d];distance2+=delta**2;
        features[offset+d]=delta*spacing/2;
      }
    }
    if(nearest){
      features[offset+3]=Math.sqrt(distance2)*spacing/2;
      features[offset+4+nearest[3]]=nearest[4];
      features[offset+7+nearest[5]]=1;
    }
  }
  return {surface,surfaceWidth,detailWidth,upper:Float32Array.from(upper),
    conditions:Float32Array.of(Math.log(cfg.inlet_speed_m_s*ny*cfg.cell_size_m/cfg.kinematic_viscosity_m2_s),1,0,0,0),
    coords,features,wet:indices,solid};
}

// @entry Convert cell-centre dimensionless velocity and Cp to positive MAC faces and kinematic gauge pressure.
export function macSeed(cfg,g,values) {
  if(cfg.boundary_profile==='external-freestream')throw Error('External freestream uses direct field prediction');
  if(values.length!==4*g.wet.length)throw Error('Wrong number of predicted fluid cells');
  const n=g.solid.length,u=cfg.inlet_speed_m_s,[nx,ny]=cfg.grid_cells,packed=new Float32Array(4*n);
  for(let q=0;q<g.wet.length;q++){
    const i=g.wet[q];
    for(let c=0;c<4;c++){
      const v=values[4*q+c];if(!Number.isFinite(v))throw Error('Nonfinite AI field');
      packed[4*i+c]=v*(c===3?.5*u*u:u);
    }
  }
  const seed=packed.slice(),plane=nx*ny;
  for(const i of g.wet){
    const next=[i%nx===nx-1?i:i+1,Math.floor(i/nx)%ny===ny-1?-1:i+nx,(i+plane)%n];
    for(let d=0;d<3;d++)seed[4*i+d]=next[d]<0||g.solid[next[d]]?0:.5*(packed[4*i+d]+packed[4*next[d]+d]);
  }
  return seed;
}
