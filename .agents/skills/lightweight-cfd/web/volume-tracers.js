// Positions are in cell coordinates. The CFD vectors are cell-centred and in m/s.
export function physicalCoordinate(field, axis, q) {
  const edges=field.meta.cell_edges_m?.[axis];
  if(!edges)return q*field.meta.spacing_m[axis];
  const i=Math.min(edges.length-2,Math.max(0,Math.floor(q)));
  return edges[i]+(q-i)*(edges[i+1]-edges[i]);
}
function widthAt(field,a,i){
  const e=field.meta.cell_edges_m?.[a];
  return e?e[i+1]-e[i]:field.meta.spacing_m[a];
}
const sealedSpan = field => Boolean(field.meta.run?.case?.wind_tunnel);
const clampIndex = (i,n) => Math.max(0,Math.min(n-1,i));
// Convert a short displacement in metres to logical cell coordinates. A CFL
// substep can cross one edge. Periodic z uses the opposite end's cell width.
function moved(field,a,x,delta){
  const n=field.dim[a], i=Math.floor(x), wrapIndex=k=>a===2&&!sealedSpan(field)?(k+n)%n:clampIndex(k,n);
  const h=widthAt(field,a,wrapIndex(i)), local=(x-i)*h+delta;
  if(local<0)return i+local/widthAt(field,a,wrapIndex(i-1));
  if(local>h)return i+1+(local-h)/widthAt(field,a,wrapIndex(i+1));
  return i+local/h;
}
function interpolationIndex(field,a,x) {
  if(!field.meta.cell_edges_m)return x-.5;
  const n=field.dim[a],i=Math.min(n-1,Math.max(0,Math.floor(x))),h=widthAt(field,a,i);
  const side=x<i+.5?-1:1,k=a===2&&!sealedSpan(field)?(i+side+n)%n:clampIndex(i+side,n);
  return i+(x-i-.5)*2*h/(h+widthAt(field,a,k));
}
const wrap = (z, nz) => z < 0 ? z + nz : z >= nz ? z - nz : z;

function fluid(field, x, y, z) {
  const [nx, ny, nz] = field.dim;
  if (x < 0 || x >= nx || y < 0 || y >= ny || (sealedSpan(field) && (z < 0 || z >= nz))) return false;
  return !field.mask[Math.floor(x) + nx * (Math.floor(y) + ny * Math.floor(wrap(z, nz)))];
}

export function sampleVelocity(field, x, y, z, out) {
  const [nx, ny, nz] = field.dim;
  x = Math.max(0, Math.min(nx - 1, interpolationIndex(field,0,x)));
  y = Math.max(0, Math.min(ny - 1, interpolationIndex(field,1,y)));
  const sealed=sealedSpan(field);
  z = sealed?clampIndex(interpolationIndex(field,2,z),nz):wrap(interpolationIndex(field,2,wrap(z,nz)), nz);
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  out.fill(0);
  for (let k = 0; k < 2; k++) {
    const rowZ = nx * ny * (sealed?clampIndex(iz+k,nz):((iz+k)%nz));
    for (let j = 0; j < 2; j++) {
      const row = rowZ + nx * Math.min(iy + j, ny - 1);
      const wyz = (k ? fz : 1 - fz) * (j ? fy : 1 - fy);
      for (let i = 0; i < 2; i++) {
        const cell = row + Math.min(ix + i, nx - 1);
        if (field.mask[cell]) continue; // Stationary solid contributes zero velocity.
        const weight = wyz * (i ? fx : 1 - fx);
        for (let axis = 0; axis < 3; axis++) out[axis] += field.u[3 * cell + axis] * weight;
      }
    }
  }
}

// Each substep spans less than half a cell per axis. Check every crossed voxel,
// including a brief diagonal passage through an obstacle at an edge.
function openSegment(field, x, y, z, dx, dy, dz) {
  let i=Math.floor(x), j=Math.floor(y), k=Math.floor(z);
  const ex=Math.floor(x+dx), ey=Math.floor(y+dy), ez=Math.floor(z+dz);
  while(i!==ex || j!==ey || k!==ez) {
    const tx=i===ex ? Infinity : (i+(dx>0?1:0)-x)/dx;
    const ty=j===ey ? Infinity : (j+(dy>0?1:0)-y)/dy;
    const tz=k===ez ? Infinity : (k+(dz>0?1:0)-z)/dz;
    const first=Math.min(tx,ty,tz);
    if(tx===first)i+=Math.sign(dx);
    if(ty===first)j+=Math.sign(dy);
    if(tz===first)k+=Math.sign(dz);
    if(!fluid(field,i+.5,j+.5,k+.5))return false;
  }
  return true;
}

function inletPlane({dim, meta}) {
  const axis = meta.inlet_axis ?? 0;
  const sign = meta.inlet_sign ?? 1;
  const index = sign > 0 ? 0 : dim[axis] - 1;
  return {axis, sign, index, stride: [1, dim[0], dim[0] * dim[1]][axis]};
}

// @entry Massless visual tracers in the latest accepted velocity field.
// Both the WebGPU viewer and portable Canvas view consume these same positions.
export function createVolumeTracers(initialField, count) {
  const tickSeconds=Math.min(1/120,.025/(initialField.meta.run?.case?.inlet_speed_m_s||1));
  const [nx, ny, nz] = initialField.dim;
  const inlet = inletPlane(initialField);
  const wetCells = new Uint32Array(initialField.mask.length);
  const inletCells = new Uint32Array(nx * ny * nz / initialField.dim[inlet.axis]);
  let wetCount = 0, inletCount = 0;
  for (let cell = 0; cell < initialField.mask.length; cell++) {
    if (initialField.mask[cell]) continue;
    wetCells[wetCount++] = cell;
    if (Math.floor(cell / inlet.stride) % initialField.dim[inlet.axis] === inlet.index) inletCells[inletCount++] = cell;
  }
  if (!wetCount) count = 0;
  const positions = new Float32Array(count * 3);
  const previous = new Float32Array(count * 3);
  const tails = new Float32Array(count * 3);
  const velocity = new Float64Array(3);
  let seed = 0x62f4c56d, carry = 0;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + .5) / 4294967296;
  }
  function seedParticle(offset, preferInlet) {
    // Some imported fields have no samples on the inlet plane.
    const useInlet = preferInlet && inletCount > 0;
    const cells = useInlet ? inletCells : wetCells;
    const cell = cells[Math.floor(random() * (useInlet ? inletCount : wetCount))];
    const cellsByAxis = [cell % nx, Math.floor(cell / nx) % ny, Math.floor(cell / (nx * ny))];
    for (let axis = 0; axis < 3; axis++) {
      const fraction = useInlet && axis === inlet.axis ? (inlet.sign > 0 ? .25 : .75) : .25 + .5 * random();
      positions[offset + axis] = cellsByAxis[axis] + fraction;
    }
    for(let a=offset;a<offset+3;a++) previous[a]=tails[a]=positions[a];
  }

  for(let i=0;i<count;i++)seedParticle(3*i,false);

  function step(field, maxSubsteps) {
    const [hx, hy, hz] = field.meta.spacing_m;
    const nz = field.dim[2];
    const distance = .45 * Math.min(hx,hy,hz);
    const required = Math.max(1, Math.ceil(field.max * tickSeconds / distance));
    const steps = Math.min(maxSubsteps, required);
    // If the display budget is reached, advance less tracer time at the same CFL.
    const dt = steps < required ? distance / field.max : tickSeconds / steps;
    tails.set(previous); previous.set(positions);
    for(let i=0;i<positions.length;i+=3) {
      let x=positions[i], y=positions[i+1], z=positions[i+2];
      let split=false, lost=false;
      for(let n=0;n<steps;n++) {
        sampleVelocity(field,x,y,z,velocity);
        const rect=!!field.meta.cell_edges_m;
        const mx=rect?moved(field,0,x,.5*dt*velocity[0]):x+.5*dt*velocity[0]/hx;
        const my=rect?moved(field,1,y,.5*dt*velocity[1]):y+.5*dt*velocity[1]/hy;
        const mz=rect?moved(field,2,z,.5*dt*velocity[2]):z+.5*dt*velocity[2]/hz;
        if(!fluid(field,mx,my,mz)){lost=true;break;}
        sampleVelocity(field,mx,my,mz,velocity);
        const dx=rect?moved(field,0,x,dt*velocity[0])-x:dt*velocity[0]/hx;
        const dy=rect?moved(field,1,y,dt*velocity[1])-y:dt*velocity[1]/hy;
        const dz=rect?moved(field,2,z,dt*velocity[2])-z:dt*velocity[2]/hz;
        if(!openSegment(field,x,y,z,dx,dy,dz)){lost=true;break;}
        x=Math.fround(x+dx); y=Math.fround(y+dy); z=Math.fround(z+dz);
        if(z<0 || z>=nz){if(sealedSpan(field)){lost=true;break;}z=Math.fround(wrap(z,nz));if(z>=nz)z=0;split=true;}
        if(!fluid(field,x,y,z)){lost=true;break;}
      }
      if(lost){
        // Most tracers re-enter at the inlet. Interior seeds also sample the wake.
        seedParticle(i,random()<.88);
      }else{
        positions[i]=x; positions[i+1]=y; positions[i+2]=z;
        if(split)for(let a=i;a<i+3;a++)previous[a]=tails[a]=positions[a];
      }
    }
  }

  function advance(field, seconds, maxSubsteps = Infinity) {
    if(count===0 || field.max===0)return false;
    carry+=seconds;
    const steps=Math.floor(carry/tickSeconds);
    carry-=steps*tickSeconds;
    for(let n=0;n<steps;n++)step(field,maxSubsteps);
    return steps>0;
  }
  return {count,positions,previous,tails,advance};
}

// Integrate instantaneous streamlines in both directions from inlet and wake seeds.
export function volumeStreamlines(field, density = 1) {
  const [nx,ny,nz]=field.dim, paths=[];
  if(!field.max)return paths;
  const v=[0,0,0];
  function direction(p,sign) {
    if(!fluid(field,...p))return null;
    sampleVelocity(field,...p,v);
    if(Math.hypot(...v)<1e-5*field.max)return null;
    for(let a=0;a<3;a++)v[a]/=widthAt(field,a,a===2?Math.floor(wrap(p[a],nz)):Math.floor(p[a]));
    const n=Math.hypot(...v);
    return v.map(x=>sign*x/n);
  }
  function trace(start,sign,limit){
    let p=start;
    for(let n=0;n<limit;n++){
      const a=direction(p,sign);if(!a)break;
      const mid=p.map((x,i)=>x+.4*a[i]), b=direction(mid,sign);
      if(!b)break;
      const delta=b.map(x=>.8*x),q=p.map((x,i)=>x+delta[i]);
      if(q[2]<0||q[2]>=nz||!openSegment(field,...p,...delta))break;
      const cell=Math.floor(p[0])+nx*(Math.floor(p[1])+ny*Math.floor(p[2]));
      paths.push({pts:[p,q],cell,kind:'line'});p=q;
    }
  }
  const inletRows = Math.round(14 * density);
  const wakeRows = Math.max(2, Math.round(5 * Math.sqrt(density)));
  const inlet = inletPlane(field);
  const [across, stacked] = [0, 1, 2].filter(axis => axis !== inlet.axis);
  for (const depth of [.22, .52, .78]) for (let row = 0; row < inletRows; row++) {
    const seed = [];
    seed[inlet.axis] = inlet.index + .5;
    seed[across] = field.dim[across] * (row + .5) / inletRows;
    seed[stacked] = field.dim[stacked] * depth;
    trace(seed, 1, field.dim[inlet.axis] * 2);
  }
  for(let i=0;i<wakeRows;i++)for(let j=0;j<wakeRows;j++){
    const p=[nx*(.35+.40*i/(wakeRows-1)),ny*(.38+.26*j/(wakeRows-1)),nz*.52];
    for(const sign of [-1,1])trace(p,sign,35);
  }
  return paths;
}
