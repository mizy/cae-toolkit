// MAC storage: component a at cell c denotes the outward (+a) face velocity.
const N = vec3i(i32(GRID_X),i32(GRID_Y),DEPTH);
const PLANE_CELLS = GRID_X*GRID_Y;
const ex = vec3i(1,0,0);
const ey = vec3i(0,1,0);
const ez = vec3i(0,0,1);
struct Params { inlet:f32, layer:u32, obstacle:u32, volume_inverse:u32 }
@group(0) @binding(0) var<storage,read_write> velocity:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> predicted:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> pressure:array<f32>;
@group(0) @binding(3) var<storage,read_write> divergence:array<f32>;
@group(0) @binding(4) var<storage,read_write> pixels:array<vec4f>;
@group(0) @binding(5) var<uniform> settings:Params;
@group(0) @binding(6) var<storage,read_write> checks:array<atomic<u32>,4>;
fn idx(c:vec3i)->u32 {
  let k=clamp(c,vec3i(0),N-1);
  return u32(k.x+N.x*(k.y+N.y*((c.z+N.z)%N.z)));
}
@group(0) @binding(9) var<uniform> solid_bits:array<vec4u,MASK_VECS>;
fn solid(c:vec3i)->bool{
  if(settings.obstacle==0u){return false;}
  if(REFERENCE_SQUARE){return c.x>=22 && c.x<30 && c.y>=17 && c.y<25;}
  if(c.x<0 || c.x>=N.x || c.y<0 || c.y>=N.y){return false;}
  var i=u32(c.y*N.x+c.x);
  if(VOLUMETRIC){i+=u32((c.z+N.z)%N.z)*u32(N.y*N.x);}
  let word=i>>5u;
  return ((solid_bits[word>>2u][word&3u]>>(i&31u))&1u)!=0u;
}
fn blocked(c:vec3i,a:vec3i)->bool{return solid(c)||solid(c+a)||(a.y==1 && (c.y<0 || c.y>=N.y-1));}
// For the internal-flow verification, prescribe the analytical developed inlet.
fn inlet_x(row:i32)->f32{
  if(PARABOLIC){
    let eta=(f32(clamp(row,0,N.y-1))+0.5)/f32(N.y);
    return 6.*settings.inlet*eta*(1.-eta);
  }
  return settings.inlet;
}
// One additional predictor face per yz row. Its accepted value travels in
// the unused fourth lane of the first cell velocity and its usual checkpoint.
fn inlet_index(c:vec3i)->u32{return u32(N.x*N.y*N.z)+idx(vec3i(0,c.y,c.z))/u32(N.x);}
fn left_normal(c:vec3i)->f32{
  if(PRESSURE_PORTS){return velocity[idx(vec3i(0,c.y,c.z))].w;}
  return inlet_x(c.y);
}
fn face(c:vec3i,k:u32)->f32{
  if(c.x<0){
    if(k==0u){return left_normal(c);}
    if(!PRESSURE_PORTS){return 0.;}
  }
  if(k==1u && c.y<0){return 0.;}
  return velocity[idx(c)][k];
}
fn minmod(a:f32,b:f32)->f32{
  return select(0.,sign(a)*min(abs(a),abs(b)),a*b>0.);
}
// The coarse inverse occupies the first 60 x 60 entries. Cell widths follow
// in physical axis order on a rectilinear lattice; z is periodic.
fn widths(c:vec3i)->vec3f{
  if(!RECT){return vec3f(dx);}
  return vec3f(weights[3600u+u32(clamp(c.x,0,N.x-1))],
    weights[3600u+GRID_X+u32(clamp(c.y,0,N.y-1))],
    weights[3600u+GRID_X+GRID_Y+u32((c.z+2*N.z)%N.z)]);
}
fn centre_distance(c:vec3i,e:vec3i)->f32{
  return dot(.5*(widths(c)+widths(c+e)),abs(vec3f(e)));
}
// Diffusion and limited face transport on the dual volume around a MAC face.
fn rect_transport(c:vec3i,k:u32,a:vec3i,d:u32,e:vec3i,v:f32,lo:f32,hi:f32)->f32{
  let h=widths(c);let hplus=widths(c+a);let high=widths(c+e);let low=widths(c-e);
  let normal=(k==d);
  let dm=select(.5*(h[d]+low[d]),h[d],normal);
  let dp=select(.5*(h[d]+high[d]),high[d],normal);
  let west=.5*h[d];let east=.5*select(h[d],high[d],normal);
  let weight=h[k]/(h[k]+hplus[k]);
  var sp=weight*face(c,d)+(1.-weight)*face(c+a,d);
  var sm=weight*face(c-e,d)+(1.-weight)*face(c+a-e,d);
  if(normal){sp=.5*(v+hi);sm=.5*(v+lo);}
  let slope=minmod((v-lo)/dm,(hi-v)/dp);
  let dp2=select(.5*(high[d]+widths(c+2*e)[d]),widths(c+2*e)[d],normal);
  let dm2=select(.5*(low[d]+widths(c-2*e)[d]),low[d],normal);
  let sh=minmod((hi-v)/dp,(face(c+2*e,k)-hi)/dp2);
  let sl=minmod((lo-face(c-2*e,k))/dm2,(v-lo)/dm);
  let fp=sp*select(hi-(dp-east)*sh,v+east*slope,sp>=0.);
  let fm=sm*select(v-west*slope,lo+(dm-west)*sl,sm>=0.);
  return (nu*((hi-v)/dp-(v-lo)/dm)-(fp-fm))/(east+west);
}
// h times the inward wall-normal gradient of a tangential face velocity.
fn wall_gradient(v:f32,c:vec3i,k:u32,a:vec3i,toward_wall:vec3i)->f32{
  let next=c-toward_wall;
  // The solved x face at x=0 is stored at c.x=-1 for a pressure inlet.
  if(next.x<select(0,-1,PRESSURE_PORTS && k==0u) || next.x>=N.x || blocked(next,a)){return 2.*v;}
  if(next.y<0 || next.y>=N.y){
    if(NO_SLIP){return 2.*v;}
    return 3.*v; // Symmetry opposite the wall: the mirrored second average is v.
  }
  // Integrate a*y+b*y² over each of the first two face strips. Their means
  // give h*a=(7*v0-v1)/2. This uses the same area-average convention as flux.
  return .5*(7.*v-face(next,k));
}
fn advect(c:vec3i,k:u32,a:vec3i)->f32{
  if(blocked(c,a)){return 0.;}
  let v=face(c,k);
  let dirs=array<vec3i,3>(ex,ey,ez);
  var rate=0.;
  for(var d=0u;d<select(2u,3u,DEPTH>1);d++){
    let e=dirs[d];
    var hi=face(c+e,k);
    var lo=face(c-e,k);
    // Mirrored ghost velocity at a transverse no-slip obstacle face.
    let high_wall=k!=d && solid(c+e) && solid(c+a+e);
    let low_wall=k!=d && solid(c-e) && solid(c+a-e);
    if(high_wall){hi=-v;}
    if(low_wall){lo=-v;}
    if((NO_SLIP || GROUND) && d==1u && k!=1u){
      if(c.y==0){lo=-v;}
      if(NO_SLIP && c.y==N.y-1){hi=-v;}
    }
    if(RECT){rate+=rect_transport(c,k,a,d,e,v,lo,hi);continue;}
    var speed_hi=0.5*(face(c,d)+face(c+a,d));
    var speed_lo=0.5*(face(c-e,d)+face(c+a-e,d));
    if(k==d){
      speed_hi=0.5*(v+hi);
      speed_lo=0.5*(v+lo);
    }
    let slope=minmod(v-lo,hi-v);
    let slope_lo=minmod(lo-face(c-2*e,k),v-lo);
    let slope_hi=minmod(hi-v,face(c+2*e,k)-hi);
    let flux_hi=speed_hi*select(hi-0.5*slope_hi,v+0.5*slope,speed_hi>=0.);
    let flux_lo=speed_lo*select(v-0.5*slope,lo+0.5*slope_lo,speed_lo>=0.);
    var diffusion=hi+lo-2.*v;
    if(QUADRATIC_WALL && k!=d){
      if(high_wall || (NO_SLIP && d==1u && c.y==N.y-1)){diffusion+=2.*v-wall_gradient(v,c,k,a,e);}
      if(low_wall || (NO_SLIP && d==1u && c.y==0)){diffusion+=2.*v-wall_gradient(v,c,k,a,-e);}
    }
    rate+=nu*diffusion/(dx*dx)-(flux_hi-flux_lo)/dx;
  }
  return v+dt*rate;
}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn predict(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);
  var vz=0.;
  if(DEPTH>1){vz=advect(c,2u,ez);}
  var u=advect(c,0u,ex);
  if(PRESSURE_PORTS){
    let kick=dt*(drive_drop/(f32(N.x)*dx));
    if(!blocked(c,ex)){u+=kick;}
    if(c.x==0){predicted[inlet_index(c)].x=advect(c-ex,0u,ex)+kick;}
  }
  predicted[idx(c)]=vec4f(u,advect(c,1u,ey),vz,0.);
}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn rhs(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);let f=predicted[idx(c)];
  var inlet=predicted[idx(c-ex)].x;
  if(c.x==0){
    inlet=inlet_x(c.y);
    if(PRESSURE_PORTS){inlet=predicted[inlet_index(c)].x;}
  }
  let bottom=select(predicted[idx(c-ey)].y,0.,c.y==0);
  if(RECT){
    let h=widths(c);
    let delta=f.xyz-vec3f(inlet,bottom,predicted[idx(c-ez)].z);
    divergence[idx(c)]=dot(delta,vec3f(h.y*h.z,h.x*h.z,h.x*h.y))/(dx*dt);
    return;
  }
  divergence[idx(c)]=(f.x-inlet+f.y-bottom+f.z-predicted[idx(c-ez)].z)*dx/dt;
}
fn stencil(c:vec3i)->vec2f{
  let dirs=array<vec3i,6>(ex,-ex,ey,-ey,ez,-ez);
  var sum=0.;var diag=0.;
  for(var d=0u;d<select(4u,6u,DEPTH>1);d++){
    let n=c+dirs[d];
    // Homogeneous residual pressure is prescribed at both physical end faces.
    if(PRESSURE_PORTS && (n.x<0||n.x==N.x)){diag+=2.;continue;}
    if(n.x<0||n.y<0||n.y>=N.y||solid(n)){continue;}
    var coefficient=1.;
    if(RECT){let h=widths(c);coefficient=h.x*h.y*h.z/(dx*h[d/2u]*centre_distance(c,dirs[d]));}
    diag+=coefficient;
    if(n.x<N.x){sum+=coefficient*pressure[idx(n)];}
  }
  return vec2f(sum,diag);
}
fn relax(c:vec3i,color:i32){
  if(solid(c)||((c.x+c.y+c.z)%2)!=color){return;}
  let st=stencil(c);let i=idx(c);
  pressure[i]+=1.83*((st.x-divergence[i])/st.y-pressure[i]);
}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn red(@builtin(global_invocation_id) id:vec3u){relax(vec3i(id),0);}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn black(@builtin(global_invocation_id) id:vec3u){relax(vec3i(id),1);}
fn corrected(c:vec3i,a:vec3i,v:f32)->f32{
  if(blocked(c,a)){return 0.;}
  let n=c+a;
  let p=select(pressure[idx(n)],select(0.,-pressure[idx(c)],PRESSURE_PORTS),n.x==N.x);
  if(RECT){return v-dt/centre_distance(c,a)*(p-pressure[idx(c)]);}
  return v-dt/dx*(p-pressure[idx(c)]);
}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn project(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);let i=idx(c);let f=predicted[i];
  var left=0.;
  if(PRESSURE_PORTS && c.x==0){left=predicted[inlet_index(c)].x-2.*dt/dx*pressure[i];}
  velocity[i]=vec4f(corrected(c,ex,f.x),corrected(c,ey,f.y),corrected(c,ez,f.z),left);
  if(REFINE){predicted[i].w=f.w+pressure[i];}
}
fn net_velocity(c:vec3i)->f32{
  let v=velocity[idx(c)];
  let incoming=vec3f(face(c-ex,0u),select(face(c-ey,1u),0.,c.y==0),face(c-ez,2u));
  if(RECT){return dot(v.xyz-incoming,vec3f(dx)/widths(c));}
  if(REFINE){let delta=v.xyz-incoming;return delta.x+delta.y+delta.z;}
  return v.x-incoming.x+v.y-incoming.y+v.z-incoming.z;
}
// Iterative refinement starts from the already projected faces. A small
// incremental pressure can resolve residuals lost when updating a large total.
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn refine_rhs(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);let i=idx(c);
  divergence[i]=net_velocity(c)*dx/dt;
  if(RECT){let h=widths(c);divergence[i]*=h.x*h.y*h.z/(dx*dx*dx);}
  predicted[i]=vec4f(velocity[i].xyz,predicted[i].w);
  if(PRESSURE_PORTS && c.x==0){predicted[inlet_index(c)].x=velocity[i].w;}
  pressure[i]=0.;
}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn check_divergence(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);let i=idx(c);
  // Projection has finished reading neighbouring increments. Restore the
  // total kinematic pressure before computing forces or starting the next step.
  if(REFINE){pressure[i]=predicted[i].w;}
  if(solid(c)){return;}
  let err=abs(net_velocity(c))/dx;
  atomicMax(&checks[0],bitcast<u32>(err));
  if(PRESSURE_PORTS || QUADRATIC_WALL){
    let v=abs(velocity[i]);
    var ux=max(v.x,v.w);
    if(!PRESSURE_PORTS && c.x==0){ux=max(ux,abs(inlet_x(c.y)));}
    atomicMax(&checks[1],bitcast<u32>(ux));
    atomicMax(&checks[2],bitcast<u32>(v.y));
    atomicMax(&checks[3],bitcast<u32>(v.z));
  }
}
fn centered_velocity(c:vec3i)->vec3f{
  return 0.5*(velocity[idx(c)].xyz+vec3f(face(c-ex,0u),select(face(c-ey,1u),0.,c.y==0),face(c-ez,2u)));
}
fn physical_q(c:vec3i)->f32{
  let q=pressure[idx(c)];
  if(PRESSURE_PORTS){return q+drive_drop*(1.-(f32(c.x)+.5)/f32(N.x));}
  return q;
}
// Each x-face dual strip covers half of this primal wall panel. At an edge
// a half panel drains v to a blocked neighbour, equivalent to half of 2*v.
fn panel_gradient(c:vec3i,e:vec3i,u:f32)->f32{
  if(!QUADRATIC_WALL){return 2.*u;}
  var shear=0.;
  for(var i=0;i<2;i++){
    let b=c-i*ex;
    if(blocked(b,ex)){continue;}
    let v=face(b,0u);
    if(solid(b+e) && solid(b+ex+e)){shear+=.5*wall_gradient(v,b,0u,ex,e);}
    else{shear+=v;}
  }
  return shear;
}
// Streamwise wall force on a fluid voxel divided by one layer thickness.
// Pressure uses the gauge-free kinematic field: a uniform datum cancels on
// every closed solid, even for a very large display-pressure offset.
fn surface_force(c:vec3i,u:f32)->f32{
  if(solid(c)){return 0.;}
  var force=0.;
  if(RECT){
    let h=widths(c);
    if(solid(c+ex)){force+=physical_q(c)*h.y*h.z;}
    if(solid(c-ex)){force-=physical_q(c)*h.y*h.z;}
    for(var side=-1;side<=1;side+=2){
      if(solid(c+side*ey)){force+=2.*nu*u*h.x*h.z/h.y;}
      if(solid(c+side*ez)){force+=2.*nu*u*h.x*h.y/h.z;}
    }
    return rho*force*f32(N.z)/SPAN;
  }
  if(solid(c+ex)){force+=physical_q(c)*dx;}
  if(solid(c-ex)){force-=physical_q(c)*dx;}
  if(solid(c+ey)){force+=nu*panel_gradient(c,ey,u);}
  if(solid(c-ey)){force+=nu*panel_gradient(c,-ey,u);}
  if(VOLUMETRIC){
    if(solid(c+ez)){force+=nu*panel_gradient(c,ez,u);}
    if(solid(c-ez)){force+=nu*panel_gradient(c,-ez,u);}
  }
  return rho*force;
}
@compute @workgroup_size(8,4)
fn slice_field(@builtin(global_invocation_id) id:vec3u){
  let xy=vec2i(id.xy);let i=id.x+GRID_X*id.y;
  let c=vec3i(xy,i32(settings.layer));
  let v=centered_velocity(c);
  pixels[i]=vec4f(physical_q(c)*rho+p_out,length(v),surface_force(c,v.x),select(0.,1.,solid(c)));
  if(VOLUMETRIC){
    var column=vec4f(0.,3.402823e38,-3.402823e38,0.);
    for(var z=0;z<N.z;z++){
      let voxel=vec3i(xy,z);
      if(solid(voxel)){continue;}
      let u=centered_velocity(voxel);
      let p=physical_q(voxel)*rho+p_out;
      column+=vec4f(surface_force(voxel,u.x)/f32(N.z),0.,0.,0.);
      column.y=min(column.y,p);column.z=max(column.z,p);column.w=max(column.w,length(u));
    }
    pixels[PLANE_CELLS+2u+i]=column;
  }
}

// Restrict the fine Poisson residual to span-averaged 8 x 8 blocks.
@group(0) @binding(7) var<storage,read_write> coarse:array<f32>;
@group(0) @binding(8) var<storage,read> weights:array<f32>;
var<workgroup> tile:array<f32,64>;
@compute @workgroup_size(8,8)
fn restrict_residual(@builtin(workgroup_id) block:vec3u,@builtin(local_invocation_id) local:vec3u){
  let index=local.y*8u+local.x;
  var residual=0.;
  for(var y=local.y;y<BLOCK;y+=8u){
  for(var x=local.x;x<BLOCK;x+=8u){
  for(var z=0;z<N.z;z++){
    let c=vec3i(vec2i(block.xy*BLOCK+vec2u(x,y)),z);
    if(!solid(c)){
      let st=stencil(c);
      residual+=divergence[idx(c)]-(st.x-st.y*pressure[idx(c)]);
    }
  }
  }
  }
  tile[index]=residual;
  workgroupBarrier();
  if(index==0u){
    var total=0.;
    for(var i=0u;i<64u;i++){total+=tile[i];}
    coarse[block.y*12u+block.x]=total/f32(DEPTH);
  }
}
@compute @workgroup_size(60)
fn infer(@builtin(local_invocation_index) i:u32){
  var out=0.;
  for(var j=0u;j<60u;j++){out+=weights[i*60u+j]*coarse[j];}
  coarse[60u+i]=out;
}
fn correction(x:i32,y:i32)->f32{return coarse[60u+u32(clamp(x,0,11)+12*clamp(y,0,4))];}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn prolong(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);
  if(solid(c)){return;}
  let q=(vec2f(id.xy)+0.5)/f32(BLOCK)-0.5;let b=vec2i(floor(q));let t=fract(q);
  let a=mix(correction(b.x,b.y),correction(b.x+1,b.y),t.x);
  let d=mix(correction(b.x,b.y+1),correction(b.x+1,b.y+1),t.x);
  // The final coarse centre is 4.5 cells from the prescribed outlet ghost.
  var gain=select(0.75,min(1.,f32(N.x-c.x)/(.5*f32(BLOCK)+.5)),VOLUMETRIC && settings.volume_inverse!=0u);
  if(PRESSURE_PORTS){
    gain=select(.75,1.,settings.volume_inverse!=0u)*min(1.,min(f32(c.x)+.5,f32(N.x-c.x)-.5)/(.5*f32(BLOCK)));
  }
  pressure[idx(c)]+=gain*mix(a,d,t.y);
}
var<workgroup> coarse_p:array<f32,60>;
@compute @workgroup_size(60)
fn coarse_iterate(@builtin(local_invocation_index) i:u32){
  let x=i%12u;let y=i/12u;
  coarse_p[i]=0.;workgroupBarrier();
  for(var sweep=0;sweep<24;sweep++){
    for(var parity=0u;parity<2u;parity++){
      if((x+y)%2u==parity){
        var sum=0.;var d=1.;
        if(PRESSURE_PORTS){d+=select(0.,2.,x==0u)+select(0.,1.,x==11u);}
        if(x<11u){sum+=coarse_p[i+1u];}
        if(x>0u){sum+=coarse_p[i-1u];d+=1.;}
        if(y<4u){sum+=coarse_p[i+12u];d+=1.;}
        if(y>0u){sum+=coarse_p[i-12u];d+=1.;}
        coarse_p[i]+=1.65*((sum-coarse[i])/d-coarse_p[i]);
      }
      workgroupBarrier();
    }
  }
  coarse[60u+i]=coarse_p[i];
}
var<workgroup> aggregates:array<vec4f,64>;
var<workgroup> sections:array<vec3f,64>;
@compute @workgroup_size(64)
fn summarize(@builtin(local_invocation_index) lane:u32){
  var v=vec4f(0.,3.402823e38,-3.402823e38,0.);
  for(var i=lane;i<PLANE_CELLS;i+=64u){
    if(VOLUMETRIC){
      let col=pixels[PLANE_CELLS+2u+i];
      v=vec4f(v.x+col.x,min(v.y,col.y),max(v.z,col.z),max(v.w,col.w));
    }else{
      let p=pixels[i];
      if(p.w<0.5){v=vec4f(v.x+p.z,min(v.y,p.x),max(v.z,p.x),max(v.w,p.y));}
    }
  }
  var section=vec3f(0.);
  for(var row=lane;row<u32(N.y*N.z);row+=64u){
    let y=i32(row)%N.y;let z=i32(row)/N.y;
    let left=vec3i(0,y,z);let right=vec3i(N.x-1,y,z);
    if(RECT){
      let h=widths(left);let area=h.y*h.z*f32(N.z)/SPAN;
      section+=area*vec3f((physical_q(left)-physical_q(right))*rho/HEIGHT,left_normal(left),velocity[idx(right)].x);
      continue;
    }
    section+=vec3f((physical_q(left)-physical_q(right))*rho/f32(N.y),left_normal(left)*dx,velocity[idx(right)].x*dx);
  }
  sections[lane]=section/f32(N.z);
  aggregates[lane]=v;workgroupBarrier();
  if(lane==0u){
    var a=aggregates[0];
    for(var i=1u;i<64u;i++){let b=aggregates[i];a=vec4f(a.x+b.x,min(a.y,b.y),max(a.z,b.z),max(a.w,b.w));}
    var section_sum=sections[0];
    for(var i=1u;i<64u;i++){section_sum+=sections[i];}
    pixels[PLANE_CELLS]=a;
    var transport=0.;
    if(PRESSURE_PORTS || QUADRATIC_WALL){
      let speed=bitcast<f32>(atomicLoad(&checks[1]))+bitcast<f32>(atomicLoad(&checks[2]))+bitcast<f32>(atomicLoad(&checks[3]));
      transport=dt/dx*(speed+DIFFUSION_FACTOR*nu/dx);
    }
    pixels[PLANE_CELLS+1u]=vec4f(section_sum,transport);
  }
}
