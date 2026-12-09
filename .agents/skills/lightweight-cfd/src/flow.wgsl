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
fn span_index(z:i32)->i32{
  if(SEALED_SPAN){return clamp(z,0,N.z-1);}
  return (z+2*N.z)%N.z;
}
fn outside_span(c:vec3i)->bool{return SEALED_SPAN && (c.z<0 || c.z>=N.z);}
fn idx(c:vec3i)->u32 {
  let k=clamp(c,vec3i(0),N-1);
  return u32(k.x+N.x*(k.y+N.y*span_index(c.z)));
}
@group(0) @binding(9) var<uniform> solid_bits:array<vec4u,MASK_VECS>;
fn body_mask(c:vec3i)->bool{
  if(settings.obstacle==0u){return false;}
  if(REFERENCE_SQUARE){return c.x>=22 && c.x<30 && c.y>=17 && c.y<25;}
  if(c.x<0 || c.x>=N.x || c.y<0 || c.y>=N.y || outside_span(c)){return false;}
  var i=u32(c.y*N.x+c.x);
  if(VOLUMETRIC){i+=u32(span_index(c.z))*u32(N.y*N.x);}
  let word=i>>5u;
  return ((solid_bits[word>>2u][word&3u]>>(i&31u))&1u)!=0u;
}
// The immersed-surface predictor and pressure solve include the fictitious
// fluid on both sides. The raster still identifies the displayed body.
fn solid(c:vec3i)->bool{return !IMMERSED && body_mask(c);}
fn blocked(c:vec3i,a:vec3i)->bool{
  return solid(c)||solid(c+a)||(a.y==1 && (c.y<0 || c.y>=N.y-1))
      || (a.z==1 && (outside_span(c) || outside_span(c+a))) || (CUT_CELLS && positive_open(c,a)==0.);
}
// For the internal-flow verification, prescribe the analytical developed inlet.
fn inlet_x(c:vec3i)->f32{
  let row=clamp(c.y,0,N.y-1);
  if(PROFILED_INLET){
    let yz=idx(vec3i(0,row,c.z))/GRID_X;
    return settings.inlet*weights[3600u+GRID_X+GRID_Y+u32(N.z)+yz];
  }
  if(PARABOLIC){
    if(RECT){
      // Prescribed strip averages follow the coarse inverse and axis widths.
      return settings.inlet*weights[3600u+GRID_X+GRID_Y+u32(N.z)+u32(clamp(row,0,N.y-1))];
    }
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
  return inlet_x(c);
}
fn face(c:vec3i,k:u32)->f32{
  if(c.x<0){
    if(k==0u){return left_normal(c);}
    if(!PRESSURE_PORTS){return 0.;}
  }
  if(k==1u && c.y<0){return 0.;}
  if(k==2u && outside_span(c)){return 0.;}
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
    weights[3600u+GRID_X+GRID_Y+u32(span_index(c.z))]);
}
fn centre_distance(c:vec3i,e:vec3i)->f32{
  return dot(.5*(widths(c)+widths(c+e)),abs(vec3f(e)));
}
const RECT_TRANSPORT_CHECK = RECT && (QUADRATIC_WALL || SMAGORINSKY_CS_SQUARED>0. || SST || IMMERSED || AXIAL_DUCT || SEALED_SPAN || EQUILIBRIUM_WALL);
// Diffusion and limited face transport on the dual volume around a MAC face.
fn rect_transport(c:vec3i,k:u32,a:vec3i,d:u32,e:vec3i,v:f32,lo:f32,hi:f32,mirrored:vec2<bool>)->vec2f{
  let h=widths(c);let hplus=widths(c+a);let high=widths(c+e);let low=widths(c-e);
  let normal=(k==d);
  let dm=select(.5*(h[d]+low[d]),h[d],normal);
  let dp=select(.5*(h[d]+high[d]),high[d],normal);
  let west=.5*h[d];let east=.5*select(h[d],high[d],normal);
  let weight=h[k]/(h[k]+hplus[k]);
  var sp=weight*face(c,d)+(1.-weight)*face(c+a,d);
  var sm=weight*face(c-e,d)+(1.-weight)*face(c+a-e,d);
  if(normal){sp=.5*(v+hi);sm=.5*(v+lo);}
  var area_lo=1.;var area_hi=1.;var fluid_ratio=1.;
  if(CUT_CELLS){
    let w=select(weight,.5,normal);
    let f00=open_fraction(c-e,d);let f01=open_fraction(c+a-e,d);
    let f10=open_fraction(c,d);let f11=open_fraction(c+a,d);
    area_lo=mix(f01,f00,w);area_hi=mix(f11,f10,w);
    sm=w*f00*face(c-e,d)+(1.-w)*f01*face(c+a-e,d);
    sp=w*f10*face(c,d)+(1.-w)*f11*face(c+a,d);
    if(blocked(c-e,a)){area_lo=0.;sm=0.;}
    if(blocked(c+e,a)){area_hi=0.;sp=0.;}
    fluid_ratio=mix(flow_fraction(c+a),flow_fraction(c),weight);
  }
  let slope=minmod((v-lo)/dm,(hi-v)/dp);
  let dp2=select(.5*(high[d]+widths(c+2*e)[d]),widths(c+2*e)[d],normal);
  let dm2=select(.5*(low[d]+widths(c-2*e)[d]),low[d],normal);
  let sh=minmod((hi-v)/dp,(face(c+2*e,k)-hi)/dp2);
  let sl=minmod((lo-face(c-2*e,k))/dm2,(v-lo)/dm);
  let fp=sp*select(hi-(dp-east)*sh,v+east*slope,sp>=0.);
  let fm=sm*select(v-west*slope,lo+(dm-west)*sl,sm>=0.);
  let dual_width=(east+west)*fluid_ratio;
  var grad_lo=(v-lo)/dm;
  var grad_hi=(hi-v)/dp;
  var weight_lo=select(1.,2.,mirrored.x)/dm;
  var weight_hi=select(1.,2.,mirrored.y)/dp;
  // A mirrored ghost lies one fluid-cell width beyond the face, not at the
  // geometrically smoothed spacing between unequal fluid and solid cells.
  if(mirrored.x){
    grad_lo=2.*v/h[d];
    weight_lo=2./h[d];
  }
  if(mirrored.y){
    grad_hi=-2.*v/h[d];
    weight_hi=2./h[d];
  }
  if(QUADRATIC_WALL && mirrored.x){
    grad_lo=wall_gradient(v,c,k,a,-e)/h[d];
    weight_lo=wall_row_bound(h[d], high[d]);
  }
  if(QUADRATIC_WALL && mirrored.y){
    grad_hi=-wall_gradient(v,c,k,a,e)/h[d];
    weight_hi=wall_row_bound(h[d], low[d]);
  }
  var stress_lo=nu*grad_lo;var stress_hi=nu*grad_hi;
  var bound_lo=nu*weight_lo;var bound_hi=nu*weight_hi;
  let model_lower_wall=mirrored.x && (!EQUILIBRIUM_FLOOR_ONLY || (d==1u && c.y==0 && BOTTOM_NO_SLIP));
  let model_upper_wall=mirrored.y && !EQUILIBRIUM_FLOOR_ONLY;
  if(EQUILIBRIUM_WALL && !CUT_CELLS && model_lower_wall){
    let wall=equilibrium_wall_stress(c,k,a,d,v,.5*h[d]);
    stress_lo=wall.x;bound_lo=wall.y;
  }
  if(EQUILIBRIUM_WALL && !CUT_CELLS && model_upper_wall){
    let wall=equilibrium_wall_stress(c,k,a,d,v,.5*h[d]);
    stress_hi=-wall.x;bound_hi=wall.y;
  }
  let viscous_flux=select(nu*(grad_hi-grad_lo),area_hi*stress_hi-area_lo*stress_lo,CUT_CELLS || EQUILIBRIUM_WALL);
  let base=(viscous_flux-(fp-fm))/dual_width;
  if(!RECT_TRANSPORT_CHECK){return vec2f(base,0.);}
  var upper=vec2f(0.);var lower=vec2f(0.);
  if(SMAGORINSKY_CS_SQUARED>0. || SST){
    upper=sgs_edge(select(c,c+e,normal),k,a,d,e,dp);
    lower=sgs_edge(select(c-e,c,normal),k,a,d,e,dm);
  }
  let molecular_bound=select(nu*(weight_lo+weight_hi),area_lo*bound_lo+area_hi*bound_hi,CUT_CELLS || EQUILIBRIUM_WALL);
  let viscous=molecular_bound+upper.y+lower.y;
  let advection=max(abs(sp),abs(sm));
  return vec2f(base+(upper.x-lower.x)/dual_width,(advection+viscous)/dual_width);
}
// The absolute coefficients of the two-strip wall reconstruction bound
// explicit diffusion at this dual face, including the one-strip fallbacks.
fn wall_row_bound(h:f32,next_h:f32)->f32{
  let r=next_h/h;
  return max(3.,2.+(4.+2.*r)/((1.+r)*(1.+r)) + 2./((1.+r)*(1.+r)))/h;
}
// h times the inward wall-normal gradient of a tangential face velocity.
fn wall_gradient(v:f32,c:vec3i,k:u32,a:vec3i,toward_wall:vec3i)->f32{
  let next=c-toward_wall;
  // The solved x face at x=0 is stored at c.x=-1 for a pressure inlet.
  if(next.x<select(0,-1,PRESSURE_PORTS && k==0u) || next.x>=N.x || blocked(next,a)){return 2.*v;}
  if(next.y<0 || next.y>=N.y){
    if(select(TOP_NO_SLIP,BOTTOM_NO_SLIP,next.y<0)){return 2.*v;}
    return 3.*v; // Symmetry opposite the wall: the mirrored second average is v.
  }
  if(outside_span(next)){return select(3.*v,2.*v,SIDE_NO_SLIP);}
  // Integrate a*y+b*y² over each of the first two face strips. Their means
  // give h*a=(7*v0-v1)/2. This uses the same area-average convention as flux.
  if(RECT){
    let axis=abs(vec3f(toward_wall));
    let r=dot(widths(next),axis)/dot(widths(c),axis);
    // Exact derivative of a*y + b*y² fitted to the first two strip averages.
    return 2.*v+((4.+2.*r)*v-2.*face(next,k))/((1.+r)*(1.+r));
  }
  return .5*(7.*v-face(next,k));
}
fn advect(c:vec3i,k:u32,a:vec3i)->vec2f{
  if(blocked(c,a)){return vec2f(0.);}
  let v=face(c,k);
  let dirs=array<vec3i,3>(ex,ey,ez);
  var rate=0.;
  var transport=0.;
  for(var d=0u;d<select(2u,3u,DEPTH>1);d++){
    let e=dirs[d];
    var hi=face(c+e,k);
    var lo=face(c-e,k);
    // Mirrored ghost velocity at a transverse no-slip obstacle face.
    let high_wall=k!=d && solid(c+e) && solid(c+a+e);
    let low_wall=k!=d && solid(c-e) && solid(c+a-e);
    let mirrored_hi=high_wall || (TOP_NO_SLIP && d==1u && k!=1u && c.y==N.y-1)
        || (SIDE_NO_SLIP && d==2u && k!=2u && c.z==N.z-1);
    let mirrored_lo=low_wall || (BOTTOM_NO_SLIP && d==1u && k!=1u && c.y==0)
        || (SIDE_NO_SLIP && d==2u && k!=2u && c.z==0);
    if(mirrored_hi){hi=-v;}
    if(mirrored_lo){lo=-v;}
    if(RECT){
      let local=rect_transport(c,k,a,d,e,v,lo,hi,vec2<bool>(mirrored_lo,mirrored_hi));
      rate+=local.x;
      transport+=local.y;
      continue;
    }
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
  if(CUT_CELLS){
    let wall=cut_face_wall(c,k,a,v);
    rate+=wall.x;
    transport+=wall.y;
  }
  return vec2f(v+dt*rate,dt*transport);
}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn predict(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);
  var vz=vec2f(0.);
  if(DEPTH>1){vz=advect(c,2u,ez);}
  var u=advect(c,0u,ex);
  let v=advect(c,1u,ey);
  if(PRESSURE_PORTS){
    let kick=dt*(drive_drop/(f32(N.x)*dx));
    if(!blocked(c,ex)){u.x+=kick;}
    if(c.x==0){predicted[inlet_index(c)].x=advect(c-ex,0u,ex).x+kick;}
  }
  if(RECT_TRANSPORT_CHECK){
    let number=max(u.y,max(v.y,vz.y));
    let valid=u.y<=3.402823e38 && v.y<=3.402823e38 && vz.y<=3.402823e38;
    atomicMax(&checks[1],bitcast<u32>(select(3.402823e38,number,valid)));
  }
  predicted[idx(c)]=vec4f(u.x,v.x,vz.x,0.);
}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn rhs(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);let f=predicted[idx(c)];
  var inlet=predicted[idx(c-ex)].x;
  if(c.x==0){
    inlet=inlet_x(c);
    if(PRESSURE_PORTS){inlet=predicted[inlet_index(c)].x;}
  }
  let bottom=select(predicted[idx(c-ey)].y,0.,c.y==0);
  let side=select(predicted[idx(c-ez)].z,0.,SEALED_SPAN && c.z==0);
  if(RECT){
    let h=widths(c);
    let incoming=vec3f(inlet,bottom,side);
    var delta=f.xyz-incoming;
    if(CUT_CELLS){
      delta=f.xyz*cut_data(c).xyz-incoming*vec3f(open_fraction(c-ex,0u),open_fraction(c-ey,1u),open_fraction(c-ez,2u));
    }
    divergence[idx(c)]=dot(delta,face_areas(h))/(dx*dt);
    return;
  }
  divergence[idx(c)]=(f.x-inlet+f.y-bottom+f.z-side)*dx/dt;
}
fn pressure_coefficient(c:vec3i,dir:vec3i)->f32{
  let n=c+dir;
  if(PRESSURE_PORTS && (n.x<0||n.x==N.x)){return 2.;}
  if(n.x<0||n.y<0||n.y>=N.y||outside_span(n)||solid(n)){return 0.;}
  if(!RECT){return 1.;}
  let area=dot(face_areas(widths(c)),abs(vec3f(dir)));
  let aperture=positive_open(select(c,n,any(dir<vec3i(0))),abs(dir));
  return aperture*area/(dx*centre_distance(c,dir));
}
fn stencil(c:vec3i)->vec2f{
  let dirs=array<vec3i,6>(ex,-ex,ey,-ey,ez,-ez);
  var sum=0.;var diag=0.;
  for(var d=0u;d<select(4u,6u,DEPTH>1);d++){
    let n=c+dirs[d];
    let coefficient=pressure_coefficient(c,dirs[d]);
    diag+=coefficient;
    if(coefficient>0. && n.x>=0 && n.x<N.x){sum+=coefficient*pressure[idx(n)];}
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
  if(CUT_CELLS){
    let delta=v.xyz*cut_data(c).xyz-incoming*vec3f(open_fraction(c-ex,0u),open_fraction(c-ey,1u),open_fraction(c-ez,2u));
    return dot(delta,vec3f(dx)/widths(c))/flow_fraction(c);
  }
  if(RECT){return dot(v.xyz-incoming,vec3f(dx)/widths(c));}
  if(REFINE){let delta=v.xyz-incoming;return delta.x+delta.y+delta.z;}
  return v.x-incoming.x+v.y-incoming.y+v.z-incoming.z;
}
// Iterative refinement starts from the already projected faces. A small
// incremental pressure can resolve residuals lost when updating a large total.
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn refine_rhs(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);let i=idx(c);
  divergence[i]=0.;
  if(!solid(c)){divergence[i]=net_velocity(c)*dx/dt;}
  if(RECT){let h=widths(c);divergence[i]*=h.x*h.y*h.z*flow_fraction(c)/(dx*dx*dx);}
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
  if(!RECT && (PRESSURE_PORTS || QUADRATIC_WALL || PULSED || IMMERSED)){
    let v=abs(velocity[i]);
    var ux=max(v.x,v.w);
    if(!PRESSURE_PORTS && c.x==0){ux=max(ux,abs(inlet_x(c)));}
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
// Each tangential MAC face covers half of the primal wall panel. At an edge
// a half panel drains v to a blocked neighbour, equivalent to half of 2*v.
fn panel_gradient(c:vec3i,e:vec3i,u:f32,k:u32,a:vec3i)->f32{
  if(!QUADRATIC_WALL){return 2.*u;}
  var shear=0.;
  for(var i=0;i<2;i++){
    let b=c-i*a;
    if(blocked(b,a)){continue;}
    let v=face(b,k);
    if(solid(b+e) && solid(b+a+e)){shear+=.5*wall_gradient(v,b,k,a,e);}
    else if(RECT){
      let axis=abs(vec3f(e));
      let dual=.5*(widths(b)[k]+widths(b+a)[k]);
      shear+=v*(dual/widths(c)[k])*dot(widths(c),axis)/centre_distance(b,e);
    }else{shear+=v;}
  }
  return shear;
}
// Integrate outlet-relative fluid traction on the solid in x and y per unit
// span. Only faces adjoining fluid contribute, so ground-contact faces are absent.
fn surface_force(c:vec3i,u:vec2f)->vec2f{
  if(IMMERSED || solid(c)){return vec2f(0.);}
  var f=vec2f(0.);
  let q=physical_q(c);
  if(CUT_CELLS){
    return rho*(q*cut_boundary(c)+cut_wall_traction(c,centered_velocity(c))).xy*f32(N.z)/SPAN;
  }
  if(RECT){
    let h=widths(c);
    if(solid(c+ex)){f.x+=q*h.y*h.z;}
    if(solid(c-ex)){f.x-=q*h.y*h.z;}
    if(solid(c+ey)){f.y+=q*h.x*h.z;}
    if(solid(c-ey)){f.y-=q*h.x*h.z;}
    for(var side=-1;side<=1;side+=2){
      if(EQUILIBRIUM_WALL && !EQUILIBRIUM_FLOOR_ONLY){
        if(solid(c+side*ey)){f.x+=equilibrium_wall_panel_traction(c,0u,ex,1u,side*ey)*h.x*h.z;}
        if(solid(c+side*ex)){f.y+=equilibrium_wall_panel_traction(c,1u,ey,0u,side*ex)*h.y*h.z;}
        if(solid(c+side*ez)){
          f+=vec2f(equilibrium_wall_panel_traction(c,0u,ex,2u,side*ez),
              equilibrium_wall_panel_traction(c,1u,ey,2u,side*ez))*h.x*h.y;
        }
        continue;
      }
      if(!QUADRATIC_WALL){
        if(solid(c+side*ey)){f.x+=2.*nu*u.x*h.x*h.z/h.y;}
        if(solid(c+side*ex)){f.y+=2.*nu*u.y*h.y*h.z/h.x;}
        if(solid(c+side*ez)){f+=2.*nu*u*h.x*h.y/h.z;}
        continue;
      }
      if(solid(c+side*ey)){f.x+=nu*panel_gradient(c,side*ey,u.x,0u,ex)*h.x*h.z/h.y;}
      if(solid(c+side*ex)){f.y+=nu*panel_gradient(c,side*ex,u.y,1u,ey)*h.y*h.z/h.x;}
      if(solid(c+side*ez)){
        f+=nu*vec2f(panel_gradient(c,side*ez,u.x,0u,ex),panel_gradient(c,side*ez,u.y,1u,ey))*h.x*h.y/h.z;
      }
    }
    return rho*f*f32(N.z)/SPAN;
  }
  if(solid(c+ex)){f.x+=q*dx;}
  if(solid(c-ex)){f.x-=q*dx;}
  if(solid(c+ey)){f.y+=q*dx;f.x+=nu*panel_gradient(c,ey,u.x,0u,ex);}
  if(solid(c-ey)){f.y-=q*dx;f.x+=nu*panel_gradient(c,-ey,u.x,0u,ex);}
  if(solid(c+ex)){f.y+=nu*panel_gradient(c,ex,u.y,1u,ey);}
  if(solid(c-ex)){f.y+=nu*panel_gradient(c,-ex,u.y,1u,ey);}
  if(VOLUMETRIC){
    if(solid(c+ez)){f+=nu*vec2f(panel_gradient(c,ez,u.x,0u,ex),panel_gradient(c,ez,u.y,1u,ey));}
    if(solid(c-ez)){f+=nu*vec2f(panel_gradient(c,-ez,u.x,0u,ex),panel_gradient(c,-ez,u.y,1u,ey));}
  }
  return rho*f;
}
fn lift_offset()->u32{return 3u+PLANE_CELLS*select(1u,2u,VOLUMETRIC);}
const LIFT_TILES = PLANE_CELLS / 32u;
var<workgroup> lift_tile:array<f32,32>;
@compute @workgroup_size(8,4)
fn slice_field(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32,
  @builtin(workgroup_id) tile_id:vec3u){
  let xy=vec2i(id.xy);let i=id.x+GRID_X*id.y;
  let c=vec3i(xy,i32(settings.layer));
  let v=centered_velocity(c);
  let force=surface_force(c,v.xy);
  var lift=force.y;
  pixels[i]=vec4f(physical_q(c)*rho+p_out,length(v),force.x,select(0.,1.,body_mask(c)));
  if(VOLUMETRIC){
    var column=vec4f(0.,3.402823e38,-3.402823e38,0.);
    lift=0.;
    for(var z=0;z<N.z;z++){
      let voxel=vec3i(xy,z);
      if(body_mask(voxel)){continue;}
      let u=centered_velocity(voxel);
      let p=physical_q(voxel)*rho+p_out;
      let f=surface_force(voxel,u.xy)/f32(N.z);
      column.x+=f.x;lift+=f.y;
      column.y=min(column.y,p);column.z=max(column.z,p);column.w=max(column.w,length(u));
    }
    pixels[PLANE_CELLS+3u+i]=column;
  }
  lift_tile[lane]=lift;
  workgroupBarrier();
  if(lane==0u){
    var sum=0.;
    for(var k=0u;k<32u;k++){sum+=lift_tile[k];}
    pixels[lift_offset()+tile_id.x+tile_id.y*(GRID_X/8u)]=vec4f(sum,0.,0.,0.);
  }
}

// Restrict the fine Poisson residual to span-averaged 8 x 8 blocks.
@group(0) @binding(7) var<storage,read_write> coarse:array<f32>;
@group(0) @binding(8) var<storage,read> weights:array<f32>;
var<workgroup> tile:array<f32,64>;
var<workgroup> axial:array<vec2f,64>;
// The pressure increment is constant across each section, so only the axial
// pressure gradient enters the section-integrated balance. Transverse errors
// are handled by the regular red-black sweeps and checked cell by cell.
@compute @workgroup_size(64)
fn axial_flux_error(@builtin(workgroup_id) section:vec3u,@builtin(local_invocation_index) lane:u32){
  var total=vec2f(0.);
  for(var row=lane;row<u32(N.y*N.z);row+=64u){
    let c=vec3i(i32(section.x),i32(row)%N.y,i32(row)/N.y);
    if(!blocked(c,ex)){
      let h=widths(c);
      let area=h.y*h.z*open_fraction(c,0u);
      total+=area*vec2f(corrected(c,ex,predicted[idx(c)].x),1.);
    }
  }
  axial[lane]=total;
  workgroupBarrier();
  if(lane==0u){
    for(var i=1u;i<64u;i++){total+=axial[i];}
    let inlet_area=weights[3600u+GRID_X+GRID_Y+u32(N.z)+u32(N.y*N.z)];
    let distance=centre_distance(vec3i(i32(section.x),0,0),ex);
    coarse[section.x]=(total.x-settings.inlet*inlet_area)*distance/(dt*total.y);
  }
}
@compute @workgroup_size(1)
fn axial_integrate(){
  var correction=0.;
  for(var i=N.x-1;i>=0;i--){
    correction-=coarse[u32(i)];
    coarse[u32(i)]=correction;
  }
}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn axial_correct(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);
  if(!solid(c)){pressure[idx(c)]+=coarse[id.x];}
}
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
var<workgroup> sections:array<vec4f,64>;
var<workgroup> duct_ports:array<vec4f,64>;
@compute @workgroup_size(64)
fn summarize(@builtin(local_invocation_index) lane:u32){
  var v=vec4f(0.,3.402823e38,-3.402823e38,0.);
  for(var i=lane;i<PLANE_CELLS;i+=64u){
    if(VOLUMETRIC){
      let col=pixels[PLANE_CELLS+3u+i];
      v=vec4f(v.x+col.x,min(v.y,col.y),max(v.z,col.z),max(v.w,col.w));
    }else{
      let p=pixels[i];
      if(p.w<0.5){v=vec4f(v.x+p.z,min(v.y,p.x),max(v.z,p.x),max(v.w,p.y));}
    }
  }
  var section=vec3f(0.);
  var ports=vec4f(0.);
  for(var row=lane;row<u32(N.y*N.z);row+=64u){
    let y=i32(row)%N.y;let z=i32(row)/N.y;
    let left=vec3i(0,y,z);let right=vec3i(N.x-1,y,z);
    if(RECT){
      let h=widths(left);let area=h.y*h.z*f32(N.z)/SPAN;
      if(AXIAL_DUCT){
        let wet=vec2f(select(0.,area,!solid(left))*open_fraction(left-ex,0u),
            select(0.,area,!solid(right))*open_fraction(right,0u));
        ports+=vec4f(wet*vec2f(physical_q(left),physical_q(right)),wet);
        section+=vec3f(0.,wet.x*left_normal(left),wet.y*velocity[idx(right)].x);
      }else{
        section+=area*vec3f((physical_q(left)-physical_q(right))*rho/HEIGHT,left_normal(left),velocity[idx(right)].x);
      }
      continue;
    }
    section+=vec3f((physical_q(left)-physical_q(right))*rho/f32(N.y),left_normal(left)*dx,velocity[idx(right)].x*dx);
  }
  var lift=0.;
  for(var i=lane;i<LIFT_TILES;i+=64u){lift+=pixels[lift_offset()+i].x;}
  sections[lane]=vec4f(section/f32(N.z),lift);
  if(AXIAL_DUCT){duct_ports[lane]=ports;}
  aggregates[lane]=v;workgroupBarrier();
  if(lane==0u){
    var a=aggregates[0];
    for(var i=1u;i<64u;i++){let b=aggregates[i];a=vec4f(a.x+b.x,min(a.y,b.y),max(a.z,b.z),max(a.w,b.w));}
    var section_sum=sections[0];
    for(var i=1u;i<64u;i++){section_sum+=sections[i];}
    if(AXIAL_DUCT){
      var port=duct_ports[0];
      for(var i=1u;i<64u;i++){port+=duct_ports[i];}
      section_sum.x=rho*(port.x/port.z-port.y/port.w);
    }
    if(IMMERSED){
      let reaction=pixels[lift_offset()+LIFT_TILES];
      a.x=reaction.x;section_sum.w=reaction.y;
    }
    pixels[PLANE_CELLS]=a;
    var transport=0.;
    if(RECT_TRANSPORT_CHECK){
      transport=bitcast<f32>(atomicLoad(&checks[1]));
    }else if(PRESSURE_PORTS || QUADRATIC_WALL || PULSED || IMMERSED){
      let speed=bitcast<f32>(atomicLoad(&checks[1]))+bitcast<f32>(atomicLoad(&checks[2]))+bitcast<f32>(atomicLoad(&checks[3]));
      transport=dt/dx*(speed+DIFFUSION_FACTOR*nu/dx);
    }
    pixels[PLANE_CELLS+1u]=vec4f(section_sum.xyz,transport);
    pixels[PLANE_CELLS+2u]=vec4f(section_sum.w,0.,0.,0.);
  }
}
