// k-omega SST turbulence transport on the cell-centred dual mesh. Momentum
// receives the resulting positive eddy viscosity through the existing SGS
// face-stress operator.
const GRID_X = NX;
const GRID_Y = NY;
const N = vec3i(i32(GRID_X), i32(GRID_Y), DEPTH);
const SGS_OFFSET = GRID_X * GRID_Y * u32(DEPTH);
const SST_BLEND_OFFSET = 2u * SGS_OFFSET;
const ex = vec3i(1, 0, 0);
const ey = vec3i(0, 1, 0);
const ez = vec3i(0, 0, 1);
const BETA_STAR = 0.09;
const A1 = 0.31;
const BETA1 = 0.075;
const BETA2 = 0.0828;
const SIGMA_K1 = 0.85;
const SIGMA_K2 = 1.0;
const SIGMA_W1 = 0.5;
const SIGMA_W2 = 0.856;
const ALPHA1 = 0.55555556;
const ALPHA2 = 0.44;
const K_FLOOR = 1e-10;
const OMEGA_FLOOR = 1e-5;

struct Params {
  inlet_bits: u32,
  layer: u32,
  obstacle: u32,
  accelerated: u32,
}

@group(0) @binding(0) var<storage,read> k_old: array<f32>;
@group(0) @binding(1) var<storage,read> omega_old: array<f32>;
@group(0) @binding(2) var<storage,read_write> k_new: array<f32>;
@group(0) @binding(3) var<storage,read_write> omega_new: array<f32>;
@group(0) @binding(4) var<storage,read> velocity: array<vec4f>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<uniform> solid_bits: array<vec4u,MASK_VECS>;
@group(0) @binding(7) var<storage,read> weights: array<f32>;
@group(0) @binding(8) var<storage,read_write> divergence: array<f32>;

fn span_index(z:i32)->i32 {
  if(SEALED_SPAN){return clamp(z,0,N.z-1);}
  return (z+2*N.z)%N.z;
}
fn outside_span(c:vec3i)->bool {
  return SEALED_SPAN && (c.z<0 || c.z>=N.z);
}
fn idx(c:vec3i)->u32 {
  let q=clamp(c,vec3i(0),N-1);
  return u32(q.x+N.x*(q.y+N.y*span_index(c.z)));
}
fn widths(c:vec3i)->vec3f {
  return vec3f(weights[3600u+u32(clamp(c.x,0,i32(GRID_X)-1))],
    weights[3600u+GRID_X+u32(clamp(c.y,0,i32(GRID_Y)-1))],
    weights[3600u+GRID_X+GRID_Y+u32(span_index(c.z))]);
}
fn centre_distance(c:vec3i,e:vec3i)->f32 {
  return dot(.5*(widths(c)+widths(c+e)),abs(vec3f(e)));
}
fn solid(c:vec3i)->bool {
  if(params.obstacle==0u || c.x<0 || c.x>=N.x || c.y<0 || c.y>=N.y || outside_span(c)) {
    return false;
  }
  let i=u32(c.y*N.x+c.x)+u32(span_index(c.z))*u32(N.y*N.x);
  let word=i>>5u;
  return ((solid_bits[word>>2u][word&3u]>>(i&31u))&1u)!=0u;
}
fn fluid_cell(c:vec3i)->bool {
  return c.x>=0 && c.x<N.x && c.y>=0 && c.y<N.y
      && !outside_span(c) && !solid(c);
}
fn face(c:vec3i,k:u32)->f32 {
  if(c.x<0){
    if(k==0u){return bitcast<f32>(params.inlet_bits);}
    return 0.;
  }
  if(k==1u && c.y<0){return 0.;}
  if(k==2u && outside_span(c)){return 0.;}
  return velocity[idx(c)][k];
}
fn cell_velocity(c:vec3i,k:u32)->f32 {
  let a=select(select(ez,ey,k==1u),ex,k==0u);
  return .5*(face(c,k)+face(c-a,k));
}
fn value(c:vec3i, field:u32)->f32 {
  if(!fluid_cell(c)){return 0.;}
  return select(k_old[idx(c)],omega_old[idx(c)],field==1u);
}
fn gradient(c:vec3i,e:vec3i,field:u32)->f32 {
  let high=c+e;
  let low=c-e;
  if(fluid_cell(high) && fluid_cell(low)){
    return (value(high,field)-value(low,field))
         /(centre_distance(low,e)+centre_distance(c,e));
  }
  if(fluid_cell(high)){
    return (value(high,field)-value(c,field))/centre_distance(c,e);
  }
  if(fluid_cell(low)){
    return (value(c,field)-value(low,field))/centre_distance(low,e);
  }
  return 0.;
}
fn velocity_gradient(c:vec3i,k:u32,e:vec3i)->f32 {
  let high=c+e;
  let low=c-e;
  if(fluid_cell(high) && fluid_cell(low)){
    return (cell_velocity(high,k)-cell_velocity(low,k))
         /(centre_distance(low,e)+centre_distance(c,e));
  }
  if(fluid_cell(high)){
    return (cell_velocity(high,k)-cell_velocity(c,k))/centre_distance(c,e);
  }
  if(fluid_cell(low)){
    return (cell_velocity(c,k)-cell_velocity(low,k))/centre_distance(low,e);
  }
  return 0.;
}
fn strain_magnitude(c:vec3i)->f32 {
  let normal=vec3f(velocity_gradient(c,0u,ex),
                   velocity_gradient(c,1u,ey),
                   velocity_gradient(c,2u,ez));
  let shear=vec3f(
    velocity_gradient(c,0u,ey)+velocity_gradient(c,1u,ex),
    velocity_gradient(c,0u,ez)+velocity_gradient(c,2u,ex),
    velocity_gradient(c,1u,ez)+velocity_gradient(c,2u,ey));
  let trace=(normal.x+normal.y+normal.z)/3.;
  let dev=normal-vec3f(trace);
  return sqrt(2.*(dot(dev,dev)+.5*dot(shear,shear)));
}

fn wall_candidate(c:vec3i,e:vec3i)->bool {
  let n=c+e;
  if(solid(n)){return true;}
  if(e.y<0 && c.y==0 && BOTTOM_NO_SLIP){return true;}
  if(e.y>0 && c.y==N.y-1 && TOP_NO_SLIP){return true;}
  if(SIDE_NO_SLIP && ((e.z<0 && c.z==0) || (e.z>0 && c.z==N.z-1))){return true;}
  return false;
}
fn wall_distance(c:vec3i)->f32 {
  var best=1e6;
  let dirs=array<vec3i,6>(ex,-ex,ey,-ey,ez,-ez);
  for(var q=0u;q<6u;q+=1u){
    let dir=dirs[q];
    var previous=c;
    var distance=0.;
    for(var step=0u;step<16u;step+=1u){
      let next=previous+dir;
      if(wall_candidate(previous,dir)){
        let axis=select(select(2u,1u,dir.y!=0),0u,dir.x!=0);
        best=min(best,distance+.5*widths(previous)[axis]);
        break;
      }
      if(!fluid_cell(next)){
        if(solid(next)){
          let axis=select(select(2u,1u,dir.y!=0),0u,dir.x!=0);
          best=min(best,distance+.5*widths(previous)[axis]);
        }
        break;
      }
      distance+=centre_distance(previous,dir);
      previous=next;
    }
  }
  return max(best,.5*min(widths(c).x,min(widths(c).y,widths(c).z)));
}
fn sst_arguments(c:vec3i)->vec4f {
  let d=wall_distance(c);
  let k=max(k_old[idx(c)],K_FLOOR);
  let omega=max(omega_old[idx(c)],OMEGA_FLOOR);
  let arg2=max(2.*sqrt(k)/(BETA_STAR*omega*d),500.*NU/(d*d*omega));
  let f2=pow(tanh(arg2),2.);
  let grad_k=vec3f(gradient(c,ex,0u),gradient(c,ey,0u),gradient(c,ez,0u));
  let grad_w=vec3f(gradient(c,ex,1u),gradient(c,ey,1u),gradient(c,ez,1u));
  let cross=max(2.*SIGMA_W2*dot(grad_k,grad_w)/omega,1e-12);
  let arg1=min(max(sqrt(k)/(BETA_STAR*omega*d),500.*NU/(d*d*omega)),
               4.*SIGMA_W2*k/(cross*d*d));
  let f1=pow(tanh(arg1),4.);
  return vec4f(k,omega,f1,f2);
}
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn prepare_viscosity(@builtin(global_invocation_id) id:vec3u) {
  let c=vec3i(id);
  let i=idx(c);
  if(!fluid_cell(c)){
    divergence[SGS_OFFSET+i]=0.;
    divergence[SST_BLEND_OFFSET+i]=0.;
    return;
  }
  let a=sst_arguments(c);
  let strain=strain_magnitude(c);
  let h=widths(c);
  let minimum_width=min(h.x,min(h.y,h.z));
  let diffusion_limit=.1*minimum_width*minimum_width/DT;
  divergence[SGS_OFFSET+i]=min(A1*a.x/max(A1*a.y,strain*a.w),diffusion_limit);
  divergence[SST_BLEND_OFFSET+i]=a.z;
}

fn upwind(c:vec3i, field:u32, d:u32, h:f32)->f32 {
  let e=select(select(ez,ey,d==1u),ex,d==0u);
  let high=face(c,d);
  let low=face(c-e,d);
  let phi=value(c,field);
  let phi_high=select(value(c+e,field),phi,high>=0.);
  let phi_low=select(phi,value(c-e,field),low>=0.);
  return (high*phi_high-low*phi_low)/h;
}
fn scalar_diffusivity(c:vec3i, field:u32)->f32 {
  let i=idx(c);
  let blend=divergence[SST_BLEND_OFFSET+i];
  let sigma=select(mix(SIGMA_K2,SIGMA_K1,blend),mix(SIGMA_W2,SIGMA_W1,blend),field==1u);
  return NU+sigma*divergence[SGS_OFFSET+i];
}

fn shared_diffusive_flux(h:f32, other_h:f32, diffusivity:f32, other_diffusivity:f32, jump:f32)->f32 {
  let resistance=.5*(h/diffusivity+other_h/other_diffusivity);
  return jump/resistance;
}

fn diffusion(c:vec3i, field:u32, h:vec3f)->f32 {
  var result=0.;
  let diffusivity=scalar_diffusivity(c,field);
  let phi=value(c,field);
  let dirs=array<vec3i,6>(ex,-ex,ey,-ey,ez,-ez);
  for(var q=0u;q<6u;q+=1u){
    let dir=dirs[q];
    let n=c+dir;
    let axis=select(select(2u,1u,dir.y!=0),0u,dir.x!=0);
    if(fluid_cell(n)){
      // One resistance across the shared face, in either traversal direction.
      result+=shared_diffusive_flux(h[axis],widths(n)[axis],diffusivity,
                                   scalar_diffusivity(n,field),value(n,field)-phi)/h[axis];
    } else if(wall_candidate(c,dir)){
      let distance=.5*widths(c)[axis];
      let wall_value=select(0.,60.*NU/(BETA1*distance*distance),field==1u);
      result+=diffusivity*(wall_value-phi)/(distance*h[axis]);
    }
  }
  return result;
}

@compute @workgroup_size(8,4,WORKGROUP_Z)
fn trial(@builtin(global_invocation_id) id:vec3u) {
  let c=vec3i(id);
  let i=idx(c);
  if(!fluid_cell(c)){
    k_new[i]=0.;
    omega_new[i]=0.;
    return;
  }
  if(c.x==0){
    k_new[i]=K_IN;
    omega_new[i]=OMEGA_IN;
    return;
  }
  let a=vec3f(max(k_old[i],K_FLOOR),max(omega_old[i],OMEGA_FLOOR),divergence[SST_BLEND_OFFSET+i]);
  let strain=strain_magnitude(c);
  let production=a.x*strain*strain;
  let limited=min(production,10.*BETA_STAR*a.x*a.y);
  let h=widths(c);
  let beta=mix(BETA2,BETA1,a.z);
  let alpha=mix(ALPHA2,ALPHA1,a.z);
  let omega_production=select(0.,alpha*limited/a.x,a.x>K_FLOOR);
  let k_transport=-upwind(c,0u,0u,h.x)-upwind(c,0u,1u,h.y)-upwind(c,0u,2u,h.z)
                 +diffusion(c,0u,h);
  let omega_transport=-upwind(c,1u,0u,h.x)-upwind(c,1u,1u,h.y)-upwind(c,1u,2u,h.z)
                     +diffusion(c,1u,h);
  let grad_k=vec3f(gradient(c,ex,0u),gradient(c,ey,0u),gradient(c,ez,0u));
  let grad_w=vec3f(gradient(c,ex,1u),gradient(c,ey,1u),gradient(c,ez,1u));
  let cross_raw=2.*(1.-a.z)*SIGMA_W2*dot(grad_k,grad_w)/max(a.y,OMEGA_FLOOR);
  let cross_limit=10.*beta*a.y*a.y;
  let cross=clamp(cross_raw,-cross_limit,cross_limit);
  let k_value=(a.x+DT*(limited+k_transport))
             /(1.+DT*BETA_STAR*a.y);
  let w_value=(a.y+DT*(omega_production+omega_transport+cross))
             /(1.+DT*beta*a.y);
  k_new[i]=clamp(k_value,K_FLOOR,max(1.,100.*K_IN));
  omega_new[i]=clamp(w_value,OMEGA_FLOOR,max(1e4,1000.*OMEGA_IN));
}
