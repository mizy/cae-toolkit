// State is relative sensible temperature, or relative specific enthalpy/cp in PCM cells.
@group(0) @binding(0) var<storage,read> old_theta:array<f32>;
@group(0) @binding(1) var<storage,read_write> candidate:array<f32>;
@group(0) @binding(2) var<storage,read> faces:array<vec4f>;
struct FlowParameters { inlet:f32, layer:u32, obstacle:u32, pad:u32 }
@group(0) @binding(3) var<uniform> flow:FlowParameters;
@group(0) @binding(4) var<uniform> solid_bits:array<vec4u,MASK_VECS>;
@group(0) @binding(5) var<storage,read_write> slice_k:array<f32>;
struct Stats {
  // Minimum/maximum Kelvin, maximum explicit transport number, invalid update.
  bounds:vec4f,
  // Generated, conducted inward, advected outward, stored; all W/m.
  heat:vec4f,
  // Positive outlet flux times theta, positive outlet flux, area-sum theta, area count.
  outlet:vec4f,
  // Solid-to-fluid conduction and actual storage in the solid.
  solid_heat:vec4f
}
@group(0) @binding(6) var<storage,read_write> partial:array<Stats>;
@group(0) @binding(7) var<storage,read_write> result:array<f32>;
const nx=96;const ny=40;
const axes=array<vec3i,3>(vec3i(1,0,0),vec3i(0,1,0),vec3i(0,0,1));
fn index(c:vec3i)->u32 {return u32(c.x+nx*(c.y+ny*((c.z+DEPTH)%DEPTH)));}
fn solid_at(c:vec3i)->bool{
  let i=select(u32(c.x+nx*c.y),index(c),VOLUMETRIC);
  let w=i/32u;return ((solid_bits[w/4u][w%4u]>>(i%32u))&1u)!=0u;
}
// Relative enthalpy/cp is continuous across melting and freezing. At a
// single melting temperature, fraction can evolve while temperature is fixed.
fn liquid_fraction(h:f32)->f32{
  return clamp((h-(TS-LATENT_EQ*F0))/(INTERVAL+LATENT_EQ),0.,1.);
}
fn temperature(h:f32,material:bool)->f32{
  if(!PCM||!material){return h;}
  let hs=TS-LATENT_EQ*F0;
  if(h<=hs){return h+LATENT_EQ*F0;}
  if(h>=hs+INTERVAL+LATENT_EQ){return h-LATENT_EQ*(1.-F0);}
  return TS+INTERVAL*liquid_fraction(h);
}
fn write_slice(pixel:u32,h:f32,material:bool){
  slice_k[pixel]=T0+temperature(h,material);
  if(PCM){slice_k[3840u+pixel]=select(-1.,liquid_fraction(h),material);}
}
fn inlet(y:i32)->f32{
  let h=(f32(y)+0.5)/f32(ny);
  return select(flow.inlet,6.*flow.inlet*h*(1.-h),PARABOLIC);
}
struct HeatFace {
  neighbor:f32, conductance:f32, normal_speed:f32, outside:bool, fluid_side_contact:bool
}
fn heat_face(c:vec3i,a:u32,sign:i32,solid:bool,q:f32,k:f32)->HeatFace{
  let n=c+axes[a]*sign;
  if(n.x<0){
    let speed=select(-inlet(c.y),-faces[index(c)].w,PRESSURE_PORTS);
    return HeatFace(TIN,2.*k/(DX*DX),speed,true,false);
  }
  if(n.x==nx){return HeatFace(TIN,0.,faces[index(c)].x,true,false);}
  if(n.y<0||n.y==ny){
    let fixed=select(LOWER_FIXED,UPPER_FIXED,n.y==ny);
    let wall=select(TLOW,THIGH,n.y==ny);
    return HeatFace(select(q,wall,fixed),select(0.,2.*k/(DX*DX),fixed),0.,true,false);
  }
  let other_solid=solid_at(n);
  let neighbor=temperature(old_theta[index(n)],other_solid);
  var speed=0.;
  if(!solid&&!other_solid){
    if(sign>0){speed=faces[index(c)][a];}else{speed=-faces[index(n)][a];}
  }
  return HeatFace(neighbor,select(k,K_INTERFACE,solid!=other_solid)/(DX*DX),speed,false,!solid&&other_solid);
}

@group(0) @binding(8) var<storage,read_write> reconstruction:array<vec4f>;
// @entry Limited slopes and unsplit half-time prediction on fluid cells.
@compute @workgroup_size(8,4)
fn reconstruct(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);let i=index(c);
  if(solid_at(c)){reconstruction[i]=vec4f(0.);return;}
  let q=old_theta[i];
  var slope=vec3f(0.);var velocity=vec3f(0.);
  var plus_out=vec3f(0.);var minus_out=vec3f(0.);
  var low=q;var high=q;var number=0.;
  for(var a=0u;a<select(2u,3u,DEPTH>1);a++){
    let l=heat_face(c,a,-1,false,q,KF);let r=heat_face(c,a,1,false,q,KF);
    let lc=max(0.,l.normal_speed)*DT/DX;let rc=max(0.,r.normal_speed)*DT/DX;
    number+=lc+rc+(l.conductance+r.conductance)*DT/CF;
    let lf=!l.outside&&!l.fluid_side_contact;let rf=!r.outside&&!r.fluid_side_contact;
    if(lf){minus_out[a]=lc;low=min(low,l.neighbor);high=max(high,l.neighbor);}
    if(rf){plus_out[a]=rc;low=min(low,r.neighbor);high=max(high,r.neighbor);}
    if(lf&&rf){
      let dl=q-l.neighbor;let dr=r.neighbor-q;
      if(sign(dl)==sign(dr)){
        let one_sided=min(abs(dl),abs(dr));
        let magnitude=select(one_sided,min(2.*one_sided,abs(.5*(dl+dr))),MC_LIMITER);
        slope[a]=sign(dl)*magnitude;
      }
    }
    velocity[a]=0.5*(r.normal_speed-l.normal_speed);
  }
  let bias=-0.5*DT/DX*dot(velocity,slope);
  let plus=0.5*slope+vec3f(bias);let minus=-0.5*slope+vec3f(bias);
  let top=max(plus,minus);let bottom=min(plus,minus);
  let max_delta=max(max(top.x,top.y),top.z);let min_delta=min(min(bottom.x,bottom.y),bottom.z);
  var factor=1.;
  if(max_delta>0.){factor=min(factor,(high-q)/max_delta);}
  if(min_delta<0.){factor=min(factor,(q-low)/(-min_delta));}
  // Bound the residual donor content after all outgoing fluxes and diffusion.
  let correction=dot(plus_out,plus)+dot(minus_out,minus);
  let remaining=max(0.,1.-number);
  if(correction>0.){factor=min(factor,remaining*(q-low)/correction);}
  if(correction<0.){factor=min(factor,remaining*(high-q)/(-correction));}
  reconstruction[i]=factor*vec4f(slope,bias);
}
fn merge(a:Stats,b:Stats)->Stats{
  return Stats(vec4f(min(a.bounds.x,b.bounds.x),max(a.bounds.y,b.bounds.y),max(a.bounds.z,b.bounds.z),max(a.bounds.w,b.bounds.w)),a.heat+b.heat,a.outlet+b.outlet,a.solid_heat+b.solid_heat);
}
fn empty_stats()->Stats{return Stats(vec4f(3.402823e38,-3.402823e38,0,0),vec4f(0),vec4f(0),vec4f(0));}
var<workgroup> scratch:array<Stats,64>;
@compute @workgroup_size(8,4)
fn transport(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
  let c=vec3i(id);let i=index(c);let solid=solid_at(c);let old_h=old_theta[i];let q=temperature(old_h,solid);
  let capacity=select(CF,CS,solid);let k=select(KF,KS,solid);
  let source=select(0.,S,solid);
  var rate=source;var boundary_cond=0.;var boundary_adv=0.;var diagonal=0.;var interface_in=0.;
  var outlet=vec4f(0.);
  for(var a=0u;a<select(2u,3u,DEPTH>1);a++){
    for(var sign=-1;sign<=1;sign+=2){
      let e=axes[a];let n=c+e*sign;
      let f=heat_face(c,a,sign,solid,q,k);
      let neighbor=f.neighbor;let conductance=f.conductance;let normal_speed=f.normal_speed;
      let outside=f.outside;
      if(n.x==nx){let speed=max(normal_speed,0.);outlet=vec4f(speed*q,speed,q,1.);}
      let conductive=conductance*(neighbor-q);
      if(f.fluid_side_contact){interface_in+=conductive;}
      var face_temperature=select(neighbor,q,normal_speed>=0.);
      if(MUSCL&&!outside&&normal_speed!=0.){
        let outflow=normal_speed>0.;
        let r=reconstruction[select(index(n),i,outflow)];
        face_temperature+=r.w+0.5*f32(select(-sign,sign,outflow))*r[a];
      }
      let advective=CF*normal_speed*face_temperature/DX;
      rate+=conductive-advective;
      diagonal+=conductance+CF*max(normal_speed,0.)/DX;
      if(outside){
        boundary_cond+=conductive;boundary_adv+=advective;
      }
    }
  }
  let next_h=old_h+DT*rate/capacity;candidate[i]=next_h;
  let next=temperature(next_h,solid);
  let kelvin=T0+next;let number=DT*diagonal/capacity;
  // Comparisons reject NaN and infinity without fast-math isFinite assumptions.
  let valid=kelvin>0.&&kelvin<=3.402823e38&&number>=0.&&number<=3.402823e38;
  if(c.x==nx-1){outlet.x=outlet.y*next;outlet.z=next;}
  var invalid=select(1.,0.,valid);
  if(BUOYANT && !solid && BETA*(BASE_OFFSET+next)>=1.){invalid=2.;}
  let storage=(next_h-old_h)*capacity/DT;
  var fraction=0.;var latent_storage=0.;
  if(PCM&&solid){
    fraction=liquid_fraction(next_h)/PCM_COUNT;
    latent_storage=(liquid_fraction(next_h)-liquid_fraction(old_h))*CS*LATENT_EQ/DT;
  }
  let cell_area=DX*DX/f32(DEPTH);
  scratch[lane]=Stats(vec4f(kelvin,kelvin,number,invalid),
      vec4f(source,boundary_cond,boundary_adv,storage)*cell_area,outlet,
      vec4f(interface_in*cell_area,select(0.,storage,solid)*cell_area,fraction,latent_storage*cell_area));
  if(id.z==select(0u,flow.layer,DEPTH>1)){write_slice(id.x+96u*id.y,next_h,solid);}
  workgroupBarrier();
  for(var stride=16u;stride>0u;stride/=2u){
    if(lane<stride){scratch[lane]=merge(scratch[lane],scratch[lane+stride]);}
    workgroupBarrier();
  }
  if(lane==0u){partial[group.x+12u*(group.y+10u*group.z)]=scratch[0];}
}
@compute @workgroup_size(64)
fn summarize_heat(@builtin(local_invocation_index) lane:u32){
  var accum=empty_stats();
  for(var i=lane;i<u32(120*DEPTH);i+=64u){accum=merge(accum,partial[i]);}
  scratch[lane]=accum;workgroupBarrier();
  for(var stride=32u;stride>0u;stride/=2u){
    if(lane<stride){scratch[lane]=merge(scratch[lane],scratch[lane+stride]);}
    workgroupBarrier();
  }
  if(lane==0u){
    let s=scratch[0];let e=s.heat;let o=s.outlet;
    result[0]=s.bounds.x;result[1]=s.bounds.y;
    var tout=o.z/max(o.w,1.);if(o.y>0.){tout=o.x/o.y;}
    result[2]=T0+tout;
    result[3]=e.x;result[4]=e.y;result[5]=e.z;result[6]=e.w;
    result[7]=e.w-e.x-e.y+e.z;
    result[8]=s.solid_heat.x;result[9]=s.solid_heat.y;
    result[10]=clamp(s.solid_heat.z,0.,1.);result[11]=s.solid_heat.w;
    result[12]=select(s.bounds.z,-s.bounds.w,s.bounds.w>0.);
  }
}
// Display an accepted field, including time zero or after a paused slice change.
@compute @workgroup_size(8,4)
fn display_heat(@builtin(global_invocation_id) id:vec3u){
  let z=select(0u,flow.layer,DEPTH>1);let i=id.x+96u*id.y;
  write_slice(i,old_theta[i+3840u*z],solid_at(vec3i(i32(id.x),i32(id.y),i32(z))));
}

// The reference hydrostatic body force has already been subtracted. Only free
// MAC faces receive the departure force; inlet and solid normal fluxes are fixed.
@group(0) @binding(9) var<storage,read_write> predicted_velocity:array<vec4f>;
@compute @workgroup_size(8,4)
fn buoyant_predictor(@builtin(global_invocation_id) id:vec3u){
  let c=vec3i(id);
  if(solid_at(c)){return;}
  let i=index(c);var u=predicted_velocity[i];
  for(var a=0u;a<select(2u,3u,DEPTH>1);a++){
    let n=c+axes[a];if(n.y==ny){continue;}
    var theta=old_theta[i];
    if(n.x<nx){
      if(solid_at(n)){continue;}
      theta=0.5*(theta+old_theta[index(n)]);
    }
    u[a]-=DT*(BETA*(BASE_OFFSET+theta))*GRAVITY[a];
  }
  if(PRESSURE_PORTS && c.x==0){
    let j=u32(nx*ny*DEPTH)+id.y+u32(ny)*id.z;
    predicted_velocity[j].x-=DT*BETA*(BASE_OFFSET+temperature(old_theta[i],false))*GRAVITY.x;
  }
  predicted_velocity[i]=u;
}
