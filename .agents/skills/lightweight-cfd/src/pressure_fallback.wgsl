// The positive pressure operator sums face conductances times pressure
// differences. Forming these differences first avoids cancelling the two
// large terms of a stencil with an almost constant axial pressure mode.
const PCG_CELLS = u32(N.x*N.y*N.z);
const PCG_GROUPS = (PCG_CELLS+63u)/64u;
struct PressureWork {
  residual:f32, diagonal:f32, direction:f32, action:f32,
  lower_z:f32, inverse_pivot:f32, line_solution:f32,
}
@group(0) @binding(10) var<storage,read_write> pressure_work:array<PressureWork>;
@group(0) @binding(11) var<storage,read_write> pressure_sums:array<vec2f>;
@group(0) @binding(12) var<storage,read_write> section_work:array<vec2f>;
var<workgroup> pressure_tile:array<vec2f,64>;

fn pressure_cell(i:u32)->vec3i {
  let k=i32(i);
  return vec3i(k%N.x,(k/N.x)%N.y,k/(N.x*N.y));
}

fn pressure_vector(i:u32, search_direction:bool)->f32 {
  if(search_direction){return pressure_work[i].direction;}
  return pressure[i];
}

fn pressure_action(c:vec3i, centre:f32, search_direction:bool)->vec2f {
  let dirs=array<vec3i,6>(ex,-ex,ey,-ey,ez,-ez);
  var action=0.;
  var diagonal=0.;
  for(var k=0u;k<select(4u,6u,DEPTH>1);k++){
    let direction=dirs[k];
    let coefficient=pressure_coefficient(c,direction);
    if(coefficient==0.){continue;}
    let n=c+direction;
    var neighbor=0.;
    if(n.x>=0 && n.x<N.x){neighbor=pressure_vector(idx(n),search_direction);}
    action=fma(coefficient,centre-neighbor,action);
    diagonal+=coefficient;
  }
  return vec2f(action,diagonal);
}

fn pressure_reduce_tile(value:vec2f,lane:u32)->vec2f {
  pressure_tile[lane]=value;
  workgroupBarrier();
  for(var stride=32u;stride>0u;stride/=2u){
    if(lane<stride){pressure_tile[lane]+=pressure_tile[lane+stride];}
    workgroupBarrier();
  }
  return pressure_tile[0];
}

@compute @workgroup_size(64)
fn fallback_start(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  if(i>=PCG_CELLS){return;}
  let c=pressure_cell(i);
  if(solid(c)){
    pressure_work[i]=PressureWork(0.,0.,0.,0.,0.,0.,0.);
    return;
  }
  let row=pressure_action(c,pressure[i],false);
  pressure_work[i]=PressureWork(-divergence[i]-row.x,row.y,0.,0.,0.,0.,0.);
}

// The line block retains the full diagonal and exact spanwise couplings.
// The span ends are sealed or lie in solid cells for every user of this solver.
@compute @workgroup_size(64)
fn fallback_factor_lines(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=PLANE_CELLS){return;}
  var prior_inverse=0.;
  for(var z=0u;z<u32(N.z);z++){
    let i=id.x+z*PLANE_CELLS;
    let diagonal=pressure_work[i].diagonal;
    if(diagonal==0.){prior_inverse=0.;continue;}
    let lower=select(0.,pressure_coefficient(pressure_cell(i),-ez),prior_inverse>0.);
    let pivot=fma(-lower,lower*prior_inverse,diagonal);
    pressure_work[i].lower_z=lower*prior_inverse;
    prior_inverse=1./max(pivot,1e-6*diagonal);
    pressure_work[i].inverse_pivot=prior_inverse;
  }
}

@compute @workgroup_size(64)
fn fallback_solve_lines(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=PLANE_CELLS){return;}
  var prior=0.;
  for(var z=0u;z<u32(N.z);z++){
    let i=id.x+z*PLANE_CELLS;
    let work=pressure_work[i];
    prior=fma(work.lower_z,prior,work.residual);
    pressure_work[i].line_solution=prior*work.inverse_pivot;
  }
  var upper=0.;
  var following=0.;
  for(var z=N.z-1;z>=0;z--){
    let i=id.x+u32(z)*PLANE_CELLS;
    let work=pressure_work[i];
    following=fma(upper,following,work.line_solution);
    pressure_work[i].line_solution=following;
    upper=work.lower_z;
  }
}

// The Galerkin operator for a pressure constant on each cross-section is
// tridiagonal. Its axial entries are sums over the actual open faces. This
// correction is added to the spanwise line solve to precondition CG.
fn restrict_axial(x:u32,lane:u32,initialize:bool){
  var local=vec2f(0.);
  for(var yz=lane;yz<u32(N.y*N.z);yz+=64u){
    let c=vec3i(i32(x),i32(yz)%N.y,i32(yz)/N.y);
    local.x+=pressure_work[idx(c)].residual;
    if(initialize && !solid(c)){local.y+=pressure_coefficient(c,ex);}
  }
  let total=pressure_reduce_tile(local,lane);
  if(lane==0u){
    section_work[x].x=total.x;
    if(initialize){
      section_work[x].y=total.y;
      if(x==0u){pressure_sums[PCG_GROUPS]=vec2f(0.);}
    }
  }
}

@compute @workgroup_size(64)
fn fallback_section_init(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
  restrict_axial(group.x,lane,true);
}

@compute @workgroup_size(64)
fn fallback_section_residual(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
  restrict_axial(group.x,lane,false);
}

@compute @workgroup_size(1)
fn fallback_section_solve(){
  var flux=0.;
  for(var x=0u;x<GRID_X;x++){
    let cell=section_work[x];
    flux+=cell.x;
    // The supported cases have a fluid path across every section.
    section_work[x].x=select(0.,flux/max(cell.y,1e-30),cell.y>0.);
  }
  var correction=0.;
  for(var x=N.x-1;x>=0;x--){
    correction+=section_work[u32(x)].x;
    section_work[u32(x)].x=correction;
  }
}

fn preconditioned_pressure(i:u32)->f32 {
  let work=pressure_work[i];
  if(work.diagonal==0.){return 0.;}
  return work.line_solution+section_work[i%GRID_X].x;
}

@compute @workgroup_size(64)
fn fallback_precondition(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
  var product=0.;
  if(id.x<PCG_CELLS){product=pressure_work[id.x].residual*preconditioned_pressure(id.x);}
  let total=pressure_reduce_tile(vec2f(product,0.),lane);
  if(lane==0u){pressure_sums[id.x/64u].x=total.x;}
}

fn pressure_reduce_groups(lane:u32)->f32 {
  var local=0.;
  for(var i=lane;i<PCG_GROUPS;i+=64u){local+=pressure_sums[i].x;}
  return pressure_reduce_tile(vec2f(local,0.),lane).x;
}

@compute @workgroup_size(64)
fn fallback_beta(@builtin(local_invocation_index) lane:u32){
  let rz=pressure_reduce_groups(lane);
  if(lane==0u){
    let old=pressure_sums[PCG_GROUPS].x;
    pressure_sums[PCG_GROUPS]=vec2f(rz,select(0.,rz/max(old,1e-30),old>0. && rz>0.));
  }
}

@compute @workgroup_size(64)
fn fallback_direction(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  if(i<PCG_CELLS){
    pressure_work[i].direction=fma(pressure_sums[PCG_GROUPS].y,pressure_work[i].direction,preconditioned_pressure(i));
  }
}

@compute @workgroup_size(64)
fn fallback_apply(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
  let i=id.x;
  var product=0.;
  if(i<PCG_CELLS && pressure_work[i].diagonal>0.){
    let direction=pressure_work[i].direction;
    let action=pressure_action(pressure_cell(i),direction,true).x;
    pressure_work[i].action=action;
    product=direction*action;
  }
  let total=pressure_reduce_tile(vec2f(product,0.),lane);
  if(lane==0u){pressure_sums[i/64u].x=total.x;}
}

@compute @workgroup_size(64)
fn fallback_alpha(@builtin(local_invocation_index) lane:u32){
  let denominator=pressure_reduce_groups(lane);
  if(lane==0u){
    let rz=pressure_sums[PCG_GROUPS].x;
    pressure_sums[PCG_GROUPS].y=select(0.,rz/max(denominator,1e-30),denominator>0. && rz>0.);
  }
}

@compute @workgroup_size(64)
fn fallback_update(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  if(i>=PCG_CELLS || pressure_work[i].diagonal==0.){return;}
  let alpha=pressure_sums[PCG_GROUPS].y;
  pressure[i]=fma(alpha,pressure_work[i].direction,pressure[i]);
  pressure_work[i].residual=fma(-alpha,pressure_work[i].action,pressure_work[i].residual);
}
