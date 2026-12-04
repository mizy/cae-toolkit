// Fast diagonalization for the slip duct; the learned boundary lift then
// changes the resulting pressure to satisfy the immersed square's Neumann faces.
// Packed tables follow the existing 60 x 60 coarse operator.
const BX:u32=3600u;
const BY:u32=BX+96u*96u;
const INV_LAMBDA:u32=BY+40u*40u;
const RESPONSE:u32=INV_LAMBDA+3840u;
@compute @workgroup_size(8,8)
fn transform_x(@builtin(global_invocation_id) id:vec3u){
  var v=0.;
  for(var j=0u;j<96u;j++){
    v+=weights[BX+96u*id.x+j]*divergence[96u*id.y+j];
  }
  pressure[96u*id.y+id.x]=v;
}
@compute @workgroup_size(8,8)
fn transform_y_solve(@builtin(global_invocation_id) id:vec3u){
  var v=0.;
  for(var j=0u;j<40u;j++){
    v+=weights[BY+40u*id.y+j]*pressure[96u*j+id.x];
  }
  let i=96u*id.y+id.x;
  coarse[i]=v*weights[INV_LAMBDA+i];
}
@compute @workgroup_size(8,8)
fn inverse_y(@builtin(global_invocation_id) id:vec3u){
  var v=0.;
  for(var j=0u;j<40u;j++){
    v+=weights[BY+40u*j+id.y]*coarse[96u*j+id.x];
  }
  pressure[96u*id.y+id.x]=v;
}
@compute @workgroup_size(8,8)
fn inverse_x(@builtin(global_invocation_id) id:vec3u){
  var v=0.;
  for(var j=0u;j<96u;j++){
    v+=weights[BX+96u*j+id.x]*pressure[96u*id.y+j];
  }
  coarse[96u*id.y+id.x]=v;
}
@compute @workgroup_size(32)
fn boundary_jumps(@builtin(local_invocation_index) j:u32){
  if(!REFERENCE_SQUARE){
    for(var f=j;f<FACE_COUNT;f+=32u){
      let offset=RESPONSE+3840u*FACE_COUNT+2u*f;
      let wet=u32(weights[offset]); let dry=u32(weights[offset+1u]);
      coarse[3840u+f]=coarse[dry]-coarse[wet];
    }
    return;
  }
  let k=j%8u;
  var fluid=0u;
  var inner=0u;
  switch j/8u{
    case 0u:{fluid=96u*(17u+k)+21u;inner=fluid+1u;}
    case 1u:{fluid=96u*(17u+k)+30u;inner=fluid-1u;}
    case 2u:{fluid=96u*16u+22u+k;inner=fluid+96u;}
    default:{fluid=96u*25u+22u+k;inner=fluid-96u;}
  }
  coarse[3840u+j]=coarse[inner]-coarse[fluid];
}
@compute @workgroup_size(8,8)
fn apply_lift(@builtin(global_invocation_id) id:vec3u){
  let i=96u*id.y+id.x;
  var p=coarse[i];
  if(settings.obstacle!=0u){
    var correction=0.;
    for(var j=0u;j<FACE_COUNT;j++){
      correction+=weights[RESPONSE+3840u*j+i]*coarse[3840u+j];
    }
    p+=correction;
  }
  pressure[i]=select(p,0.,solid(vec3i(id)));
}
