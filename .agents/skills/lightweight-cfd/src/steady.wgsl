// anchor: packed MAC velocities, residual pressures, optional thermal states,
// then three vec4s from the existing per-step diagnostics.
@group(0) @binding(0) var<storage,read> faces:array<vec4f>;
@group(0) @binding(1) var<storage,read> q:array<f32>;
@group(0) @binding(2) var<storage,read> heat:array<f32>;
@group(0) @binding(3) var<storage,read> anchor:array<f32>;
@group(0) @binding(4) var<storage,read> pixels:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> peaks:array<atomic<u32>>;
@group(0) @binding(6) var<uniform> mask:array<vec4u,MASK_VECS>;
var<workgroup> changes:array<vec4f,64>;
var<workgroup> scales:array<vec4f,64>;
fn largest(v:vec4f)->f32{return max(max(v.x,v.y),max(v.z,v.w));}
fn store_max(i:u32,v:f32){atomicMax(&peaks[i],bitcast<u32>(v));}
@compute @workgroup_size(64)
fn observe(@builtin(global_invocation_id) pos:vec3u,@builtin(local_invocation_index) lane:u32){
  let i=pos.x;
  let word=select(i%PLANE_CELLS,i,VOLUME)>>5u;
  let wet=((mask[word>>2u][word&3u]>>(i&31u))&1u)==0u;
  let old=vec4f(anchor[4u*i],anchor[4u*i+1u],anchor[4u*i+2u],anchor[4u*i+3u]);
  let lift=DROP*(1.-(f32(i%GRID_X)+.5)/f32(GRID_X));
  let p=q[i];let p0=anchor[4u*CELLS+i];
  var d=vec3f(largest(abs(faces[i]-old)),select(0.,abs(p-p0)*RHO,wet),0.);
  var s=vec3f(max(largest(abs(faces[i])),largest(abs(old))),select(0.,max(abs(p+lift),abs(p0+lift))*RHO,wet),0.);
  var state=0.;
  if(THERMAL){
    state=heat[i];let h0=anchor[5u*CELLS+i]; d.z=abs(heat[i]-h0); s.z=max(abs(heat[i]),abs(h0));
  }
  changes[lane]=vec4f(d,state);scales[lane]=vec4f(s,-state);workgroupBarrier();
  for(var stride=32u;stride>0u;stride/=2u){
    if(lane<stride){
      changes[lane]=max(changes[lane],changes[lane+stride]);
      scales[lane]=max(scales[lane],scales[lane+stride]);
    }
    workgroupBarrier();
  }
  if(lane==0u){
    // Overwrite disjoint group extrema each step. At window close the host
    // sees signed endpoint values without losing precision by adding 300 K.
    if(THERMAL){
      let group=16u+2u*(i/64u);
      atomicStore(&peaks[group],bitcast<u32>(changes[0].w));
      atomicStore(&peaks[group+1u],bitcast<u32>(-scales[0].w));
    }
    for(var k=0u;k<3u;k++){store_max(k,changes[0][k]);store_max(8u+k,scales[0][k]);}
  }
  if(i==0u){
    let a=SCALAR_OFFSET;
    let current=vec4f(pixels[PLANE_CELLS].x,pixels[PLANE_CELLS+1u].xyz);
    let previous=vec4f(anchor[a],anchor[a+4u],anchor[a+5u],anchor[a+6u]);
    let units=vec4f(SPAN,1.,SPAN,SPAN);
    for(var k=0u;k<4u;k++){
      store_max(3u+k,abs(current[k]-previous[k])*units[k]);
      store_max(11u+k,max(abs(current[k]),abs(previous[k]))*units[k]);
    }
    let fy=pixels[PLANE_CELLS+2u].x;let fy0=anchor[a+8u];
    store_max(7u,abs(fy-fy0)*SPAN);
    store_max(15u,max(abs(fy),abs(fy0))*SPAN);
  }
}
