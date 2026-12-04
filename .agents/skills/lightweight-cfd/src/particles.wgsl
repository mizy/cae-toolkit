// Particle positions in metres, velocities in m/s. The fluid MAC velocities
// are sampled at the end of this physical step and held over its substeps.
struct Parcel { position:vec4f, velocity:vec4f }
struct FlowParams { inlet:f32, layer:u32, obstacle:u32, pad:u32 }
@group(0) @binding(0) var<storage,read_write> parcels:array<Parcel>;
@group(0) @binding(1) var<storage,read> faces:array<vec4f>;
@group(0) @binding(2) var<uniform> flow:FlowParams;
@group(0) @binding(3) var<uniform> bits:array<vec4u,MASK_SIZE>;
fn wrap(z:i32,n:i32)->i32{return ((z%n)+n)%n;}
fn solid(c:vec3i)->bool{
  let i=u32(c.x+nx*c.y+select(0,nx*ny*wrap(c.z,nz),VOLUME));
  let w=i>>5u;return ((bits[w>>2u][w&3u]>>(i&31u))&1u)!=0u;
}
fn face(c:vec3i,k:u32)->f32{
  let y=clamp(c.y,0,ny-1);
  if(c.x<0 && PRESSURE_PORTS && k==0u){
    let v=faces[u32(nx*(y+ny*wrap(c.z,DEPTH)))].w;
    return select(v,-v,NO_SLIP && (c.y<0||c.y>=ny));
  }
  if(c.x<0 && !PRESSURE_PORTS){
    let eta=(f32(y)+0.5)/f32(ny);
    return select(0.,flow.inlet*select(1.,6.*eta*(1.-eta),PARABOLIC),k==0u);
  }
  if(k==1u && c.y<0){return 0.;}
  let i=clamp(c.x,0,nx-1)+nx*(y+ny*wrap(c.z,DEPTH));
  let v=faces[u32(i)][k];
  return select(v,-v,NO_SLIP && k!=1u && (c.y<0||c.y>=ny));
}
fn carrier(p:vec3f)->vec3f{
  var u=vec3f(0.);
  for(var k=0u;k<select(2u,3u,DEPTH>1);k++){
    var q=p/H-vec3f(.5);q[k]-=.5;
    let base=vec3i(floor(q));let f=fract(q);
    for(var z=0;z<select(1,2,DEPTH>1);z++){
      let wz=select(1.,select(1.-f.z,f.z,z==1),DEPTH>1);
      for(var y=0;y<=1;y++){
        let a=base+vec3i(0,y,z);
        u[k]+=wz*select(1.-f.y,f.y,y==1)*mix(face(a,k),face(a+vec3i(1,0,0),k),f.x);
      }
    }
  }
  return u;
}
// Traverse crossed faces in order. Substepping bounds the chord length to
// 1/4 cell, so each axis can cross at most one face per chord.
fn first_hit(p:vec3f,delta:vec3f)->vec2f{
  var cell=vec3i(floor(p/H));
  let direction=vec3i(sign(delta));
  var tmax=vec3f(2.);
  for(var k=0u;k<3u;k++){
    if(delta[k]!=0.){
      let edge=(f32(cell[k])+select(0.,1.,direction[k]>0))*H;
      tmax[k]=max(0.,(edge-p[k])/delta[k]);
    }
  }
  for(var j=0;j<3;j++){
    let t=min(tmax.x,min(tmax.y,tmax.z));
    if(t>1.){break;}
    for(var k=0u;k<3u;k++){
      if(tmax[k]==t){cell[k]+=direction[k];tmax[k]=2.;}
    }
    if(cell.x<0){return vec2f(t,3.);}
    if(cell.x>=nx){return vec2f(t,1.);}
    if(cell.y<0||cell.y>=ny||solid(cell)){return vec2f(t,2.);}
  }
  return vec2f(1.,0.);
}
@compute @workgroup_size(64)
fn transport(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=arrayLength(&parcels)){return;}
  let a=parcels[id.x];
  if(a.position.w==-1.){
    // Initialize relative slip in a nonzero carrier without moving the seed.
    let re=length(carrier(a.position.xyz)-a.velocity.xyz)*DIAMETER/NU;
    parcels[id.x]=Parcel(vec4f(a.position.xyz,select(4.,0.,re<=1.)),vec4f(a.velocity.xyz,re));return;
  }
  if(a.position.w!=0.){return;}
  var p=a.position.xyz;var v=a.velocity.xyz;var remax=a.velocity.w;
  var time_left=DT;var status=0.;
  for(var n=0;n<64;n++){
    if(time_left<=0.){break;}
    let u=carrier(p);
    let re=length(u-v)*DIAMETER/NU;
    remax=max(remax,re);
    if(!(re<=1.)){status=4.;break;}
    let bound=max(length(u),length(v))+length(ACCEL)*time_left;
    let h=min(time_left,.25*H/max(bound,1e-20));
    let r=h/TAU;
    var b=1.-exp(-r);var remain=h-TAU*b;
    if(r<.01){
      b=r*(1.-r*(.5-r*(1./6.-r/24.)));
      remain=h*r*(.5-r*(1./6.-r/24.));
    }
    let relative=u-v+TAU*ACCEL;
    let dx=v*h+relative*remain;
    if(!all(abs(dx)<=vec3f(.251*H)) || !all(abs(v)<=vec3f(3.402823e38))){status=5.;break;}
    let hit=first_hit(p,dx);
    p+=hit.x*dx;
    p.z=p.z-floor(p.z/(f32(nz)*H))*(f32(nz)*H);
    status=hit.y;
    if(hit.x<1.){
      let a=r*hit.x;
      b=select(1.-exp(-a),a*(1.-a*(.5-a/6.)),a<.01);
    }
    v+=relative*b;
    let end_re=length(u-v)*DIAMETER/NU;
    remax=max(remax,end_re);
    if(!(end_re<=1.)){status=4.;break;}
    if(status==2.){v=vec3f(0.);}
    if(status!=0.){break;}
    time_left-=h;
  }
  if(time_left>0. && status==0.){status=5.;}
  parcels[id.x]=Parcel(vec4f(p,status),vec4f(v,remax));
}
