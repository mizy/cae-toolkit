// Geometry and SI parameters precede this source, specialized once per case.
// A/B: positive MAC face speeds (xyz) and cell water fraction (w).
// cells: physical pressure in Pa, solid occupancy, Poisson RHS, next VOF fraction.
@group(0) @binding(0) var<storage, read_write> a: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> b: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> base: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> flux: array<vec2f>;
struct Cell { p:f32, solid:f32, rhs:f32, fraction:f32 }
@group(0) @binding(4) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(5) var<storage, read_write> checks: array<atomic<u32>,4>;
@group(0) @binding(6) var<storage, read_write> columns: array<vec4f>;
@group(0) @binding(7) var<uniform> axis: u32;

fn unit(k:u32)->vec3i{return vec3i(i32(k==0u),i32(k==1u),i32(k==2u));}
fn inside(c:vec3i)->bool{return all(c>=vec3i(0)) && all(c<N);}
fn wrap(c:vec3i)->vec3i{
    if(PERIODIC){return vec3i((c.x+N.x)%N.x,c.y,(c.z+N.z)%N.z);}
    return c;
}
fn id(c:vec3i)->u32{
    let t=clamp(wrap(c),vec3i(0),N-1);
    return u32(t.x+N.x*(t.y+N.y*t.z));
}
fn wet(c:vec3i)->bool{return inside(wrap(c)) && cells[id(c)].solid==0.;}
fn vent(c:vec3i,k:u32)->bool{return k==1u && c.y==N.y-1 && wet(c);}
fn open_face(c:vec3i,k:u32)->bool{return wet(c) && (wet(c+unit(k)) || vent(c,k));}
fn rho(f:f32)->f32{return RA+(RW-RA)*f;}
fn viscosity(c:vec3i)->f32{return MA+(MW-MA)*a[id(c)].w;}
fn alpha_near(c:vec3i,neighbour:vec3i)->f32 {
    if(wet(neighbour)){return a[id(neighbour)].w;}
    return a[id(c)].w;
}
// Integral of the CDF of the sum of independent U(0,x) and U(0,y), x <= y.
// Positive piecewise polynomials avoid cancellation for nearly axial planes.
fn integral_xy(t:f32,x:f32,y:f32)->f32{
    if(t<=0.){return 0.;}
    if(t>=x+y){return t-.5*(x+y);}
    if(x<1.e-7){return t*t/(2.*y);}
    if(t<x){return t*t*t/(6.*x*y);}
    if(t<y){let d=t-.5*x;return (d*d+x*x/12.)/(2.*y);}
    let d=x+y-t;return t-.5*(x+y)+d*d*d/(6.*x*y);
}
// Fraction of a unit cube below dot(absNormal, position) = offset.
fn volume_below(n:vec3f,offset:f32)->f32{
    let total=n.x+n.y+n.z;
    if(offset<=0.){return 0.;}
    if(offset>=total){return 1.;}
    let z=max(n.x,max(n.y,n.z));
    let x=min(n.x,min(n.y,n.z));
    let y=clamp(total-z-x,x,z);
    let t=min(offset,total-offset);
    let v=(integral_xy(t,x,y)-integral_xy(t-z,x,y))/z;
    return clamp(select(v,1.-v,offset>total*.5),0.,1.);
}
fn water_slab(c:vec3i,frac:f32,courant:f32)->f32{
    let width=abs(courant);
    if(frac<=0. || width==0.){return 0.;}
    if(frac>=1.){return courant;}
    var normal=vec3f(0.);
    for(var k=0u;k<3u;k++){
        let e=unit(k);
        normal[k]=alpha_near(c,c-e)-alpha_near(c,c+e);
    }
    let scale=dot(abs(normal),vec3f(1.));
    if(scale<1.e-7){return frac*courant;}
    let n=abs(normal)/scale;
    var lo=0.;var hi=1.;
    for(var i=0;i<20;i++){
        let t=.5*(lo+hi);
        if(volume_below(n,t)<frac){lo=t;}else{hi=t;}
    }
    let shift=select(0.,(1.-width)*n[axis],normal[axis]*courant>0.);
    var slab=n;slab[axis]*=width;
    // Limit only to the geometric capacity of the swept and unswept slabs.
    let swept=width*volume_below(slab,.5*(hi+lo)-shift);
    return sign(courant)*clamp(swept,max(0.,frac+width-1.),min(width,frac));
}
@compute @workgroup_size(8,4,2)
fn sweep_flux(@builtin(global_invocation_id) gid:vec3u){
    let c=vec3i(gid);if(!inside(c)){return;}
    let i=id(c);flux[i]=vec2f(0.);
    if(axis==1u && c.y==N.y-1){columns[u32(N.x*N.z+c.x+N.x*c.z)].x=0.;}
    if(!open_face(c,axis)){return;}
    let courant=base[i][axis]*DT/H[axis];
    atomicMax(&checks[0],bitcast<u32>(abs(courant)));
    var donor=c;if(courant<0.){donor+=unit(axis);}
    if(!wet(donor)){flux[i]=vec2f(courant,0.);return;} // atmospheric air inflow
    let water=water_slab(donor,a[id(donor)].w,courant);
    flux[i]=vec2f(courant,water);
    if(vent(c,axis)){columns[u32(N.x*N.z+c.x+N.x*c.z)].x=water;}
}
fn f_at(c:vec3i)->vec2f{if(wet(c)){return flux[id(c)];}return vec2f(0.);}
@compute @workgroup_size(8,4,2)
fn sweep_fraction(@builtin(global_invocation_id) gid:vec3u){
    let c=vec3i(gid);if(!inside(c)||!wet(c)){return;}
    let i=id(c);let diff=f_at(c-unit(axis))-flux[i];
    let cc=select(0.,1.,base[i].w>=.5);
    let raw=a[i].w+diff.y-cc*diff.x;
    if(!(raw>=-2.e-5 && raw<=1.00002)){atomicOr(&checks[1],1u);}
    cells[i].fraction=clamp(raw,0.,1.);
}
fn massflux(c:vec3i)->f32{let f=f_at(c);return RA*f.x+(RW-RA)*f.y;}
fn face_speed(c:vec3i,k:u32)->f32{
    if(open_face(c,k)){return a[id(c)][k];}
    return 0.;
}
// Both neighbouring MAC momentum volumes evaluate this same correction at their shared face.
fn momentum_flux_correction(left:vec3i,k:u32,d:vec3i,mass_flux:f32)->f32{
    let right=left+d;
    if(mass_flux==0. || !open_face(left,k) || !open_face(right,k)){return 0.;}
    let donor=select(right,left,mass_flux>0.);
    if(!open_face(donor-d,k) || !open_face(donor+d,k)){return 0.;}
    let center=a[id(donor)][k];
    let backward=center-a[id(donor-d)][k];
    let forward=a[id(donor+d)][k]-center;
    let slope=select(0.,sign(backward)*min(abs(backward),abs(forward)),backward*forward>0.);
    // The volume Courant number and mass flux are both averaged over the two primary faces.
    let courant=.5*(f_at(left).x+f_at(left+unit(k)).x);
    return .5*abs(mass_flux)*(1.-abs(courant))*slope;
}
@compute @workgroup_size(8,4,2)
fn sweep_momentum(@builtin(global_invocation_id) gid:vec3u){
    let c=vec3i(gid);if(!inside(c)){return;}
    let i=id(c);var velocity=vec3f(0.);
    let d=unit(axis);
    for(var k=0u;k<3u;k++){
        if(!open_face(c,k)){continue;}
        let e=unit(k);let u=a[i][k];
        // Dual volume comprises half of each neighbouring primary cell.
        let mass=.5*(rho(cells[i].fraction)+rho(cells[id(c+e)].fraction));
        let entering=.5*(massflux(c-d)+massflux(c+e-d));
        let leaving=.5*(massflux(c)+massflux(c+e));
        var above=face_speed(c+d,k);
        if(c.y==N.y-1 && axis==1u){above=u;}
        var transport=max(entering,0.)*(face_speed(c-d,k)-u)-min(leaving,0.)*(above-u);
        if(SECOND_ORDER_MOMENTUM){
            transport=transport+momentum_flux_correction(c-d,k,d,entering)
                               -momentum_flux_correction(c,k,d,leaving);
        }
        velocity[k]=u+transport/mass;
    }
    b[i]=vec4f(velocity,cells[i].fraction);
}
fn beta(c:vec3i,k:u32)->f32{
    return 2./(rho(a[id(c)].w)+rho(a[id(c+unit(k))].w));
}
// Symmetric Newtonian stress on faces of the MAC momentum dual.
// Tank and obstacle tangential walls are free slip; normal flux is zero.
fn stress_high(c:vec3i,k:u32,d:u32)->f32{
    let e=unit(k);let t=unit(d);
    if(k==d){return 2.*viscosity(c+e)*(face_speed(c+e,k)-face_speed(c,k))/H[k];}
    if(!(wet(c) && wet(c+e) && wet(c+t) && wet(c+e+t))){return 0.;}
    let mu=.25*(viscosity(c)+viscosity(c+e)+viscosity(c+t)+viscosity(c+t+e));
    return mu*((face_speed(c+t,k)-face_speed(c,k))/H[d]
           +(face_speed(c+e,d)-face_speed(c,d))/H[k]);
}
@compute @workgroup_size(8,4,2)
fn predict(@builtin(global_invocation_id) gid:vec3u){
    let c=vec3i(gid);if(!inside(c)){return;}
    let i=id(c);var u=vec3f(0.);
    for(var k=0u;k<3u;k++){
        if(!open_face(c,k)){continue;}
        var visc=0.;
        for(var d=0u;d<3u;d++){
            if(vent(c,k)){continue;}
            visc+=(stress_high(c,k,d)-stress_high(c-unit(d),k,d))/H[d];
        }
        u[k]=a[i][k]+DT*(visc*beta(c,k)+select(0.,G,k==1u));
    }
    b[i]=vec4f(u,a[i].w);
}
fn divergence(c:vec3i)->f32{
    var v=0.;for(var k=0u;k<3u;k++){v+=(face_speed(c,k)-face_speed(c-unit(k),k))/H[k];}
    return v;
}
@compute @workgroup_size(8,4,2)
fn rhs(@builtin(global_invocation_id) gid:vec3u){
    let c=vec3i(gid);if(inside(c)&&wet(c)){cells[id(c)].rhs=divergence(c)/DT;}
}
fn stencil(c:vec3i)->vec2f{
    var diag=0.;var sum=0.;
    for(var k=0u;k<3u;k++){for(var s=-1;s<=1;s+=2){
        let nb=c+s*unit(k);
        if(wet(nb)){
            let w=2./((rho(a[id(c)].w)+rho(a[id(nb)].w))*H[k]*H[k]);
            sum+=w*cells[id(nb)].p;diag+=w;
        }else if(s==1 && vent(c,k)){diag+=2.*beta(c,k)/(H[k]*H[k]);}
    }}
    return vec2f(sum,diag);
}
fn relax(c:vec3i,color:i32){
    if(!inside(c)||!wet(c)||(c.x+c.y+c.z)%2!=color){return;}
    let m=stencil(c);let i=id(c);
    cells[i].p+=OMEGA*((m.x-cells[i].rhs)/m.y-cells[i].p);
}
@compute @workgroup_size(8,4,2)
fn red(@builtin(global_invocation_id) gid:vec3u){relax(vec3i(gid),0);}
@compute @workgroup_size(8,4,2)
fn black(@builtin(global_invocation_id) gid:vec3u){relax(vec3i(gid),1);}
fn corrected(c:vec3i,k:u32)->f32{
    if(!open_face(c,k)){return 0.;}
    let p=cells[id(c)].p;
    var diff=cells[id(c+unit(k))].p-p;
    if(vent(c,k)){diff=-2.*p;}
    return a[id(c)][k]-DT*beta(c,k)*diff/H[k];
}
@compute @workgroup_size(8,4,2)
fn residual(@builtin(global_invocation_id) gid:vec3u){
    let c=vec3i(gid);if(!inside(c)||!wet(c)){return;}
    var div=0.;for(var k=0u;k<3u;k++){div+=(corrected(c,k)-corrected(c-unit(k),k))/H[k];}
    atomicMax(&checks[2],bitcast<u32>(abs(div)*DT));
}
@compute @workgroup_size(8,4,2)
fn project(@builtin(global_invocation_id) gid:vec3u){
    let c=vec3i(gid);if(!inside(c)){return;}
    b[id(c)]=vec4f(corrected(c,0u),corrected(c,1u),corrected(c,2u),a[id(c)].w);
}
// Reduced per-column data for conservation and loading. Positive load acts in +x.
@compute @workgroup_size(8,1,4)
fn measure(@builtin(global_invocation_id) gid:vec3u){
    if(gid.x>=u32(N.x)||gid.z>=u32(N.z)){return;}
    var lower_gas=0.;var water=0.;var force=0.;var speed=0.;var max_cfl=0.;
    for(var j=0;j<N.y;j++){
        let c=vec3i(i32(gid.x),j,i32(gid.z));if(!wet(c)){continue;}
        let i=id(c);
        if(GAS_HEIGHT>0.) {lower_gas+=(1.-a[i].w)*clamp(GAS_HEIGHT/H.y-f32(j),0.,1.);}
        water+=a[i].w;speed=max(speed,length(a[i].xyz));
        let q=abs(a[i].xyz)*DT/H;max_cfl=max(max_cfl,max(q.x,max(q.y,q.z)));
        for(var s=-1;s<=1;s+=2){
            let n=wrap(c+s*unit(0u));
            if(inside(n) && cells[id(n)].solid>0.){force+=f32(s)*cells[i].p*H.y*H.z;}
        }
    }
    let col=gid.x+u32(N.x)*gid.z;
    columns[col]=vec4f(water,force,speed,max_cfl);
    if(GAS_HEIGHT>0.) {columns[u32(N.x*N.z)+col].y=lower_gas;}
}
