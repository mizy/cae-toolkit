// Jacobi-preconditioned conjugate gradients for enclosed, low-density pockets.
// Once transport finishes, base.x holds the search direction, b.xyz holds
// residual, inverse diagonal and A*d. Flux doubles as reduction scratch.
var<workgroup> cg_partial: array<f32,64>;
fn cg_sum(value:f32, lane:u32)->f32 {
    cg_partial[lane]=value;
    workgroupBarrier();
    for(var width=32u;width>0u;width/=2u) {
        if(lane<width){cg_partial[lane]+=cg_partial[lane+width];}
        workgroupBarrier();
    }
    return cg_partial[0];
}
fn cg_size()->u32{return u32(N.x*N.y*N.z);}
fn cg_cell(i:u32)->vec3i{
    let j=i32(i);
    return vec3i(j%N.x,(j/N.x)%N.y,j/(N.x*N.y));
}
fn cg_value(i:u32,direction:bool)->f32{
    if(direction){return base[i].x;}
    return cells[i].p;
}
// Positive definite -div(beta grad), using the same boundary faces as project.
fn cg_stencil(c:vec3i,direction:bool)->vec2f{
    let centre=cg_value(id(c),direction);
    var action=0.;var diagonal=0.;
    for(var k=0u;k<3u;k++){
        for(var side=-1;side<=1;side+=2){
            let nb=c+side*unit(k);
            if(wet(nb)){
                let face=select(nb,c,side>0);
                let coeff=beta(face,k)/(H[k]*H[k]);
                action+=coeff*(centre-cg_value(id(nb),direction));diagonal+=coeff;
            }else if(side==1 && vent(c,k)){
                let coeff=2.*beta(c,k)/(H[k]*H[k]);
                action+=coeff*centre;diagonal+=coeff;
            }
        }
    }
    return vec2f(action,diagonal);
}
@compute @workgroup_size(64)
fn cg_init(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=gid.x;var product=0.;
    if(i<cg_size()){
        let c=cg_cell(i);
        if(wet(c)){
            let ap=cg_stencil(c,false);
            let r=-cells[i].rhs-ap.x;
            let inv=1./max(ap.y,1.e-30);
            b[i]=vec4f(r,inv,0.,0.);base[i].x=r*inv;product=r*r*inv;
        }else{b[i]=vec4f(0.);base[i].x=0.;}
    }
    let value=cg_sum(product,lane);if(lane==0u){flux[i/64u].x=value;}
}
@compute @workgroup_size(64)
fn cg_apply(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=gid.x;var product=0.;
    if(i<cg_size() && wet(cg_cell(i))){
        let ad=cg_stencil(cg_cell(i),true).x;
        b[i].z=ad;product=base[i].x*ad;
    }
    let value=cg_sum(product,lane);if(lane==0u){flux[i/64u].x=value;}
}
@compute @workgroup_size(64)
fn cg_update(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=gid.x;var product=0.;
    if(i<cg_size()){
        let alpha=flux[cg_size()-1u].y;
        let r=b[i].x-alpha*b[i].z;
        cells[i].p+=alpha*base[i].x;
        b[i].x=r;product=r*r*b[i].y;
    }
    let value=cg_sum(product,lane);if(lane==0u){flux[i/64u].x=value;}
}
@compute @workgroup_size(64)
fn cg_direction(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;if(i>=cg_size()){return;}
    base[i].x=b[i].x*b[i].y+flux[cg_size()-1u].y*base[i].x;
}
// A single workgroup combines all partials. mode selects initial rz,
// rz/(d.A.d), or new_rz/old_rz. The final scratch element is outside the partials.
fn cg_reduce(lane:u32,mode:u32){
    var local=0.;
    for(var i=lane;i<(cg_size()+63u)/64u;i+=64u){local+=flux[i].x;}
    let value=cg_sum(local,lane);
    if(lane==0u){
        let last=cg_size()-1u;let old=flux[last].x;
        if(mode==0u){flux[last]=vec2f(value,0.);}
        else if(mode==1u){flux[last].y=select(0.,old/max(value,1.e-30),value>1.e-30);}
        else{flux[last]=vec2f(value,select(0.,value/max(old,1.e-30),old>1.e-30));}
    }
}
@compute @workgroup_size(64) fn cg_rz(@builtin(local_invocation_index) lane:u32){cg_reduce(lane,0u);}
@compute @workgroup_size(64) fn cg_alpha(@builtin(local_invocation_index) lane:u32){cg_reduce(lane,1u);}
@compute @workgroup_size(64) fn cg_beta(@builtin(local_invocation_index) lane:u32){cg_reduce(lane,2u);}
