// Fractions are owned by the negative-side cell, so the two participating
// cells always see the same area on a shared face.
fn cut_data(c:vec3i)->vec4f{
  let base=CUT_OFFSET+4u*idx(c);
  return vec4f(weights[base],weights[base+1u],weights[base+2u],weights[base+3u]);
}
fn open_fraction(c:vec3i,k:u32)->f32{
  if(!CUT_CELLS){return 1.;}
  if(k==0u && c.x<0){
    let yz=idx(vec3i(0,c.y,c.z))/GRID_X;
    return weights[CUT_OFFSET+4u*(PLANE_CELLS*u32(N.z)+yz)];
  }
  if(k==1u && c.y<0){return 0.;}
  return cut_data(c)[k];
}
fn flow_fraction(c:vec3i)->f32{
  if(!CUT_CELLS){return 1.;}
  return cut_data(c).w;
}
fn positive_open(c:vec3i,a:vec3i)->f32{
  let k=u32(a.y+2*a.z);
  return open_fraction(c,k);
}
fn face_areas(h:vec3f)->vec3f{return vec3f(h.y*h.z,h.x*h.z,h.x*h.y);}
fn cut_boundary(c:vec3i)->vec3f{
  return face_areas(widths(c))*(vec3f(open_fraction(c-ex,0u),open_fraction(c-ey,1u),
      open_fraction(c-ez,2u))-cut_data(c).xyz);
}
fn cut_wall_gain(c:vec3i,area:f32,tangent_speed:f32,h:vec3f)->f32{
  // Reconstruct a representative wall distance from the fluid volume and
  // equivalent planar patch. The floor keeps retained small cells stable.
  let min_y=max(.1*min(h.x,min(h.y,h.z)),10.001*WALL_ROUGHNESS_M);
  let sample_y=max(min_y,flow_fraction(c)*h.x*h.y*h.z/(2.*area));
  if(EQUILIBRIUM_WALL){return equilibrium_wall_gain(tangent_speed,sample_y,WALL_ROUGHNESS_M);}
  return nu/sample_y;
}
fn cut_wall_traction(c:vec3i,u:vec3f)->vec3f{
  let normal_area=cut_boundary(c);
  let area=length(normal_area);
  if(area==0.){return vec3f(0.);}
  let normal=normal_area/area;
  let tangent=u-normal*dot(normal,u);
  return (area*cut_wall_gain(c,area,length(tangent),widths(c)))*tangent;
}
fn cut_face_wall(c:vec3i,k:u32,a:vec3i,v:f32)->vec2f{
  let h=widths(c);let hp=widths(c+a);
  let wet_volume=.5*(flow_fraction(c)*h.x*h.y*h.z+flow_fraction(c+a)*hp.x*hp.y*hp.z);
  var rate=0.;var bound=0.;
  for(var side=0;side<2;side++){
    let p=c+side*a;
    if(p.x>=N.x){continue;}
    let normal_area=cut_boundary(p);
    let area=length(normal_area);
    if(area>0.){
      let normal=normal_area/area;
      var u=centered_velocity(p);
      u[k]=v;
      let tangent=u-normal*dot(normal,u);
      let drag=.5*area*cut_wall_gain(p,area,length(tangent),widths(p))/wet_volume;
      rate-=drag*tangent[k];
      bound+=3.*drag;
    }
  }
  return vec2f(rate,bound);
}
