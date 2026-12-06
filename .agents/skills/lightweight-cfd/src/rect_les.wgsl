// Static Smagorinsky on the rectilinear MAC grid. The isotropic SGS stress
// is absorbed into pressure. Both momentum components use the same shear
// stress at their shared edge to preserve paired internal fluxes.
const SGS_OFFSET = GRID_X * GRID_Y * u32(DEPTH);

fn fluid_cell(c: vec3i) -> bool {
  return c.x >= 0 && c.x < N.x && c.y >= 0 && c.y < N.y && !outside_span(c) && !solid(c);
}

fn sgs_shear_open(c: vec3i, a: vec3i, e: vec3i) -> bool {
  return fluid_cell(c) && fluid_cell(c+a) && fluid_cell(c+e) && fluid_cell(c+a+e);
}

// Twice S_kd at the shared MAC edge, with zero SGS traction on physical
// boundaries and voxel edges that do not have four surrounding fluid cells.
fn sgs_shear_rate(c: vec3i, k: u32, a: vec3i, d: u32, e: vec3i) -> f32 {
  if (!sgs_shear_open(c, a, e)) { return 0.; }
  return (face(c+e, k)-face(c, k))/centre_distance(c, e)
       + (face(c+a, d)-face(c, d))/centre_distance(c, a);
}

fn sgs_cell_shear(c: vec3i, k: u32, a: vec3i, d: u32, e: vec3i) -> f32 {
  return .25 * (sgs_shear_rate(c, k, a, d, e)
              + sgs_shear_rate(c-a, k, a, d, e)
              + sgs_shear_rate(c-e, k, a, d, e)
              + sgs_shear_rate(c-a-e, k, a, d, e));
}

fn sgs_normal_rate(c: vec3i, k: u32, a: vec3i) -> f32 {
  return (face(c, k)-face(c-a, k))/widths(c)[k];
}

// @entry Prepare the cell SGS viscosity from the previous accepted velocity.
// The Poisson workspace tail is scratch. Retrying the projection leaves it alone.
@compute @workgroup_size(8,4,WORKGROUP_Z)
fn prepare_sgs(@builtin(global_invocation_id) id: vec3u) {
  let c = vec3i(id);
  let index = SGS_OFFSET + idx(c);
  if (solid(c)) { divergence[index] = 0.; return; }
  let normal = vec3f(sgs_normal_rate(c, 0u, ex), sgs_normal_rate(c, 1u, ey), sgs_normal_rate(c, 2u, ez));
  let shear = vec3f(sgs_cell_shear(c, 0u, ex, 1u, ey),
                    sgs_cell_shear(c, 0u, ex, 2u, ez),
                    sgs_cell_shear(c, 1u, ey, 2u, ez));
  let h = widths(c);
  let delta_squared = pow(h.x*h.y*h.z, 2./3.);
  let strain = sqrt(2.*dot(normal, normal) + dot(shear, shear));
  divergence[index] = SMAGORINSKY_CS_SQUARED * delta_squared * strain;
}

fn sgs_viscosity(c: vec3i) -> f32 {
  return divergence[SGS_OFFSET + idx(c)];
}

// (stress, upper bound on the viscous row's absolute coefficients / 2).
// Normal terms are diagonal diffusion. A shear edge also contributes the
// two off-diagonal coefficients of the other velocity component.
fn sgs_edge(c: vec3i, k: u32, a: vec3i, d: u32, e: vec3i, distance: f32) -> vec2f {
  if (k == d) {
    if (!fluid_cell(c)) { return vec2f(0.); }
    let coefficient = 2.*sgs_viscosity(c);
    return vec2f(coefficient*sgs_normal_rate(c, k, a), coefficient/distance);
  }
  if (!sgs_shear_open(c, a, e)) { return vec2f(0.); }
  let h = widths(c);
  let wa = h[k]/(h[k]+widths(c+a)[k]);
  let we = h[d]/(h[d]+widths(c+e)[d]);
  let eta = mix(mix(sgs_viscosity(c), sgs_viscosity(c+a), wa),
                mix(sgs_viscosity(c+e), sgs_viscosity(c+a+e), wa), we);
  let cross_distance = centre_distance(c, a);
  let stress = eta*((face(c+e, k)-face(c, k))/distance
                  + (face(c+a, d)-face(c, d))/cross_distance);
  return vec2f(stress, eta*(1./distance+1./cross_distance));
}
