// Reichardt's smooth-wall profile with a Colebrook-type roughness shift.
// The gradual onset leaves the molecular limit intact, and the high-Re
// fully rough limit is U+ = log(y / k_s) / kappa + 8.5.
const WALL_KAPPA = 0.4;
const WALL_ROUGHNESS_SHIFT = 0.3023135; // kappa * exp(kappa * (7.8 - 8.5))
const WALL_ROUGHNESS_ONSET = 10.;

fn wall_log_one_plus(x: f32) -> f32 {
  if (x < .025) { return x * (1. + x * (-.5 + x * (1./3. - .25*x))); }
  return log(1. + x);
}

// U+ and its derivative multiplied by y+. The allowed k_s / y <= .1
// keeps both profile terms increasing for all y+, including the buffer layer.
fn equilibrium_wall_profile(y_plus: f32, roughness_ratio: f32) -> vec2f {
  let q = y_plus;
  let onset = q / (q + WALL_ROUGHNESS_ONSET);
  let shift = WALL_ROUGHNESS_SHIFT * roughness_ratio;
  let rough = shift * onset * q;
  let rough_slope = shift * onset * (2. - onset);
  var buffer = 7.8;
  var buffer_slope = 0.;
  // Both exponential corrections are smaller than one FP32 ulp of U+ by 180.
  if (q < 180.) {
    let buffer_head = exp(-q/11.);
    var buffer_tail = 0.;
    if (q < 64.) { buffer_tail = exp(-q/3.); }
    // Avoid cancellation at the bottom of the viscous sublayer.
    let buffer_start = select(1. - buffer_head, q/11. * (1. - q/22.), q < .025);
    buffer = 7.8 * (buffer_start - q/11. * buffer_tail);
    buffer_slope = 7.8/11. * (buffer_head + (q/3. - 1.) * buffer_tail);
  }
  let profile = wall_log_one_plus((WALL_KAPPA*q - rough) / (1. + rough))/WALL_KAPPA + buffer;
  let slope = 1./(1. + WALL_KAPPA*q) - rough_slope/(WALL_KAPPA * (1. + rough)) + buffer_slope;
  return vec2f(profile, q * max(slope, 0.));
}

// Invert Re_y = y+ U+(y+) to obtain the wall traction per unit density and
// tangential speed. Newton uses an initial bracket from monotonicity of U+.
fn equilibrium_wall_gain(speed: f32, y: f32, roughness_m: f32) -> f32 {
  let molecular_gain = nu / y;
  let re_y = speed / molecular_gain;
  if (re_y < 1.e-8) { return molecular_gain; }
  // Route an out-of-range state to the existing transport rejection path.
  if (!(re_y <= 3.402823e38)) { return 3.402823e38; }
  let roughness_ratio = roughness_m / y;
  var lower: f32;
  var upper: f32;
  var q: f32;
  if (re_y >= 1200.) {
    // For the finite FP32 range U+ < 256 at y+=Re_y/256, and U+ > 8
    // at y+=Re_y/8 (>= 150) even at the largest permitted roughness.
    lower = re_y / 256.;
    upper = re_y / 8.;
    let trial = re_y / 20.;
    let rough = WALL_ROUGHNESS_SHIFT * roughness_ratio * (trial/(trial + WALL_ROUGHNESS_ONSET)) * trial;
    q = re_y / (log((1. + WALL_KAPPA*trial)/(1. + rough))/WALL_KAPPA + 7.8);
  } else {
    let molecular_guess = sqrt(re_y);
    let profile_guess = re_y / equilibrium_wall_profile(molecular_guess, roughness_ratio).x;
    lower = min(molecular_guess, profile_guess);
    upper = max(molecular_guess, profile_guess);
    q = upper;
  }
  for (var i = 0u; i < 8u; i++) {
    let profile = equilibrium_wall_profile(q, roughness_ratio);
    let from_profile = re_y / profile.x;
    let correction = (q - from_profile) / (1. + profile.y/profile.x);
    if (abs(correction) <= 1.e-6 * q) { return (speed / profile.x) / profile.x; }
    if (q > from_profile) { upper = q; } else { lower = q; }
    let next = q - correction;
    q = select(.5*lower + .5*upper, next, next > lower && next < upper);
  }
  let profile = equilibrium_wall_profile(q, roughness_ratio).x;
  return (speed / profile) / profile;
}

// @entry Replace molecular traction at a stationary mirrored wall face.
// Interpolate the other tangential component to the MAC face from the two
// adjacent cell centres. The projection still enforces the wall-normal flux.
fn equilibrium_wall_stress(c: vec3i, k: u32, a: vec3i, d: u32, v: f32, y: f32) -> vec2f {
  var tangent = 0.;
  if (DEPTH > 1) {
    let directions = array<vec3i,3>(ex, ey, ez);
    let other = 3u - k - d;
    let b = directions[other];
    let h = widths(c)[k];
    let adjacent = widths(c + a)[k];
    let left = .5 * (face(c-b, other) + face(c, other));
    let right = .5 * (face(c+a-b, other) + face(c+a, other));
    tangent = mix(left, right, h/(h+adjacent));
  }
  let gain = equilibrium_wall_gain(length(vec2f(v, tangent)), y, WALL_ROUGHNESS_M);
  // For gain C(s) and s = |u|, monotonic U+ gives |s C'/C| <= 1.
  // The absolute row sum of d(C u)/du is <= (3 + sqrt(2)) C/2.
  // Interpolation uses convex weights, so 2.25 C also bounds the MAC row.
  return vec2f(gain*v, 2.25*gain);
}

// Area-mean kinematic traction on a voxel wall panel. The two tangential
// MAC faces cover its half panels, just as in the momentum predictor.
fn equilibrium_wall_panel_traction(c: vec3i, k: u32, a: vec3i, d: u32, e: vec3i) -> f32 {
  let h = widths(c);
  var traction = 0.;
  for (var i = 0; i < 2; i++) {
    let b = c - i*a;
    if (blocked(b, a)) { continue; }
    let v = face(b, k);
    if (solid(b+e) && solid(b+a+e)) {
      traction += .5 * equilibrium_wall_stress(b, k, a, d, v, .5*h[d]).x;
    } else {
      // A staggered face beside two different wall states drains to a
      // blocked neighbouring face through its regular molecular flux.
      let dual_width = .5 * (widths(b)[k] + widths(b+a)[k]);
      traction += nu*v*(dual_width/h[k])/centre_distance(b, e);
    }
  }
  return traction;
}
