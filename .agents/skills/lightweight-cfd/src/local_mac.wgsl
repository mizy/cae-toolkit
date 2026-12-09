// One normal velocity and one momentum flux per open face, including each
// of the four subfaces at a coarse/fine interface. Pressure lives on leaves.
const OUTSIDE: u32 = 0xffffffffu;
const TILE: u32 = 64u;
const DUAL_RECORD_WORDS: u32 = select(6u, 7u, SUBGRID_STRESS);
const DUAL_STATE_WORDS: u32 = select(2u, 3u, SUBGRID_STRESS);

struct Cell {
    center_volume: vec4f,
    width_inv_diagonal: vec4f,
    cut_normal_area: vec4f,
    wall_conductance: vec4f,
    links: vec4u,
}
struct Face {
    incidence: vec4u,
    measure: vec4f,
    center: vec4f,
}
struct CellState {
    velocity: vec4f,
    gradient_x: vec4f,
    gradient_y: vec4f,
    gradient_z: vec4f,
    acceleration: vec4f,
    pressure: f32,
    trial_pressure: f32,
    residual: f32,
    direction: f32,
    action: f32,
    transport_diffusion: f32,
    subgrid_viscosity: f32,
    // XYZ is an unlimited derivative. W bounds half its absolute stencil sum.
    subgrid_x: vec4f,
    subgrid_y: vec4f,
    subgrid_z: vec4f,
}
struct FaceState {
    momentum: vec4f,
    normal: f32,
    predicted: f32,
    corrected: f32,
    spare: f32,
}
struct Parameters {
    sizes: vec4u,       // leaves, faces, reduction groups, Gaussian kernels
    physical: vec4f,    // dt, nu, rho/dt, max divergence in 1/s
    boundary: vec2f,    // inlet speed, outlet Pa
    dual_edges: u32,
    reserved: u32,
}
@group(0) @binding(0) var<storage, read> cells: array<Cell>;
@group(0) @binding(1) var<storage, read> faces: array<Face>;
@group(0) @binding(2) var<storage, read> links: array<u32>;
@group(0) @binding(3) var<storage, read_write> states: array<CellState>;
@group(0) @binding(4) var<storage, read_write> face_state: array<FaceState>;
@group(0) @binding(5) var<storage, read_write> scratch: array<vec4f>;
@group(0) @binding(6) var<uniform> params: Parameters;
@group(0) @binding(7) var<storage, read> gaussian: array<u32>;
@group(0) @binding(8) var<storage, read_write> dual: array<u32>;
var<workgroup> tile: array<vec4f, TILE>;

fn finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn half_area(i: u32) -> vec3f {
    let h = cells[i].width_inv_diagonal.xyz;
    return vec3f(0.5) / (h.yzx * h.zxy);
}

fn interpolate_velocity(i: u32, prescribed_inlet: bool) -> vec3f {
    let row = cells[i].links;
    var velocity = vec3f(0.);
    for (var k = row.x; k < row.x + row.y; k++) {
        let id = links[k];
        let face = faces[id];
        let u = select(face_state[id].normal, params.boundary.x, prescribed_inlet && face.incidence.x == OUTSIDE);
        velocity[face.incidence.z] += u * face.measure.x;
    }
    return velocity * half_area(i);
}

@compute @workgroup_size(64)
fn center_velocity(@builtin(global_invocation_id) id: vec3u) {
    if id.x < params.sizes.x {
        states[id.x].velocity = vec4f(interpolate_velocity(id.x, true), 0.);
    }
}

fn minmod(a: vec3f, b: vec3f) -> vec3f {
    return select(vec3f(0.), sign(a) * min(abs(a), abs(b)), sign(a) == sign(b));
}

fn wale_viscosity(g: mat3x3f, width: vec3f) -> f32 {
    let axes = max(abs(g[0]), max(abs(g[1]), abs(g[2])));
    let scale = max(1e-20, max(axes.x, max(axes.y, axes.z)));
    let a = g * (1. / scale);
    let s = 0.5 * (a + transpose(a));
    let a2 = a * a;
    let trace = (a2[0].x + a2[1].y + a2[2].z) / 3.;
    let sd = 0.5 * (a2 + transpose(a2)) - mat3x3f(
        vec3f(trace, 0., 0.), vec3f(0., trace, 0.), vec3f(0., 0., trace));
    let ss = dot(s[0], s[0]) + dot(s[1], s[1]) + dot(s[2], s[2]);
    let dd = dot(sd[0], sd[0]) + dot(sd[1], sd[1]) + dot(sd[2], sd[2]);
    let filter_squared = pow(width.x * width.y * width.z, 2. / 3.);
    return WALE_CW_SQUARED * filter_squared * scale * (dd * sqrt(dd))
        / max(1e-20, ss * ss * sqrt(ss) + pow(dd, 1.25));
}

fn smagorinsky_viscosity(g: mat3x3f, width: vec3f) -> f32 {
    let s = 0.5 * (g + transpose(g));
    let strain = sqrt(2. * (dot(s[0], s[0]) + dot(s[1], s[1]) + dot(s[2], s[2])));
    let filter_squared = pow(width.x * width.y * width.z, 2. / 3.);
    return SMAGORINSKY_CS_SQUARED * filter_squared * strain;
}

@compute @workgroup_size(64)
fn limit_slopes(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= params.sizes.x { return; }
    let c = cells[i];
    let velocity = states[i].velocity.xyz;
    var lo = mat3x3f();
    var hi = mat3x3f();
    var a_lo = vec3f(0.);
    var a_hi = vec3f(0.);
    var weighted_inverse_distance = vec3f(0.);
    for (var k = c.links.x; k < c.links.x + c.links.y; k++) {
        let f = faces[links[k]];
        let d = f.incidence.z;
        let positive = f.incidence.x == i;
        let other = select(f.incidence.x, f.incidence.y, positive);
        if other == OUTSIDE { continue; }
        let slope = (states[other].velocity.xyz - velocity) * f.measure.x * select(-f.measure.y, f.measure.y, positive);
        if SUBGRID_STRESS { weighted_inverse_distance[d] += f.measure.x * f.measure.y; }
        if positive {
            hi[d] += slope;
            a_hi[d] += f.measure.x;
        } else {
            lo[d] += slope;
            a_lo[d] += f.measure.x;
        }
    }
    a_lo = max(a_lo, vec3f(1e-30));
    a_hi = max(a_hi, vec3f(1e-30));
    states[i].gradient_x = vec4f(minmod(lo[0] / a_lo.x, hi[0] / a_hi.x), 0.);
    states[i].gradient_y = vec4f(minmod(lo[1] / a_lo.y, hi[1] / a_hi.y), 0.);
    states[i].gradient_z = vec4f(minmod(lo[2] / a_lo.z, hi[2] / a_hi.z), 0.);
    if SUBGRID_STRESS {
        let area = a_lo + a_hi;
        let g = mat3x3f((lo[0] + hi[0]) / area.x, (lo[1] + hi[1]) / area.y,
                        (lo[2] + hi[2]) / area.z);
        let bound = weighted_inverse_distance / area;
        if SMAGORINSKY_CS_SQUARED > 0. {
            states[i].subgrid_viscosity = smagorinsky_viscosity(g, c.width_inv_diagonal.xyz);
        } else {
            states[i].subgrid_viscosity = wale_viscosity(g, c.width_inv_diagonal.xyz);
        }
        states[i].subgrid_x = vec4f(g[0], bound.x);
        states[i].subgrid_y = vec4f(g[1], bound.y);
        states[i].subgrid_z = vec4f(g[2], bound.z);
    }
}

fn reconstruct(i: u32, point: vec3f) -> vec3f {
    let r = point - cells[i].center_volume.xyz;
    return states[i].velocity.xyz + r.x * states[i].gradient_x.xyz
        + r.y * states[i].gradient_y.xyz + r.z * states[i].gradient_z.xyz;
}

@compute @workgroup_size(64)
fn face_momentum(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.sizes.y { return; }
    let f = faces[id.x];
    let lo = f.incidence.x;
    let hi = f.incidence.y;
    var normal = face_state[id.x].normal;
    var a = vec3f(0.);
    var b = vec3f(0.);
    var advected = vec3f(0.);
    if lo == OUTSIDE {
        normal = params.boundary.x;
        a = vec3f(normal, 0., 0.);
        b = states[hi].velocity.xyz;
        advected = a;
    } else if hi == OUTSIDE {
        a = states[lo].velocity.xyz;
        b = a;
        advected = a;
    } else {
        a = states[lo].velocity.xyz;
        b = states[hi].velocity.xyz;
        if f.incidence.w != 0u {
            let d = f.incidence.z;
            var ray_lo = f.center.xyz;
            var ray_hi = f.center.xyz;
            ray_lo[d] = cells[lo].center_volume[d];
            ray_hi[d] = cells[hi].center_volume[d];
            a = reconstruct(lo,ray_lo);
            b = reconstruct(hi,ray_hi);
        }
        advected = clamp(reconstruct(select(hi, lo, normal >= 0.), f.center.xyz), min(a,b), max(a,b));
    }
    let diffusion = params.physical.y * f.measure.y;
    face_state[id.x].momentum = vec4f(f.measure.x * (normal * advected + diffusion * (a-b)), 0.);
}

@compute @workgroup_size(64)
fn cell_acceleration(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= params.sizes.x { return; }
    let c = cells[i];
    let volume = c.center_volume.w;
    let u = states[i].velocity.xyz;
    var transport = c.wall_conductance.xyz * u * params.physical.y;
    var conductance = max(c.wall_conductance.x, max(c.wall_conductance.y, c.wall_conductance.z));
    let normal_area = c.cut_normal_area.xyz;
    let a = length(normal_area);
    let h = c.width_inv_diagonal.xyz;
    if a > 1e-6 * max(h.x*h.y,max(h.y*h.z,h.x*h.z)) {
        let normal = normal_area / a;
        let tangent = u - normal * dot(u, normal);
        let distance = max(0.1 * min(h.x, min(h.y, h.z)), 0.5 * volume / a);
        let wall = a / distance;
        transport += params.physical.y * wall * tangent;
        conductance += 3. * wall;
    }
    for (var k = c.links.x; k < c.links.x + c.links.y; k++) {
        let f = faces[links[k]];
        transport += select(-1., 1., f.incidence.x == i) * face_state[links[k]].momentum.xyz;
        if f.incidence.y != OUTSIDE { conductance += f.measure.x * f.measure.y; }
    }
    states[i].acceleration = vec4f(-transport / volume, 0.);
    states[i].transport_diffusion = params.physical.y * conductance / volume;
}

@compute @workgroup_size(64)
fn predict_faces(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.sizes.y { return; }
    let f = faces[id.x];
    let lo = f.incidence.x;
    let hi = f.incidence.y;
    if lo == OUTSIDE {
        face_state[id.x].predicted = params.boundary.x;
        return;
    }
    if params.dual_edges > 0u {
        face_state[id.x].predicted = normal_old(id.x) + params.physical.x * dual_acceleration(id.x);
        return;
    }
    let d = f.incidence.z;
    var correction = states[lo].acceleration[d];
    if hi != OUTSIDE {
        correction = correction * f.measure.z + states[hi].acceleration[d] * f.measure.w;
    }
    face_state[id.x].predicted = face_state[id.x].normal + params.physical.x * correction;
}

// A fine face centre is tangentially offset from its coarse neighbour.
// Defer the tangential part of the pressure gradient using the accepted
// pressure. The normal solve remains symmetric and uses a single face flux.
@compute @workgroup_size(64)
fn interface_slopes(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= params.sizes.x { return; }
    let row = cells[i].links;
    let p = states[i].pressure;
    var slope = vec3f(0.);
    var measure = vec3f(0.);
    var transition = false;
    for (var k = row.x; k < row.x + row.y; k++) {
        let f = faces[links[k]];
        transition = transition || f.incidence.w > 0u;
        let positive = f.incidence.x == i;
        let other = select(f.incidence.x,f.incidence.y,positive);
        if other != OUTSIDE && f.incidence.w == 0u {
            let d = f.incidence.z;
            slope[d] += f.measure.x * f.measure.y * select(-1.,1.,positive) * (states[other].pressure - p);
            measure[d] += f.measure.x;
        }
    }
    if transition {
        let gradient = slope / max(measure,vec3f(1e-30));
        states[i].gradient_x.w = gradient.x;
        states[i].gradient_y.w = gradient.y;
        states[i].gradient_z.w = gradient.z;
    }
}

@compute @workgroup_size(64)
fn align_interface_pressure(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.sizes.y { return; }
    let face = faces[id.x];
    let coarse_side = face.incidence.w;
    if coarse_side == 0u { return; }
    let i = select(face.incidence.y,face.incidence.x,coarse_side == 1u);
    var tangent = face.center.xyz - cells[i].center_volume.xyz;
    tangent[face.incidence.z] = 0.;
    let gradient = vec3f(states[i].gradient_x.w,states[i].gradient_y.w,states[i].gradient_z.w);
    let correction = dot(tangent,gradient) * face.measure.y * select(-1.,1.,coarse_side == 1u);
    face_state[id.x].predicted += correction;
}

// Work in pressure-potential units dt/rho. The matrix is symmetric because
// it sums area/distance times pressure differences before dividing by volume.
fn pressure_action(i: u32, center: f32, search: bool, trial: bool) -> f32 {
    let row = cells[i].links;
    var result = 0.;
    for (var k = row.x; k < row.x + row.y; k++) {
        let f = faces[links[k]];
        if f.incidence.x == OUTSIDE { continue; }
        let other = select(f.incidence.x, f.incidence.y, f.incidence.x == i);
        var neighbor = 0.;
        if other != OUTSIDE {
            if search {
                neighbor = states[other].direction;
            } else if trial {
                neighbor = states[other].trial_pressure;
            } else {
                neighbor = states[other].pressure;
            }
        }
        result = fma(f.measure.x * f.measure.y, center - neighbor, result);
    }
    return result;
}

// Sum inner products and take the maximum local residual norm for CG.
fn combine(a: vec4f, b: vec4f, mode: u32) -> vec4f {
    if mode == 1u { return max(a,b); }
    if mode == 2u { return a+b; }
    return vec4f(a.x+b.x,max(a.y,b.y),a.z+b.z,max(a.w,b.w));
}

fn reduce(value: vec4f, lane: u32, mode: u32) -> vec4f {
    tile[lane] = value;
    workgroupBarrier();
    for (var stride = TILE / 2u; stride > 0u; stride /= 2u) {
        if lane < stride {
            let a = tile[lane];
            let b = tile[lane+stride];
            tile[lane] = combine(a,b,mode);
        }
        workgroupBarrier();
    }
    return tile[0];
}

fn reduce_groups(lane: u32, mode: u32) -> vec4f {
    var value = vec4f(0.);
    for (var k = lane; k < params.sizes.z; k += TILE) {
        value = combine(value,scratch[k],mode);
    }
    return reduce(value, lane, mode);
}

fn init_pressure(i: u32, group: u32, lane: u32, trial: bool) {
    var result = vec4f(0.);
    if i < params.sizes.x {
        let row = cells[i].links;
        var flow = 0.;
        for (var k = row.x; k < row.x + row.y; k++) {
            let f = faces[links[k]];
            flow = fma(select(-f.measure.x, f.measure.x, f.incidence.x == i), face_state[links[k]].predicted, flow);
        }
        let guess = select(states[i].pressure, states[i].trial_pressure, trial);
        let r = -flow - pressure_action(i, guess, false, trial);
        let conditioned = r * cells[i].width_inv_diagonal.w;
        if !trial { states[i].trial_pressure = guess; }
        states[i].residual = r;
        states[i].direction = conditioned;
        result = vec4f(r * conditioned, abs(r) / cells[i].center_volume.w, 0., 0.);
    }
    let sum = reduce(result, lane, 0u);
    if lane == 0u { scratch[group] = sum; }
}

@compute @workgroup_size(64)
fn pressure_start(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    init_pressure(id.x, group.x, lane, false);
}

@compute @workgroup_size(64)
fn restrict_pressure(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    var term = 0.;
    for (var k = gaussian[group.x] + 2u * lane; k < gaussian[group.x + 1u]; k += 2u * TILE) {
        term = fma(bitcast<f32>(gaussian[k + 1u]), states[gaussian[k]].residual, term);
    }
    let sum = reduce(vec4f(term, 0., 0., 0.), lane, 2u);
    if lane == 0u { scratch[params.sizes.z + 2u + group.x] = sum; }
}

@compute @workgroup_size(64)
fn solve_coarse_pressure(@builtin(local_invocation_index) lane: u32) {
    let n = params.sizes.w;
    let inverse = n + params.sizes.x + 2u;
    let rhs = params.sizes.z + 2u;
    var coefficient = 0.;
    if lane < n {
        for (var k = 0u; k < n; k++) {
            coefficient = fma(bitcast<f32>(gaussian[inverse + n * lane + k]), scratch[rhs + k].x, coefficient);
        }
    }
    let invalid = reduce(vec4f(select(0., 1., !finite(coefficient))), lane, 1u);
    if lane < n {
        scratch[rhs + n + lane] = vec4f(select(coefficient, 0., invalid.x > 0.), 0., 0., 0.);
    }
}

@compute @workgroup_size(64)
fn prolong_pressure(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= params.sizes.x { return; }
    let n = params.sizes.w;
    let row = n + 1u + i;
    let coefficients = params.sizes.z + 2u + n;
    var corrected = states[i].pressure;
    for (var k = gaussian[row]; k < gaussian[row + 1u]; k += 2u) {
        corrected = fma(bitcast<f32>(gaussian[k + 1u]), scratch[coefficients + gaussian[k]].x, corrected);
    }
    if finite(corrected) { states[i].trial_pressure = corrected; }
}

@compute @workgroup_size(64)
fn restart_pressure(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    init_pressure(id.x, group.x, lane, true);
}

@compute @workgroup_size(64)
fn start_cg(@builtin(local_invocation_index) lane: u32) {
    let sum = reduce_groups(lane, 0u);
    if lane == 0u {
        let proceed = sum.y > 0.6 * params.physical.w && sum.x > 0. && finite(sum.x);
        scratch[params.sizes.z] = vec4f(sum.x, 0., 0., select(0.,1.,proceed));
    }
}

@compute @workgroup_size(64)
fn apply_pressure(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    var term = 0.;
    let i = id.x;
    if i < params.sizes.x && scratch[params.sizes.z].w > 0. {
        let d = states[i].direction;
        let a = pressure_action(i, d, true, false);
        states[i].action = a;
        term = d * a;
    }
    let sum = reduce(vec4f(term,0.,0.,0.), lane, 0u);
    if lane == 0u { scratch[group.x] = sum; }
}

@compute @workgroup_size(64)
fn pressure_alpha(@builtin(local_invocation_index) lane: u32) {
    let sum = reduce_groups(lane, 0u);
    if lane == 0u {
        let s = scratch[params.sizes.z];
        if s.w > 0. && sum.x > 0. && finite(sum.x) {
            scratch[params.sizes.z].y = s.x / sum.x;
        } else {
            scratch[params.sizes.z].w = 0.;
        }
    }
}

@compute @workgroup_size(64)
fn step_pressure(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = id.x;
    let s = scratch[params.sizes.z];
    var term = vec4f(0.);
    if i < params.sizes.x && s.w > 0. {
        states[i].trial_pressure = fma(s.y, states[i].direction, states[i].trial_pressure);
        let r = fma(-s.y, states[i].action, states[i].residual);
        states[i].residual = r;
        term = vec4f(r*r*cells[i].width_inv_diagonal.w, abs(r)/cells[i].center_volume.w, 0., 0.);
    }
    let sum = reduce(term, lane, 0u);
    if lane == 0u { scratch[group.x] = sum; }
}

@compute @workgroup_size(64)
fn pressure_beta(@builtin(local_invocation_index) lane: u32) {
    let sum = reduce_groups(lane, 0u);
    if lane == 0u {
        let prior = scratch[params.sizes.z];
        let proceed = prior.w > 0. && sum.y > 0.6 * params.physical.w && sum.x > 0. && finite(sum.x);
        scratch[params.sizes.z] = vec4f(sum.x, 0., select(0.,sum.x / max(prior.x,1e-35),proceed), select(0.,1.,proceed));
    }
}

@compute @workgroup_size(64)
fn pressure_direction(@builtin(global_invocation_id) id: vec3u) {
    let s = scratch[params.sizes.z];
    if id.x < params.sizes.x && s.w > 0. {
        let z = cells[id.x].width_inv_diagonal.w * states[id.x].residual;
        states[id.x].direction = fma(s.z, states[id.x].direction, z);
    }
}

@compute @workgroup_size(64)
fn project_faces(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.sizes.y { return; }
    let f = faces[id.x];
    var projected = face_state[id.x].predicted;
    if f.incidence.x != OUTSIDE {
        var downstream = 0.;
        if f.incidence.y != OUTSIDE { downstream = states[f.incidence.y].trial_pressure; }
        projected = fma(f.measure.y, states[f.incidence.x].trial_pressure - downstream, projected);
    }
    face_state[id.x].corrected = projected;
}

@compute @workgroup_size(64)
fn check_leaves(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = id.x;
    var value = vec4f(0.);
    if i < params.sizes.x {
        let c = cells[i];
        var flux = 0.;
        var transport = 0.;
        var speed = 0.;
        var dual_cfl = 0.;
        var bad = !finite(states[i].trial_pressure * params.physical.z + params.boundary.y);
        for (var k = c.links.x; k < c.links.x + c.links.y; k++) {
            let f = faces[links[k]];
            let v = face_state[links[k]];
            bad = bad || !finite(v.corrected) || !finite(v.predicted);
            flux = fma(select(-f.measure.x,f.measure.x,f.incidence.x==i),v.corrected,flux);
            transport += f.measure.x * max(abs(v.normal),abs(v.corrected));
            speed = max(speed,abs(v.corrected));
            if params.dual_edges > 0u && f.incidence.x != OUTSIDE {
                let bound = dual_transport_bound(links[k]);
                bad = bad || !finite(bound);
                dual_cfl = max(dual_cfl, bound);
            }
        }
        let divergence = abs(flux) / c.center_volume.w;
        let cfl = params.physical.x * (0.5 * transport/c.center_volume.w + states[i].transport_diffusion);
        bad = bad || !finite(divergence) || !finite(cfl);
        value = vec4f(divergence,max(cfl,dual_cfl),speed,select(0.,1.,bad));
    }
    let largest = reduce(value, lane, 1u);
    if lane == 0u {scratch[group.x] = largest;}
}

@compute @workgroup_size(64)
fn check_maximum(@builtin(local_invocation_index) lane: u32) {
    // The following slot is reserved for checks. PCG's scalars survive retries.
    let largest = reduce_groups(lane, 1u);
    if lane == 0u {scratch[params.sizes.z+1u] = largest;}
}

@compute @workgroup_size(64)
fn accept_step(@builtin(global_invocation_id) id: vec3u) {
    if id.x < params.sizes.x {states[id.x].pressure = states[id.x].trial_pressure;}
    if id.x < params.sizes.y {face_state[id.x].normal = face_state[id.x].corrected;}
}

@compute @workgroup_size(64)
fn snapshot(@builtin(global_invocation_id) id: vec3u) {
    if id.x < params.sizes.x {
        let pressure = states[id.x].pressure * params.physical.z + params.boundary.y;
        scratch[id.x] = vec4f(interpolate_velocity(id.x, false), pressure);
    }
}

@compute @workgroup_size(64)
fn port_fluxes(@builtin(local_invocation_index) lane: u32) {
    var term = vec4f(0.);
    for (var k = lane; k < params.sizes.y; k += TILE) {
        let f = faces[k];
        if f.incidence.x == OUTSIDE || f.incidence.y == OUTSIDE {
            let q = f.measure.x * face_state[k].normal;
            let inlet = f.incidence.x == OUTSIDE;
            let c = select(f.incidence.x, f.incidence.y, inlet);
            let p = f.measure.x * (states[c].pressure * params.physical.z + params.boundary.y);
            term += select(vec4f(0.,0.,q,p),vec4f(q,p,0.,0.),inlet);
        }
    }
    let sum = reduce(term, lane, 2u);
    if lane == 0u {scratch[0] = sum;}
}

// The compact cut-momentum graph shares one flux record between its two
// incident control volumes. Geometry and dynamic edge results share a buffer.
fn normal_old(id: u32) -> f32 {
    return select(face_state[id].normal, params.boundary.x, faces[id].incidence.x == OUTSIDE);
}

fn reconstruct_face_component(face: u32, point: vec3f) -> f32 {
    let f = faces[face];
    let value = normal_old(face);
    let cell = select(f.incidence.y, f.incidence.x, value >= 0.);
    if cell == OUTSIDE {
        return value;
    }
    let d = f.incidence.z;
    let state = states[cell];
    let gradient = vec3f(state.gradient_x[d], state.gradient_y[d], state.gradient_z[d]);
    return value + dot(gradient, point - f.center.xyz);
}

fn dual_mass(edge: u32, corrected: bool) -> f32 {
    var mass = 0.;
    for (var k = dual[edge + 3u]; k < dual[edge + 3u] + dual[edge + 4u]; k++) {
        let term = dual[2u] + 2u*k;
        let f = dual[term];
        let speed = select(normal_old(f), face_state[f].corrected, corrected);
        mass = fma(bitcast<f32>(dual[term + 1u]), speed, mass);
    }
    return mass;
}

fn dual_face_location(face: u32) -> u32 {
    return dual[3u] + DUAL_STATE_WORDS * params.dual_edges + 4u * face;
}

fn dual_edge_location(edge: u32) -> u32 {
    return dual_face_location(params.sizes.y) + 4u * edge;
}

fn dual_point(location: u32) -> vec3f {
    return bitcast<vec3f>(vec3u(dual[location], dual[location + 1u], dual[location + 2u]));
}

// @entry Fit a gradient from the neighbouring open faces of this component.
// The existing face momentum buffer is scratch until dual_flux has read it.
@compute @workgroup_size(64)
fn dual_slopes(@builtin(global_invocation_id) id: vec3u) {
    let face = id.x;
    if face >= params.sizes.y || dual[dual_face_location(face) + 3u] == 0u { return; }
    let p = dual_point(dual_face_location(face));
    let value = normal_old(face);
    let row = 4u + 4u * face;
    let first = dual[0u] + dual[row + 2u];
    var gram = mat3x3f();
    var rhs = vec3f(0.);
    for (var i = first; i < first + dual[row + 3u]; i++) {
        let link = dual[i];
        let e = link / 2u;
        let edge = dual[1u] + DUAL_RECORD_WORDS * e;
        let other = dual[edge + (1u - (link & 1u))];
        if other == OUTSIDE { continue; }
        let delta = dual_point(dual_face_location(other)) - p;
        let distance2 = dot(delta, delta);
        if distance2 <= 1e-12 { continue; }
        let t = bitcast<f32>(dual[dual_edge_location(e) + 3u]) * delta / distance2;
        gram += mat3x3f(delta.x * t, delta.y * t, delta.z * t);
        rhs += (normal_old(other) - value) * t;
    }
    let x = cross(gram[1], gram[2]);
    let det = dot(gram[0], x);
    var gradient = vec3f(0.);
    if det > max(1e-35, 1e-6 * gram[0].x * gram[1].y * gram[2].z) {
        gradient = vec3f(dot(x, rhs), dot(cross(gram[2], gram[0]), rhs),
                         dot(cross(gram[0], gram[1]), rhs)) / det;
    }
    face_state[face].momentum = vec4f(gradient, 0.);
}

// Cell rates are unlimited for the closure. The donor limiter applies to
// advection only. At a cut wall or tunnel boundary no SGS traction is added.
fn subgrid_sample(cell: u32, component: u32, direction: u32) -> vec4f {
    if cell == OUTSIDE { return vec4f(0.); }
    let s = states[cell];
    let gradient = array<vec4f, 3>(s.subgrid_x, s.subgrid_y, s.subgrid_z);
    return vec4f(s.subgrid_viscosity, gradient[component][direction], gradient[component].w, 1.);
}

fn subgrid_face_sample(face: u32, component: u32, direction: u32) -> vec4f {
    let cells_at_face = faces[face].incidence.xy;
    let sum = subgrid_sample(cells_at_face.x, component, direction)
        + subgrid_sample(cells_at_face.y, component, direction);
    return sum / sum.w;
}

// Return the outward SGS momentum flux and half the absolute frozen row
// coefficient sum. Every dual face contributes once with opposite signs.
fn subgrid_edge(edge: u32, lo: u32, hi: u32, difference: f32) -> vec2f {
    let component = faces[lo].incidence.z;
    let direction = dual[edge + 5u] >> 1u;
    let area = bitcast<f32>(dual[edge + 6u]);
    let conductance = bitcast<f32>(dual[edge + 2u]);
    let sample = 0.5 * (subgrid_face_sample(lo, component, direction)
                       + subgrid_face_sample(hi, component, direction));
    let eta = sample.x;
    if component == direction {
        return 2. * eta * conductance * vec2f(difference, 1.);
    }
    return eta * vec2f(conductance * difference - area * sample.y,
                      conductance + area * sample.z);
}

@compute @workgroup_size(64)
fn dual_flux(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.dual_edges { return; }
    let edge = dual[1u] + DUAL_RECORD_WORDS*id.x;
    let lo = dual[edge];
    let hi = dual[edge + 1u];
    var a = 0.;
    var b = 0.;
    if lo != OUTSIDE { a = normal_old(lo); }
    if hi != OUTSIDE { b = normal_old(hi); }
    let outlet = (dual[edge + 5u] & 1u) != 0u;
    if outlet { b = a; }
    let mass = dual_mass(edge, false);
    let diffusion = params.physical.y * bitcast<f32>(dual[edge + 2u]);
    var advected = select(b, a, mass >= 0.);
    if (params.reserved & 1u) != 0u && lo != OUTSIDE && hi != OUTSIDE && !outlet {
        let point = 0.5 * (faces[lo].center.xyz + faces[hi].center.xyz);
        advected = select(
            reconstruct_face_component(hi, point),
            reconstruct_face_component(lo, point),
            mass >= 0.
        );
        advected = clamp(advected, min(a, b), max(a, b));
    }
    if CUT_CENTROIDS && lo != OUTSIDE && hi != OUTSIDE && !outlet {
        let donor = select(hi, lo, mass >= 0.);
        let location = dual_face_location(donor);
        if dual[location + 3u] != 0u {
            let displacement = dual_point(dual_edge_location(id.x)) - dual_point(location);
            let reconstructed = advected + dot(face_state[donor].momentum.xyz, displacement);
            advected = clamp(reconstructed, min(a, b), max(a, b));
        }
    }
    if CUT_TRANSPORT_CORRECTION {
        let first = dual[3u] + DUAL_STATE_WORDS * params.dual_edges;
        let coordinate = bitcast<f32>(dual[first + id.x]);
        if coordinate > 0. {
            // Move from the donor toward the shared transverse panel, retaining
            // at least half of the symmetric upwind dissipation.
            let forward = mass >= 0.;
            let blend = min(0.25, 0.5 * select(1. - coordinate, coordinate, forward));
            advected = clamp(mix(advected, select(a, b, forward), blend), min(a, b), max(a, b));
        }
    }
    let offset = dual[3u] + DUAL_STATE_WORDS*id.x;
    var flux = fma(mass, advected, diffusion * (a - b));
    if SUBGRID_STRESS {
        var sgs = vec2f(0.);
        if lo != OUTSIDE && hi != OUTSIDE && !outlet { sgs = subgrid_edge(edge, lo, hi, a - b); }
        flux += sgs.x;
        dual[offset + 2u] = bitcast<u32>(sgs.y);
    }
    dual[offset] = bitcast<u32>(flux);
}

@compute @workgroup_size(64)
fn dual_bound(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.dual_edges { return; }
    let edge = dual[1u] + DUAL_RECORD_WORDS*id.x;
    let old = dual_mass(edge, false);
    let projected = dual_mass(edge, true);
    let bound = select(abs(old) + abs(projected), max(abs(old), abs(projected)), finite(old) && finite(projected));
    dual[dual[3u] + DUAL_STATE_WORDS*id.x + 1u] = bitcast<u32>(bound);
}

fn dual_acceleration(id: u32) -> f32 {
    let row = 4u + 4u*id;
    let start = dual[0u] + dual[row + 2u];
    var flux = params.physical.y * bitcast<f32>(dual[row + 1u]) * normal_old(id);
    for (var k = start; k < start + dual[row + 3u]; k++) {
        let entry = dual[k];
        let edge_flux = bitcast<f32>(dual[dual[3u] + DUAL_STATE_WORDS*(entry / 2u)]);
        flux += select(edge_flux, -edge_flux, entry % 2u != 0u);
    }
    return -flux * bitcast<f32>(dual[row]);
}

fn dual_transport_bound(id: u32) -> f32 {
    let row = 4u + 4u*id;
    let start = dual[0u] + dual[row + 2u];
    var mass = 0.;
    var diffusion = bitcast<f32>(dual[row + 1u]);
    var sgs = 0.;
    for (var k = start; k < start + dual[row + 3u]; k++) {
        let e = dual[k] / 2u;
        let offset = dual[3u] + DUAL_STATE_WORDS*e;
        mass += bitcast<f32>(dual[offset + 1u]);
        diffusion += bitcast<f32>(dual[dual[1u] + DUAL_RECORD_WORDS*e + 2u]);
        if SUBGRID_STRESS { sgs += bitcast<f32>(dual[offset + 2u]); }
    }
    return params.physical.x * (mass + params.physical.y * diffusion + sgs) * bitcast<f32>(dual[row]);
}
