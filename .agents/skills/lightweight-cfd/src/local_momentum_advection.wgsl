// Shared reconstruction for the local MAC momentum kernels.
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
    var low = value;
    var high = value;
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
        let neighbour = normal_old(other);
        rhs += (neighbour - value) * t;
        if LINEAR_UPWIND {
            low = min(low, neighbour);
            high = max(high, neighbour);
        }
    }
    var gradient = vec3f(0.);
    if PLANAR_MOMENTUM {
        let a = gram[0].x;
        let b = gram[1].x;
        let c = gram[1].y;
        let det = a*c - b*b;
        if det > max(1e-35, 1e-6*a*c) {
            gradient = vec3f((c*rhs.x-b*rhs.y)/det, (a*rhs.y-b*rhs.x)/det, 0.);
        }
    } else {
        let x = cross(gram[1], gram[2]);
        let det = dot(gram[0], x);
        if det > max(1e-35, 1e-6 * gram[0].x * gram[1].y * gram[2].z) {
            gradient = vec3f(dot(x, rhs), dot(cross(gram[2], gram[0]), rhs),
                             dot(cross(gram[0], gram[1]), rhs)) / det;
        }
    }
    if LINEAR_UPWIND {
        // Limit one donor gradient across all outgoing panels.
        var limiter = 1.;
        for (var i = first; i < first + dual[row + 3u]; i++) {
            let e = dual[i] / 2u;
            let record = dual[1u] + DUAL_RECORD_WORDS * e;
            if dual[record] == OUTSIDE || dual[record + 1u] == OUTSIDE { continue; }
            let location = dual_edge_location(e);
            if bitcast<f32>(dual[location + 3u]) <= 0. { continue; }
            let increment = dot(gradient, dual_point(location) - p);
            if increment > 0. { limiter = min(limiter, (high - value) / increment); }
            if increment < 0. { limiter = min(limiter, (low - value) / increment); }
        }
        gradient *= clamp(limiter, 0., 1.);
    }
    face_state[face].momentum = vec4f(gradient, 0.);
}

// @entry Reconstruct the transported velocity at one shared momentum panel.
fn reconstruct_dual_transport(edge: u32, lo: u32, hi: u32, a: f32, b: f32,
                              mass: f32, donor_value: f32) -> f32 {
    let panel = dual_edge_location(edge);
    // An internal mass exchange may have no physical quadrature panel.
    if bitcast<f32>(dual[panel + 3u]) <= 0. { return donor_value; }
    let point = dual_point(panel);
    if CENTERED_MOMENTUM {
        let left = dual_point(dual_face_location(lo));
        let segment = dual_point(dual_face_location(hi)) - left;
        let length2 = dot(segment, segment);
        if length2 <= 1e-12 { return donor_value; }
        let weight = clamp(dot(point - left, segment) / length2, 0., 1.);
        return mix(a, b, weight);
    }

    let donor = select(hi, lo, mass >= 0.);
    let location = dual_face_location(donor);
    if dual[location + 3u] == 0u { return donor_value; }
    let reconstructed = donor_value + dot(face_state[donor].momentum.xyz, point - dual_point(location));
    // The old near-wall option limits each face against its two endpoints.
    // Linear upwind uses the donor's already-limited full stencil.
    return select(clamp(reconstructed, min(a, b), max(a, b)), reconstructed, LINEAR_UPWIND);
}
