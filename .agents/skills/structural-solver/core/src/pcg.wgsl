struct Size { n: u32, stride: u32, groups: u32, padding: u32 }
@group(0) @binding(0) var<storage, read> rows: array<u32>;
@group(0) @binding(1) var<storage, read> cols: array<u32>;
@group(0) @binding(2) var<storage, read> vals: array<f32>;
// Packed x, r, p, A*p; scalar rr, alpha, beta, active, iterations.
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> s: array<f32>;
@group(0) @binding(5) var<uniform> size: Size;
@group(0) @binding(6) var<storage, read_write> sums: array<f32>;
var<workgroup> partial: array<f32, 128>;
var<workgroup> running: bool;

fn is_active(lane: u32) -> bool {
    if lane == 0u {
        running = s[3] == 1.0;
    }
    return workgroupUniformLoad(&running);
}

fn reduce(lane: u32, value: f32) -> f32 {
    partial[lane] = value;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        if lane < stride {
            partial[lane] += partial[lane + stride];
        }
        workgroupBarrier();
    }
    return partial[0];
}

fn group_sum(lane: u32) -> f32 {
    var value = 0.0;
    for (var i = lane; i < size.groups; i += 128u) {
        value += sums[i];
    }
    return reduce(lane, value);
}

@compute @workgroup_size(128)
fn spmv(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if !is_active(lane) { return; }
    let i = id.x + id.y * size.stride;
    var dot = 0.0;
    if i < size.n {
        var value = 0.0;
        for (var j = rows[i]; j < rows[i + 1u]; j++) {
            value += vals[j] * v[2u * size.n + cols[j]];
        }
        v[3u * size.n + i] = value;
        dot = v[2u * size.n + i] * value;
    }
    let sum = reduce(lane, dot);
    if lane == 0u {
        sums[group.x + group.y * (size.stride / 128u)] = sum;
    }
}

@compute @workgroup_size(128)
fn alpha(@builtin(local_invocation_index) lane: u32) {
    if !is_active(lane) { return; }
    let curvature = group_sum(lane);
    if lane == 0u {
        if curvature <= 0.0 {
            s[3] = -1.0;
        } else {
            s[1] = s[0] / curvature;
            s[4] += 1.0;
        }
    }
}

@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) id: vec3<u32>,
          @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if !is_active(lane) { return; }
    let i = id.x + id.y * size.stride;
    var dot = 0.0;
    if i < size.n {
        v[i] += s[1] * v[2u * size.n + i];
        let residual = v[size.n + i] - s[1] * v[3u * size.n + i];
        v[size.n + i] = residual;
        dot = residual * residual;
    }
    let sum = reduce(lane, dot);
    if lane == 0u {
        sums[group.x + group.y * (size.stride / 128u)] = sum;
    }
}

@compute @workgroup_size(128)
fn beta(@builtin(local_invocation_index) lane: u32) {
    if !is_active(lane) { return; }
    let norm_squared = group_sum(lane);
    if lane == 0u {
        s[2] = norm_squared / s[0];
        s[0] = norm_squared;
        if norm_squared < 1e-8 { s[3] = 0.0; }
    }
}

@compute @workgroup_size(128)
fn direction(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * size.stride;
    if i >= size.n || s[3] != 1.0 { return; }
    v[2u * size.n + i] = v[size.n + i] + s[2] * v[2u * size.n + i];
}
