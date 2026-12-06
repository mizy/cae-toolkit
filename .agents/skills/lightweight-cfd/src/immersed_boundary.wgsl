// Use scalar storage for the MAC buffer so distinct invocations can write
// different components of the same cell without a vector read-modify-write.
@group(0) @binding(0) var<storage,read_write> predicted: array<f32>;
@group(0) @binding(1) var<storage,read> marker_rows: array<vec4u>;
@group(0) @binding(2) var<storage,read> marker_entries: array<vec2u>;
@group(0) @binding(3) var<storage,read> face_rows: array<vec4u>;
@group(0) @binding(4) var<storage,read> face_entries: array<vec2u>;
@group(0) @binding(5) var<storage,read_write> impulses: array<f32>;
@group(0) @binding(6) var<storage,read_write> pixels: array<vec4f>;

const GROUP_SIZE = 64u;
var<workgroup> partials: array<vec2f, GROUP_SIZE>;

fn reduce_impulse(lane: u32, impulse: vec2f) {
    partials[lane] = impulse;
    workgroupBarrier();
    for (var stride = GROUP_SIZE / 2u; stride > 0u; stride /= 2u) {
        if (lane < stride) { partials[lane] += partials[lane + stride]; }
        workgroupBarrier();
    }
}

// @entry Interpolate the provisional velocity at each stationary wall marker.
@compute @workgroup_size(GROUP_SIZE)
fn wall_impulse(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&marker_rows)) { return; }
    let row = marker_rows[id.x];
    var wall_velocity = 0.;
    for (var i = row.x; i < row.y; i += 1u) {
        let entry = marker_entries[i];
        wall_velocity += bitcast<f32>(entry.y) * predicted[entry.x];
    }
    impulses[id.x] = -bitcast<f32>(row.z) * wall_velocity;
}

// @entry Spread the transpose of interpolation. Each MAC component has one
// writer. Also reduce its applied fluid impulse, including both sides of the wall.
@compute @workgroup_size(GROUP_SIZE)
fn spread_impulse(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3u,
) {
    var fluid = vec2f(0.);
    if (id.x < arrayLength(&face_rows)) {
        let row = face_rows[id.x];
        var impulse = 0.;
        for (var i = row.y; i < row.z; i += 1u) {
            let entry = face_entries[i];
            impulse += bitcast<f32>(entry.y) * impulses[entry.x];
        }
        let inv_volume = bitcast<f32>(row.w);
        let prior = predicted[row.x];
        let next = prior + inv_volume * impulse;
        predicted[row.x] = next;
        let axis = row.x % 4u;
        if (axis < 2u) { fluid[axis] = (next - prior) / inv_volume; }
    }
    reduce_impulse(lane, fluid);
    if (lane == 0u) {
        let offset = arrayLength(&marker_rows) + 2u * group.x;
        impulses[offset] = partials[0].x;
        impulses[offset + 1u] = partials[0].y;
    }
}

// @entry Record the equal and opposite wall reaction in N per metre of span.
@compute @workgroup_size(GROUP_SIZE)
fn summarize_reaction(@builtin(local_invocation_index) lane: u32) {
    var fluid = vec2f(0.);
    for (var i = lane; i < FACE_GROUPS; i += GROUP_SIZE) {
        let offset = arrayLength(&marker_rows) + 2u * i;
        fluid += vec2f(impulses[offset], impulses[offset + 1u]);
    }
    reduce_impulse(lane, fluid);
    if (lane == 0u) {
        pixels[FORCE_INDEX] = vec4f(-REACTION_PER_IMPULSE * partials[0], 0., 0.);
    }
}
