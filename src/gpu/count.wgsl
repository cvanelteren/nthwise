// Each workgroup handles one query. A match in the first position is
// guaranteed by the candidate range. Check the two remaining positions.
struct Query {
    start: u32, end: u32,
    y0: u32, y1: u32,
    z0: u32, z1: u32,
}
@group(0) @binding(0) var<storage, read> queries: array<Query>;
@group(0) @binding(1) var<storage, read> points: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> counts: array<vec2<u32>>;
var<workgroup> partial: array<vec2<u32>, 64>;

@compute @workgroup_size(64)
fn count(@builtin(workgroup_id) group: vec3<u32>,
         @builtin(num_workgroups) grid: vec3<u32>,
         @builtin(local_invocation_index) lane: u32) {
    let i = group.x + group.y * grid.x;
    if i >= arrayLength(&queries) { return; }
    let q = queries[i];
    var acc = vec2<u32>(0u);
    for (var j = q.start + lane; j < q.end; j += 64u) {
        let p = points[j];
        // Unsigned subtraction wraps below the lower bound. Thus
        // rank - low < high - low tests low <= rank < high.
        let second = u32(p.x - q.y0 < q.y1 - q.y0);
        let third = u32(p.y - q.z0 < q.z1 - q.z0);
        acc += vec2<u32>(second, second & third);
    }
    partial[lane] = acc;
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        workgroupBarrier();
        if lane < stride { partial[lane] += partial[lane + stride]; }
    }
    if lane == 0u { counts[i] = partial[0]; }
}
