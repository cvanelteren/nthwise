// Subgroup-accelerated variant of count.wgsl for adapters with
// Features::SUBGROUP and min_subgroup_size >= 32 (NVIDIA warp32,
// Apple Metal SIMD-group32, AMD wave32/64). Eliminates workgroup
// shared memory and barriers via hardware subgroupAdd reductions.
enable subgroups;

@group(0) @binding(0) var<storage, read> q_range: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> q_y: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> q_z: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> cand_y: array<u32>;
@group(0) @binding(4) var<storage, read> cand_z: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_short: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_long: array<u32>;

@compute @workgroup_size(32)
fn count(@builtin(workgroup_id) group: vec3<u32>,
         @builtin(num_workgroups) grid: vec3<u32>,
         @builtin(local_invocation_index) lane: u32) {
    let i = group.x + group.y * grid.x;
    if i >= arrayLength(&q_range) { return; }

    let range = q_range[i];
    let y_iv = q_y[i];
    let z_iv = q_z[i];
    let y0 = y_iv.x;
    let y_span = y_iv.y;
    let z0 = z_iv.x;
    let z_span = z_iv.y;

    var acc_s = 0u;
    var acc_l = 0u;
    var j = range.x + lane;
    let end = range.y;
    while j + 32u < end {
        let s0 = u32(cand_y[j] - y0 < y_span);
        let l0 = s0 & u32(cand_z[j] - z0 < z_span);
        let j1 = j + 32u;
        let s1 = u32(cand_y[j1] - y0 < y_span);
        let l1 = s1 & u32(cand_z[j1] - z0 < z_span);
        acc_s += s0 + s1;
        acc_l += l0 + l1;
        j += 64u;
    }
    if j < end {
        let s0 = u32(cand_y[j] - y0 < y_span);
        let l0 = s0 & u32(cand_z[j] - z0 < z_span);
        acc_s += s0;
        acc_l += l0;
    }

    let sum_s = subgroupAdd(acc_s);
    let sum_l = subgroupAdd(acc_l);
    if lane == 0u {
        out_short[i] = sum_s;
        out_long[i] = sum_l;
    }
}
