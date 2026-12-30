// One 64-lane workgroup per result. Only lane zero publishes a value.
var<workgroup> partial: array<vec2f, 64>;
fn reduce(lane: u32, sum: vec2f) -> vec2f {
    partial[lane] = sum;
    for (var n = 32u; n > 0u; n >>= 1u) {
        workgroupBarrier();
        if lane < n {
            partial[lane] += partial[lane+n];
        }
    }
    return partial[lane];
}

var<workgroup> pair_partial: array<vec4f, 64>;
fn reduce_four(lane: u32, sum: vec4f) -> vec4f {
    pair_partial[lane] = sum;
    for (var n = 32u; n > 0u; n >>= 1u) {
        workgroupBarrier();
        if lane < n {
            pair_partial[lane] += pair_partial[lane+n];
        }
    }
    return pair_partial[lane];
}

var<workgroup> up_partial: array<vec4f, 64>;
fn reduce_gate(lane: u32, gate: vec4f, up: vec4f) -> mat2x4f {
    pair_partial[lane] = gate;
    up_partial[lane] = up;
    for (var n = 32u; n > 0u; n >>= 1u) {
        workgroupBarrier();
        if lane < n {
            pair_partial[lane] += pair_partial[lane+n];
            up_partial[lane] += up_partial[lane+n];
        }
    }
    return mat2x4f(pair_partial[lane], up_partial[lane]);
}
