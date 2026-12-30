// Exactly one full 64-lane subgroup. Keep the portable kernel's FP32
// addition order for lane zero, including the cross-half sum first.
fn reduce(lane: u32, sum: vec2f) -> vec2f {
    var value = sum;
    for (var n = 32u; n > 0u; n >>= 1u) {
        value += subgroupShuffleXor(value, n);
    }
    return value;
}

fn reduce_four(lane: u32, sum: vec4f) -> vec4f {
    var value = sum;
    for (var n = 32u; n > 0u; n >>= 1u) {
        value += subgroupShuffleXor(value, n);
    }
    return value;
}

fn reduce_gate(lane: u32, gate: vec4f, up: vec4f) -> mat2x4f {
    return mat2x4f(reduce_four(lane, gate), reduce_four(lane, up));
}
