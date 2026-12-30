// GGUF bytes stay packed. One workgroup owns one row and route, and reduces
// deterministically without depending on a particular subgroup size.
struct Job {
    base: vec4u, // gate, up, down byte offsets, first route
    kind: vec4u,
}
var<push_constant> job: Job;
@group(0) @binding(0) var<storage, read> weights: array<u32>;
struct Panel {
    routes: array<u32, 512>, // aligned byte offset | (token * 8 + router rank)
    values: array<f32>,
}
@group(0) @binding(1) var<storage, read_write> panel: Panel;

const hidden = 2048u;
const width = 512u;
const route_mask = 511u;
const middle = 64u * hidden;
const output = middle + 512u * width;
const iq4 = array<i32, 16>(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);

fn byte(p: u32) -> u32 {
    return (weights[p >> 2u] >> (8u * (p & 3u))) & 255u;
}
fn half_at(p: u32) -> f32 {
    return unpack2x16float(weights[p >> 2u])[(p >> 1u) & 1u];
}

fn value(base: u32, kind: u32, index: u32) -> f32 {
    if kind == 8u { // Q8_0: 32 signed codes follow the FP16 scale.
        let p = base + 34u * (index / 32u);
        return half_at(p) * f32(i32(byte(p + 2u + index % 32u) ^ 128u) - 128);
    }
    let block = index / 256u;
    let g = (index / 32u) & 7u;
    let i = index & 31u;
    if kind == 23u { // IQ4_XS
        let p = base + 136u * block;
        let hi = (byte(p+2u+g/4u) >> (2u*(g%4u))) & 3u;
        let lo = (byte(p+4u+g/2u) >> (4u*(g%2u))) & 15u;
        let scale = half_at(p) * f32(i32(lo + 16u*hi) - 32);
        let q = (byte(p+8u+16u*g+i%16u) >> (4u*(i/16u))) & 15u;
        return scale * f32(iq4[q]);
    }
    if kind == 14u { // Q6_K: odd blocks start two bytes into a word.
        let p = base + 210u * block;
        let hi = (byte(p+128u+32u*(g/4u)+i) >> (2u*(g%4u))) & 3u;
        let lo = (byte(p+64u*(g/4u)+32u*(g%2u)+i) >> (4u*((g/2u)%2u))) & 15u;
        let subscale = i32(byte(p+192u+2u*g+i/16u) ^ 128u) - 128;
        return half_at(p+208u) * f32(subscale) * f32(i32(lo + 16u*hi) - 32);
    }
    // Q4_K and Q5_K have the same affine scales and minima.
    let size = select(144u, 176u, kind == 13u);
    let p = base + size * block;
    let a = byte(p+4u+g%4u);
    let b = byte(p+8u+g%4u);
    let c = byte(p+12u+g%4u);
    let scale = select(a & 63u, (c & 15u) | ((a >> 6u) << 4u), g >= 4u);
    let bias = select(b & 63u, (c >> 4u) | ((b >> 6u) << 4u), g >= 4u);
    var q = (byte(p+size-128u+32u*(g/2u)+i) >> (4u*(g%2u))) & 15u;
    if kind == 13u {
        q |= ((byte(p+16u+i) >> g) & 1u) << 4u;
    }
    let dm = unpack2x16float(weights[p >> 2u]);
    return dm.x * f32(scale) * f32(q) - dm.y * f32(bias);
}

// Decode each 256-column block once per lane. Scalar and two-way
// routes are common during generation and in partial expert panels.
fn lane_weights(base: u32, kind: u32, k: u32, lane: u32) -> vec4f {
    if kind == 12u {
        return q4_lane(base, k / 256u, lane);
    }
    return vec4f(value(base, kind, k), value(base, kind, k+64u),
                 value(base, kind, k+128u), value(base, kind, k+192u));
}

@compute @workgroup_size(64)
fn gate_up(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let packed = panel.routes[job.base.w+id.y];
    let route = packed & route_mask;
    let offset = packed & ~route_mask;
    var sum = vec2f(0.0);
    for (var i = lane; i < hidden; i += 256u) {
        let k = hidden*id.x+i;
        let g = lane_weights(offset + job.base.x, job.kind.x, k, lane);
        let u = lane_weights(offset + job.base.y, job.kind.y, k, lane);
        for (var j = 0u; j < 4u; j++) {
            let column = i + 64u*j;
            sum += vec2f(g[j], u[j]) * panel.values[(route/8u)*hidden+column];
        }
    }
    let gu = reduce(lane, sum);
    if lane == 0u {
        panel.values[middle+route*width+id.x] = (gu.x * (1.0/(1.0+exp(-gu.x)))) * gu.y;
    }
}

@compute @workgroup_size(64)
fn down(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let packed = panel.routes[job.base.w+id.y];
    let route = packed & route_mask;
    let offset = packed & ~route_mask;
    var sum = 0.0;
    for (var i = lane; i < width; i += 256u) {
        let k = width*id.x+i;
        let w = lane_weights(offset + job.base.z, job.kind.z, k, lane);
        for (var j = 0u; j < 4u; j++) {
            let column = i + 64u*j;
            sum += w[j] * panel.values[middle+route*width+column];
        }
    }
    let result = reduce(lane, vec2f(sum, 0.0));
    if lane == 0u {
        panel.values[output+route*hidden+id.x] = result.x;
    }
}

// Down projections are now complete for all cache waves. Reuse the input
// rows for the ordered rank sum so only one vector travels back per token.
@compute @workgroup_size(64)
fn combine(@builtin(global_invocation_id) id: vec3u) {
    let gains = output + 512u * hidden;
    let first = id.y * 8u;
    var sum = 0.0;
    for (var rank = 0u; rank < 8u; rank++) {
        let r = first + rank;
        sum += panel.values[gains+r] * panel.values[output+r*hidden+id.x];
    }
    panel.values[id.y*hidden+id.x] = sum;
}

// Two inputs selecting the same expert share a packed-weight read. Keep
// the scalar path's 64-lane reduction tree for each independent product.
@compute @workgroup_size(64)
fn gate_pair(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let packed = panel.routes[job.base.w+id.y*2u];
    let a = packed & route_mask;
    let b = panel.routes[job.base.w+id.y*2u+1u] & route_mask;
    let offset = packed & ~route_mask;
    var sum = vec4f(0.0);
    for (var i = lane; i < hidden; i += 256u) {
        let k = hidden*id.x+i;
        let g = lane_weights(offset + job.base.x, job.kind.x, k, lane);
        let u = lane_weights(offset + job.base.y, job.kind.y, k, lane);
        for (var j = 0u; j < 4u; j++) {
            let column = i + 64u*j;
            let products = vec2f(g[j], u[j]);
            sum += vec4f(products * panel.values[(a/8u)*hidden+column], products * panel.values[(b/8u)*hidden+column]);
        }
    }
    let gu = reduce_four(lane, sum);
    if lane == 0u {
        panel.values[middle+a*width+id.x] = (gu.x * (1.0/(1.0+exp(-gu.x)))) * gu.y;
        panel.values[middle+b*width+id.x] = (gu.z * (1.0/(1.0+exp(-gu.z)))) * gu.w;
    }
}

@compute @workgroup_size(64)
fn down_pair(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let packed = panel.routes[job.base.w+id.y*2u];
    let a = packed & route_mask;
    let b = panel.routes[job.base.w+id.y*2u+1u] & route_mask;
    let offset = packed & ~route_mask;
    var sum = vec2f(0.0);
    for (var i = lane; i < width; i += 256u) {
        let k = width*id.x+i;
        let w = lane_weights(offset + job.base.z, job.kind.z, k, lane);
        for (var j = 0u; j < 4u; j++) {
            let column = i + 64u*j;
            sum += w[j] * vec2f(panel.values[middle+a*width+column], panel.values[middle+b*width+column]);
        }
    }
    let result = reduce(lane, sum);
    if lane == 0u {
        panel.values[output+a*hidden+id.x] = result.x;
        panel.values[output+b*hidden+id.x] = result.y;
    }
}

// Four routes into the same expert. Each lane reads a weight once, then
// accumulates four independent products in the original scalar order.
fn four_routes(y: u32) -> vec4u {
    let r = y * 4u;
    return vec4u(panel.routes[job.base.w+r], panel.routes[job.base.w+r+1u], panel.routes[job.base.w+r+2u], panel.routes[job.base.w+r+3u]) & vec4u(route_mask);
}
fn four_inputs(indices: vec4u) -> vec4f {
    return vec4f(panel.values[indices.x], panel.values[indices.y], panel.values[indices.z], panel.values[indices.w]);
}

// In a Q4_K block a lane uses columns lane, lane+64, lane+128 and
// lane+192. Load the shared scale header once for all four products.
fn q4_lane(base: u32, block: u32, lane: u32) -> vec4f {
    let word = (base >> 2u) + 36u * block;
    let dm = unpack2x16float(weights[word]);
    let shift = (lane >> 5u) * 8u;
    let a = weights[word+1u] >> shift;
    let b = weights[word+2u] >> shift;
    let c = weights[word+3u] >> shift;
    let low = vec4u(a, a >> 16u, c, c >> 16u);
    let high = vec4u(b, b >> 16u, c >> 4u, c >> 20u);
    let mask = vec4u(63u,63u,15u,15u);
    let scale = (low & mask) | vec4u(0u,0u,(a >> 2u) & 48u,(a >> 18u) & 48u);
    let bias = (high & mask) | vec4u(0u,0u,(b >> 2u) & 48u,(b >> 18u) & 48u);
    let p = word + 4u + (lane & 31u) / 4u;
    let data = vec4u(weights[p], weights[p+8u], weights[p+16u], weights[p+24u]);
    let q = (data >> vec4u((lane & 3u)*8u + (lane >> 5u)*4u)) & vec4u(15u);
    return dm.x * vec4f(scale) * vec4f(q) - dm.y * vec4f(bias);
}

@compute @workgroup_size(64)
fn gate_four(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let routes = four_routes(id.y);
    let offset = panel.routes[job.base.w+id.y*4u] & ~route_mask;
    let inputs = (routes / vec4u(8u)) * hidden;
    var gate = vec4f(0.0);
    var up = vec4f(0.0);
    for (var i = lane; i < hidden; i += 256u) {
        let k = hidden*id.x+i;
        let g = lane_weights(offset + job.base.x, job.kind.x, k, lane);
        let u = lane_weights(offset + job.base.y, job.kind.y, k, lane);
        for (var j = 0u; j < 4u; j++) {
            let column = i + 64u*j;
            let x = four_inputs(inputs + vec4u(column));
            gate += g[j] * x;
            up += u[j] * x;
        }
    }
    let gu = reduce_gate(lane, gate, up);
    if lane == 0u {
        let g = gu[0];
        let y = (g * (vec4f(1.0)/(vec4f(1.0)+exp(-g)))) * gu[1];
        for (var i = 0u; i < 4u; i++) {
            panel.values[middle+routes[i]*width+id.x] = y[i];
        }
    }
}

@compute @workgroup_size(64)
fn down_four(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let routes = four_routes(id.y);
    let offset = panel.routes[job.base.w+id.y*4u] & ~route_mask;
    let inputs = vec4u(middle) + routes * width;
    var sum = vec4f(0.0);
    for (var i = lane; i < width; i += 256u) {
        let k = width*id.x+i;
        let w = lane_weights(offset + job.base.z, job.kind.z, k, lane);
        for (var j = 0u; j < 4u; j++) {
            let column = i + 64u*j;
            sum += w[j] * four_inputs(inputs + vec4u(column));
        }
    }
    let result = reduce_four(lane, sum);
    if lane == 0u {
        for (var i = 0u; i < 4u; i++) {
            panel.values[output+routes[i]*hidden+id.x] = result[i];
        }
    }
}
