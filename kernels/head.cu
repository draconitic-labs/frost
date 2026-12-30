// Compact Q8 categorical draw. The canonical scorer in packed.cu has
// 32 independent round-to-nearest FMA chains and a five-add warp tree.
typedef unsigned char u8;
typedef unsigned long long u64;

__device__ float scale_of(const u8 *p) {
    float d;
    asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(*(const unsigned short *)p));
    return d;
}

__device__ int signed_high(const u8 *p, int lane) {
    const u8 *top = p + 2 + 3*(lane/4);
    unsigned h = top[0] | top[1]<<8 | top[2]<<16;
    return (signed char)((h >> (6*(lane%4))) << 2);
}

__device__ float reduce(float v) {
    #pragma unroll
    for (int d=16; d; d/=2) v = __fadd_rn(v, __shfl_down_sync(~0u, v, d));
    return v;
}

// Exact key program of GumbelDraw::key. Canonicalize signed zero before
// mapping to an unsigned order for atomicMax and inclusive upper comparisons.
__device__ u64 ordinal(float v, double t, double noise) {
    double key = t <= 1. ? __dadd_rn(v, __dmul_rn(t, noise))
                         : __dadd_rn(__ddiv_rn(v, t), noise);
    u64 bits = key == 0. ? 0 : __double_as_longlong(key);
    return bits >> 63 ? ~bits : bits ^ (1ull << 63);
}

// State holds the best lower key, invalid flag, survivor count, a bounded
// result array, and one FP64 noise word per ID overwritten by the upper key.
extern "C" __global__ void head_limits(const u8 *w, const float *x, u64 *state,
                                        int blocks, int rows, int cap, double t) {
    int id = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    if (id >= rows) return;
    const u8 *row = w + (u64)id * blocks * 34;
    float lo = 0.f, hi = 0.f;
    bool ok = true;
    for (int b=0; b<blocks; ++b) {
        const u8 *p = row + 26*b;
        float d = scale_of(p), v = x[b*32 + lane];
        int q = signed_high(p, lane);
        ok = ok && isfinite(d) && d >= 0.f;
        // Each omitted low digit lies in [0,3]. Swap the two endpoints
        // before the monotone FMA when the corresponding activation is negative.
        lo = __fmaf_rn(d*(v < 0.f ? q+3 : q), v, lo);
        hi = __fmaf_rn(d*(v < 0.f ? q : q+3), v, hi);
    }
    lo = reduce(lo);
    hi = reduce(hi);
    if (!lane) {
        if (!ok || !isfinite(lo) || !isfinite(hi) || lo > hi) {
            atomicExch(state+1, 1ull);
            return;
        }
        u64 *slot = state + 3 + cap + id;
        double noise = __longlong_as_double(*slot);
        atomicMax(state, ordinal(lo,t,noise));
        *slot = ordinal(hi,t,noise);
    }
}

extern "C" __global__ void head_survivors(u64 *state, int rows, int cap) {
    int id = blockIdx.x*blockDim.x + threadIdx.x;
    if (id >= rows || state[1] || state[3 + cap + id] < state[0]) return;
    u64 rank = atomicAdd(state+2, 1ull);
    if (rank < cap) state[3 + rank] = id;
}

// No score writes on a dense frontier. The caller rescans the original
// matrix on that path, using the same token-indexed random coordinates.
extern "C" __global__ void head_refine(const u8 *w, const float *x, u64 *state,
                                        int blocks, int cap) {
    int rank = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    if (state[1] || state[2] > cap || rank >= state[2]) return;
    unsigned id = !lane ? (unsigned)state[3 + rank] : 0;
    id = __shfl_sync(~0u,id,0);
    const u8 *row = w + (u64)id * blocks * 34;
    float sum = 0.f;
    for (int b=0; b<blocks; ++b) {
        const u8 *p = row + 26*b;
        int low = row[26*blocks + 8*b + lane/4] >> (2*(lane%4));
        int q = signed_high(p,lane) + (low & 3);
        sum = __fmaf_rn(scale_of(p)*q, x[32*b + lane], sum);
    }
    sum = reduce(sum);
    if (!lane) state[3 + rank] = ((u64)__float_as_uint(sum) << 32) | id;
}
