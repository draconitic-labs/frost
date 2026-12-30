// QSA i8/64 v1. One warp per query head. Eight or sixteen warps in a block
// share a 64-position packed tile of one K/V head. A causal panel shares
// page bases. Selected supports address either individual rows or groups of four.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned long long address;

__device__ float decode(const u8 *head, int coord) {
    const u8 *block = head + (coord / 64) * 66;
    float scale;
    asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(*(const u16 *)block));
    return scale * (signed char)block[2 + coord % 64];
}

extern "C" __global__ void indexed_tile(const address *rows, const float *queries, float *out,
                                      int prefix, int batch) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int siblings = blockDim.x / 256;
    const int first = blockIdx.z * siblings;
    const int query = first + warp / 8;
    const int head = query*16 + blockIdx.y*8 + warp%8;
    const int tile = blockIdx.x;
    // A shorter sibling may have no rows in this tile. Its zero mass
    // terminates the ordered merge without accessing any missing row.
    // See selected_table. Use the exact count even for a partial group.
    const address desc = prefix ? 0 : rows[blockIdx.z];
    const int begin = (int)(desc >> 32);
    const int shift = (desc & 1) ? 2 : 0;
    const int mask = (1 << shift) - 1;
    const int length = prefix ? prefix + query : (int)((unsigned)desc >> 1);
    const int count = min(64, length - tile*64);
    // Dense sibling supports are nested. Load the larger prefix, then
    // reduce only the legal positions of each query in its original order.
    const int loaded = prefix ? min(64, prefix + min(batch,first+siblings) - 1 - tile*64) : count;
    __shared__ unsigned packed[64][132];
    // Each contiguous 264-byte head consists of four scale/code blocks.
    for (int t = warp; t < loaded; t += 8*siblings) {
        const int index = tile*64 + t;
        const address row = prefix ? rows[tile] + t*1056
                          : rows[begin + (index >> shift)] + (t & mask)*1056;
        const unsigned *src = (const unsigned *)row + blockIdx.y * 66;
        for (int i = lane; i < 66; i += 32) {
            packed[t][i] = src[i];
            packed[t][66+i] = src[132+i];
        }
    }
    __syncthreads();
    if (query >= batch) return;
    float q[8], acc[8] = {};
    #pragma unroll
    for (int i=0; i<8; ++i) q[i] = queries[head*256 + lane + i*32];
    float peak = -__int_as_float(0x7f800000), mass = 0.f;
    for (int t=0; t<count; ++t) {
        const u8 *kv = (const u8 *)packed[t];
        float dot = 0.f;
        #pragma unroll
        for (int i=0; i<8; ++i)
            dot = __fmaf_rn(q[i], decode(kv, lane+i*32), dot);
        #pragma unroll
        for (int d=16; d; d/=2) dot += __shfl_xor_sync(~0u,dot,d);
        const float score = dot * (1.f/16.f);
        const float next = fmaxf(peak,score);
        const float old = expf(peak-next), weight = expf(score-next);
        mass = mass * old + weight;
        peak = next;
        #pragma unroll
        for (int i=0; i<8; ++i)
            acc[i] = acc[i]*old + weight * decode(kv+264, lane+i*32);
    }
    if (gridDim.x == 1) {
        // The one-tile merge only divides by lane zero's stored mass.
        mass = __shfl_sync(~0u, mass, 0);
        #pragma unroll
        for (int i=0; i<8; ++i) out[head*256 + lane+i*32] = acc[i] / mass;
        return;
    }
    float *partial = out + (head * gridDim.x + tile) * 258;
    if (!lane) { partial[256] = peak; partial[257] = mass; }
    #pragma unroll
    for (int i=0; i<8; ++i) partial[lane+i*32] = acc[i];
}

// The workspace starts with the result, then tile partials in head order.
extern "C" __global__ void indexed_merge(float *workspace, int tiles) {
    const int h = blockIdx.x, i = threadIdx.x;
    const float *p = workspace + gridDim.x * 256 + h * tiles * 258;
    float peak = p[256], mass = p[257], num = p[i];
    for (int t=1; t<tiles; ++t) {
        p += 258;
        if (p[257] == 0.f) break;
        const float next = fmaxf(peak,p[256]);
        const float left = expf(peak-next), right = expf(p[256]-next);
        mass = mass*left + p[257]*right;
        num = num*left + p[i]*right;
        peak = next;
    }
    workspace[h*256+i] = num / mass;
}
