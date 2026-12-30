// Plain memory traffic, so the matrix numbers have something to stand beside.
extern "C" __global__ void read_sum(const unsigned long long *p, unsigned long long *out, int words) {
    // Each block walks its own contiguous slab of `words` 8-byte words, four per thread and step.
    p += (unsigned long long)blockIdx.x * words;
    unsigned long long s = 0;
    for (int i = threadIdx.x * 2; i < words; i += blockDim.x * 2) s += p[i] ^ p[i + 1];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
extern "C" __global__ void fma_chain(float *out, float a, float b, int steps) {
    // Constants live in vector registers: one per lane, as real weights would be.
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    a += out[id] * 0.f; b += out[id] * 0.f;
    float x[8];
    for (int i = 0; i < 8; i++) x[i] = id * 1e-6f + i;
    for (int s = 0; s < steps; s++) {
        #pragma unroll
        for (int i = 0; i < 64; i++) x[i % 8] = fmaf(x[i % 8], a, b);
    }
    float t = 0;
    for (int i = 0; i < 8; i++) t += x[i];
    out[id] = t;
}
