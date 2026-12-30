// The whole difference between the two cards, as far as projection.cu is concerned.
// HIP takes 64-bit lane masks, so the 32-lane forms drop theirs.
#define __shfl_sync(mask, ...) __shfl(__VA_ARGS__)
#define __shfl_xor_sync(mask, ...) __shfl_xor(__VA_ARGS__)
#define __all_sync(mask, p) __all(p)
#define __activemask() (~0u)
#define __fmaf_rn(a, b, c) __builtin_fmaf(a, b, c)
