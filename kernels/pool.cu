// 512 completed group keys in each chunk, channel major. One thread
// follows the original four ordered binary32 dots for a fixed group.
typedef unsigned long long U;
extern "C" __global__ void group_scores(const U *chunks,const float *iq,float *scores,int groups,int queries) {
    int id=blockIdx.x*blockDim.x+threadIdx.x, first=blockIdx.y*4;
    if (id>=groups) return;
    const float *pool=((const float*)chunks[id>>9])+(id&511);
    float dots[4][4];
    #pragma unroll
    for(int b=0;b<4;b++)for(int h=0;h<4;h++)dots[b][h]=-0.f;
    #pragma unroll 4
    for(int c=0;c<128;c++) {
        float v=pool[512*c];
        #pragma unroll
        for(int b=0;b<4;b++) {
            if(first+b<queries) {
                #pragma unroll
                for(int h=0;h<4;h++) {
                    float x=iq[(first+b)*512+128*h+c];
                    dots[b][h]=__fadd_rn(dots[b][h],__fmul_rn(v,x));
                }
            }
        }
    }
    #pragma unroll
    for(int b=0;b<4;b++) {
        if(first+b>=queries)break;
        float sum=-0.f;
        unsigned bits=~0u;
        #pragma unroll
        for(int h=0;h<4;h++) {
            float d=dots[b][h];
            bits&=__float_as_uint(d);
            sum=__fadd_rn(sum,d>0.f ? d : 0.f);
        }
        float score=__fdiv_rn(sum,__fsqrt_rn(128.f));
        // Ambiguous all-negative zero or overflow forces a CPU retry.
        if (bits==0x80000000u && dots[b][0]==0.f && dots[b][1]==0.f && dots[b][2]==0.f && dots[b][3]==0.f)
            score=__uint_as_float(0x7f800000u);
        scores[(first+b)*groups+id]=score;
    }
}

// Each query has a distinct key per position. Refine the descending radix
// prefix until exactly 512 keys meet the lower bound. No full-vector readback.
__device__ __forceinline__ U ordered(float score,int id) {
    return (U(__float_as_uint(score))<<16) | (65535u-id);
}
extern "C" __global__ void group_keep(const float *scores,U *winners,int groups) {
    __shared__ unsigned bins[256],rank,done,written;
    __shared__ U lower;
    const int t=threadIdx.x;
    scores+=blockIdx.x*groups;
    winners+=blockIdx.x*512;
    if(!t) {rank=512;done=0;written=0;lower=0;}
    __syncthreads();
    for(int shift=40;shift>=0;shift-=8) {
        bins[t]=0;
        __syncthreads();
        U target=lower>>(shift+8);
        for(int i=t;i<groups;i+=256) {
            U code=ordered(scores[i],i);
            unsigned bucket=unsigned(code>>shift)&255u;
            if((code>>(shift+8))==target)atomicAdd(bins+bucket,1u);
        }
        __syncthreads();
        if(!t) {
            unsigned left=rank;
            for(int i=255;i>=0;i--) {
                if(bins[i]>=left) {
                    lower|=U(i)<<shift;
                    rank=left;
                    done=bins[i]==left;
                    break;
                }
                left-=bins[i];
            }
        }
        __syncthreads();
        if(done)break;
    }
    U threshold=lower;
    for(int i=t;i<groups;i+=256) {
        U code=ordered(scores[i],i);
        if(code>=threshold){
            unsigned dest=atomicAdd(&written,1u);
            if(dest<512)winners[dest]=code;
        }
    }
    __syncthreads();
    if(!t && written!=512)winners[0]=~0ULL;
}
