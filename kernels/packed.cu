// A warp owns one output row. The Rust control uses the same 32 accumulation chains.
typedef unsigned char u8;
__device__ const float digits[16] = {0,.5,1,1.5,2,3,4,6,-0.f,-.5,-1,-1.5,-2,-3,-4,-6};

template<bool head, int B=1>
__device__ void project(const u8 *weights,const float *x,float *out,int width,int stride,int rows,float tensor,int batch=1){
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(r>=rows)return;
    const u8 *row=weights+(unsigned long long)r*stride;
    float sum[B]={};
    int base=blockIdx.y*B;
    for(int i=lane;i<width;i+=32){
        float w;
        if(head){
            const u8 *block=row+26*(i/32);
            float scale;
            asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(*(const unsigned short*)block));
            const u8 *top=block+2+3*(lane/4);
            unsigned int h=top[0]|(top[1]<<8)|(top[2]<<16);
            unsigned int low=row[26*(width/32)+i/4];
            signed char q=((h>>(6*(lane%4)))<<2) | ((low>>(2*(lane%4)))&3);
            w=scale*q;
        }else{
            const u8 *b=row+9*(i/16);
            unsigned int code=b[0];
            float s=code<8 ? code*(1.f/512.f) : __uint_as_float((code+960)<<20);
            int digit=(b[1+lane%8]>>(4*((lane/8)%2)))&15;
            w=digits[digit]*(s*tensor);
        }
        #pragma unroll
        for(int j=0;j<B;j++) if(base+j<batch)
            sum[j]=__fmaf_rn(w,x[(base+j)*width+i],sum[j]);
    }
    #pragma unroll
    for(int j=0;j<B;j++)if(base+j<batch){
        float s=sum[j];
        for(int d=16;d;d/=2)s=__fadd_rn(s,__shfl_down_sync(~0u,s,d));
        if(!lane)out[(base+j)*rows+r]=s;
    }
}

extern "C" __global__ void fp4(const u8 *w,const float *x,float *y,int d,int s,int n,float scale){
    project<false>(w,x,y,d,s,n,scale);
}
extern "C" __global__ void q8(const u8 *w,const float *x,float *y,int d,int s,int n,float scale){
    project<true>(w,x,y,d,s,n,scale);
}

extern "C" __global__ void fp4_panel(const u8 *w,const float *x,float *y,int d,int s,int n,float scale,int batch){
    project<false,4>(w,x,y,d,s,n,scale,batch);
}
extern "C" __global__ void q8_panel(const u8 *w,const float *x,float *y,int d,int s,int n,float scale,int batch){
    project<true,4>(w,x,y,d,s,n,scale,batch);
}

// Keep the narrower score panels independent of the 16-row register footprint.
extern "C" __global__ void q8_panel8(const u8 *w,const float *x,float *y,int d,int s,int n,float scale,int batch){
    project<true,8>(w,x,y,d,s,n,scale,batch);
}
extern "C" __global__ void q8_panel16(const u8 *w,const float *x,float *y,int d,int s,int n,float scale,int batch){
    project<true,16>(w,x,y,d,s,n,scale,batch);
}

typedef unsigned long long u64;

// Same descending score and ascending ID order as topk.ptx. Invalid scores
// outrank all finite ones, with a reserved ID. A zero key is padding only.
__device__ u64 greedy_key(float score,unsigned id){
    if(!isfinite(score))return 0xffffffff00000000ull;
    unsigned bits=score==0.f ? 0 : __float_as_uint(score);
    unsigned ordered=bits>>31 ? ~bits : bits^0x80000000u;
    return ((u64)ordered<<32) | ~id;
}

__device__ u64 warp_max(u64 key){
    #pragma unroll
    for(int d=16;d;d/=2)key=max(key,__shfl_down_sync(~0u,key,d));
    return key;
}

// 256 threads per block. First reduce independent tiles for each position,
// then reduce the tile keys with one block per position. No global atomics.
extern "C" __global__ void q8_greedy(const float *scores,const u64 *tiles,u64 *out,unsigned n,unsigned first){
    __shared__ u64 best[8];
    unsigned lane=threadIdx.x%32, warp=threadIdx.x/32;
    u64 key=0;
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
        u64 at=(u64)blockIdx.y*n+i;
        key=max(key,first ? greedy_key(scores[at],i) : tiles[at]);
    }
    key=warp_max(key);
    if(!lane)best[warp]=key;
    __syncthreads();
    if(!warp){
        key=warp_max(lane<8 ? best[lane] : 0ull);
        if(!lane)out[blockIdx.y*gridDim.x+blockIdx.x]=key;
    }
}
