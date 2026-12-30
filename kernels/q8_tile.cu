// Ordered Q8_0 alternatives. One warp per row or row pair. Only full tiles.
typedef unsigned char u8;
__device__ __forceinline__ float finish(float s) {
    s=__fadd_rn(s,__shfl_xor_sync(~0u,s,8));
    s=__fadd_rn(s,__shfl_xor_sync(~0u,s,16));
    float total=-0.f;
    #pragma unroll
    for(int j=0;j<8;j++)total=__fadd_rn(total,__shfl_sync(~0u,s,j));
    return total;
}
template<int R,int B,int U> __device__ __forceinline__ void tiled(const u8 *__restrict__ w,
      const float *__restrict__ x,float *__restrict__ y,int width,int stride,int rows) {
    int first=(blockIdx.x*blockDim.x+threadIdx.x)/32*R;
    if(first>=rows)return;
    int lane=threadIdx.x%32;
    w+= (unsigned long long)first*stride;
    x+= blockIdx.y*B*width;
    y+= blockIdx.y*B*rows + first;
    float sum[R][B]={};
    for(int off=0;off<width;off+=32*U,w+=34*U){
        #pragma unroll
        for(int part=0;part<U;part++) {
            float v[R];
            #pragma unroll
            for(int r=0;r<R;r++){
                const u8 *block = w+r*stride+part*34;
                float scale;
                asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(*(const unsigned short*)block));
                v[r]=__fmul_rn(scale,(float)(signed char)block[2+lane]);
            }
            #pragma unroll
            for(int j=0;j<B;j++){
                float a=x[j*width+off+part*32+lane];
                #pragma unroll
                for(int r=0;r<R;r++)sum[r][j]=__fmaf_rn(v[r],a,sum[r][j]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int j=0;j<B;j++){
            float v=finish(sum[r][j]);
            if(!lane)y[j*rows+r]=v;
        }
    }
}
// Exact projection.cu ABI. The host only dispatches full groups of
// 256 inputs to the single-row loop and full pairs to the panel loop.
extern "C" __global__ void q8_unrolled(const u8*w,const float*x,float*y,int width,int stride,int rows) {
    tiled<1,1,8>(w,x,y,width,stride,rows);
}
extern "C" __global__ void q8_pair(const u8*w,const float*x,float*y,int width,int stride,int rows,int batch) {
    if((blockIdx.y+1)*8<=batch)tiled<2,8,1>(w,x,y,width,stride,rows);
}
