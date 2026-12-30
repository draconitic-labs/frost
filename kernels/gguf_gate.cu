// GGUF projections produce FP32 rows in their original reduction order.
// As in the compact resident program, round only after SiLU and the product.
extern "C" __global__ void gguf_gate(float *gate,const float *up,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float g=gate[i];
    float v=(g/(1.f+expf(-g)))*up[i];
    unsigned short b;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(b) : "f"(v));
    gate[i]=__uint_as_float(unsigned(b)<<16);
}
