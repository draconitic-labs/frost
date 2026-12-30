// One warp per GGUF output row. Match the AVX2 reference's 32 FMA chains and final sum.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
__device__ float fp16(const u8 *p) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(*(const u16 *)p));
    return v;
}
__device__ float bf16(const u8 *p) {
    return __uint_as_float((u32)*(const u16*)p << 16);
}
__device__ const signed char iq4[16] =
    {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

__device__ const u32 iq3s[512] = { /* IQ3S_GRID */ };
template<int K> __device__ float value(const u8 *row, int i) {
    if (K == 0) return ((const float*)row)[i];
    if (K == 1) return fp16(row + 2*i);
    if (K == 30) return bf16(row + 2*i);
    if (K == 2) {
        // Q4_0 stores lanes 0..15 below lanes 16..31, with signed scale.
        const u8 *b = row + (i/32)*18;
        int q = (b[2+i%16] >> (4*((i%32)/16))) & 15;
        return fp16(b) * (q-8);
    }
    if (K == 6) {
        const u8 *b = row + (i/32)*22;
        int j = i%32, hi = (b[2+j/8] >> (j%8))&1;
        int lo = (b[6+j%16] >> (4*(j/16)))&15;
        return fp16(b) * ((lo | hi<<4)-16);
    }
    if (K == 21) {
        const u8 *b = row + (i/256)*110;
        int g = i%256/32, j = i%32;
        int code = b[2+g*8+j/4] | (((b[66+g]>>(j/4))&1)<<8);
        int q = (iq3s[code]>>(8*(j%4)))&255;
        int sign = (b[74+g*4+j/8]>>(j%8))&1;
        int scale = (b[106+g/2]>>(4*(g%2)))&15;
        return (fp16(b)*(1+2*scale)) * (sign ? -q : q);
    }
    if (K == 8) {
        const u8 *b = row + (i/32)*34;
        return fp16(b) * (signed char)b[2 + i%32];
    }
    const int block = K == 12 ? 144 : K == 13 ? 176 : K == 14 ? 210 : 136;
    const u8 *b = row + (i/256)*block;
    const int g = (i%256)/32, j=i%32;
    if (K == 14) {
        int l = (b[64*(g/4)+32*(g%2)+j] >> (4*((g/2)%2))) & 15;
        int h = (b[128+32*(g/4)+j] >> (2*(g%4))) & 3;
        return (fp16(b+208)*(signed char)b[192+2*g+j/16]) * ((l | h<<4)-32);
    }
    if (K == 23) {
        int h = (*(const u16*)(b+2) >> (2*g)) & 3;
        int l = (b[4+g/2] >> (4*(g%2))) & 15;
        int q = (b[8+16*g+j%16] >> (4*(j/16))) & 15;
        return (fp16(b)*((l | h<<4)-32)) * iq4[q];
    }
    const u8 *s = b+4;
    int scale = g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
    int minval = g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
    int q = (b[block-128+32*(g/2)+j] >> (4*(g%2))) & 15;
    if (K==13) q |= ((b[16+j]>>g)&1)<<4;
    return __fsub_rn(__fmul_rn(fp16(b)*scale, (float)q), fp16(b+2)*minval);
}
// One warp walks each stored block together. Fixed group indices let the compiler reuse
// the scale, minimum and packed nibbles across its eight steps in the reference FMA order.
template<int K> __device__ __forceinline__ float row_dot(const u8 *w,const float *x,int width,int lane) {
    float s=0;
    if (K==12 || K==13 || K==14 || K==21 || K==23) {
        constexpr int bytes=K==12 ? 144 : K==13 ? 176 : K==14 ? 210 : K==21 ? 110 : 136;
        for (int base=0;base<width;base+=256,w+=bytes) {
            #pragma unroll
            for (int g=0;g<8;g++) s=__fmaf_rn(value<K>(w,32*g+lane),x[base+32*g+lane],s);
        }
    } else {
        for (int i=lane;i<width;i+=32) s=__fmaf_rn(value<K>(w,i),x[i],s);
    }
    return s;
}
__device__ __forceinline__ float gguf_sum(float s) {
    s=__fadd_rn(s,__shfl_xor_sync(~0u,s,8));
    s=__fadd_rn(s,__shfl_xor_sync(~0u,s,16));
    float total=-0.f;
    #pragma unroll
    for(int j=0;j<8;j++)total=__fadd_rn(total,__shfl_sync(~0u,s,j));
    return total;
}

// Reuse one dequantization for multiple inputs. Each keeps its original
// 32 accumulator chains, independent of the other rows in this warp.
template<int K,int N> __device__ __forceinline__ void dot_panel(const u8*w,const float*x,float*y,
        int width,int rows,int count,const int *inputs,const int *outputs) {
    int lane=threadIdx.x%32;
    float acc[N]={};
    constexpr bool quant=K==12 || K==13 || K==14 || K==21 || K==23;
    constexpr int cols=quant?256:32;
    constexpr int bytes=K==12?144:K==13?176:K==14?210:K==21?110:K==23?136:K==2?18:K==6?22:K==8?34:K==0?128:64;
    for(int base=0;base<width;base+=cols,w+=bytes){
        #pragma unroll
        for(int g=0;g<cols/32;g++){
            float v=value<K>(w,32*g+lane);
            #pragma unroll
            for(int t=0;t<N;t++)if(t<count)
                acc[t]=__fmaf_rn(v,x[inputs[t]*width+base+32*g+lane],acc[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++)if(t<count){
        float total=gguf_sum(acc[t]);
        if(!lane)y[outputs[t]*rows]=total;
    }
}
template<int K> __device__ void panel(const u8*w,const float*x,float*y,int width,int stride,int rows,int batch){
    constexpr int N=8;
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32,first=blockIdx.y*N;
    if(r>=rows)return;
    int ids[N];
    #pragma unroll
    for(int t=0;t<N;t++)ids[t]=first+t;
    dot_panel<K,N>(w+(unsigned long long)r*stride,x,y+r,width,rows,batch-first,ids,ids);
}
// Only for complete panels of adjacent GGUF rows. A warp reads each
// activation once, preserving all 32 reduction chains for both rows.
template<int K> __device__ void row_pair(const u8*w,const float*x,float*y,int width,int stride,int rows,int batch){
    constexpr int N=8;
    constexpr int R=2;
    constexpr int bytes=K==12?144:K==14?210:K==21?110:136;
    int row=((blockIdx.x*blockDim.x+threadIdx.x)/32)*R, first=blockIdx.y*N;
    if(row+1>=rows || first+N>batch)return;
    w+=(unsigned long long)row*stride;
    int lane=threadIdx.x%32;
    float acc[R][N]={};
    for(int base=0;base<width;base+=256,w+=bytes){
        #pragma unroll
        for(int g=0;g<8;g++){
            float values[R];
            #pragma unroll
            for(int r=0;r<R;r++) values[r]=value<K>(w+r*stride,32*g+lane);
            #pragma unroll
            for(int t=0;t<N;t++){
                float v=x[(first+t)*width+base+32*g+lane];
                #pragma unroll
                for(int r=0;r<R;r++)acc[r][t]=__fmaf_rn(values[r],v,acc[r][t]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int t=0;t<N;t++){
            float total=gguf_sum(acc[r][t]);
            if(!lane)y[(first+t)*rows+row+r]=total;
        }
    }
}

#define PAIR(K) extern "C" __global__ void pair##K(const u8*w,const float*x,float*y,int width,int stride,int rows,int batch){row_pair<K>(w,x,y,width,stride,rows,batch);}
PAIR(12) PAIR(14) PAIR(21) PAIR(23)

#define PANEL(K) extern "C" __global__ void panel##K(const u8*w,const float*x,float*y,int width,int stride,int rows,int batch){panel<K>(w,x,y,width,stride,rows,batch);}
PANEL(0) PANEL(1) PANEL(2) PANEL(6) PANEL(8) PANEL(12) PANEL(13) PANEL(14) PANEL(21) PANEL(23) PANEL(30)
template<int K> __device__ void project(const u8 *w, const float *x, float *y,
                                         int width, int stride, int rows) {
    int r = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (r>=rows) return;
    w += (unsigned long long)r*stride;
    x += blockIdx.y*width;
    float s=row_dot<K>(w,x,width,lane);
    float total=gguf_sum(s);
    if(lane==0) y[blockIdx.y*rows+r]=total;
}
#define ENTRY(K) extern "C" __global__ void gguf##K(const u8*w,const float*x,float*y,int width,int stride,int rows) { project<K>(w,x,y,width,stride,rows); }
ENTRY(0) ENTRY(1) ENTRY(2) ENTRY(6) ENTRY(8) ENTRY(12) ENTRY(13) ENTRY(14) ENTRY(21) ENTRY(23) ENTRY(30)

// Eight lane accumulators in the BF16 safetensors decoder use separate FP32 multiply and add.
extern "C" __global__ void dense_bf16(const u8*w,const float*x,float*y,int width,int stride,int rows) {
    int r = (blockIdx.x*blockDim.x+threadIdx.x)/8, lane=threadIdx.x%8;
    if(r>=rows) return;
    w += (unsigned long long)r*stride;
    float s=0;
    for (int i=lane;i<width-width%8;i+=8) s=__fadd_rn(s,__fmul_rn(bf16(w+2*i),x[i]));
    float total=-0.f;
    unsigned mask=__activemask();
    #pragma unroll
    for(int j=0;j<8;j++) total=__fadd_rn(total,__shfl_sync(mask,s,j,8));
    if(lane==0){
        for(int i=width-width%8;i<width;i++) total=__fadd_rn(total,__fmul_rn(bf16(w+2*i),x[i]));
        y[r]=total;
    }
}

// A truncated v3 coefficient has a sign, an integer magnitude and (while its
// BF16 mantissa is unfinished) a midpoint at the first unread plane. Packing
// verifies all 256 reconstructed bit patterns before enabling this layout.
__device__ float midpoint(u32 code,int bits,float scale){
    int sign=1<<(bits-1), mag=code&(sign-1);
    if(!mag)return 0.f;
    float x=(mag+(mag<128 ? 0.5f : 0.f))*scale;
    return code&sign ? -x : x;
}
extern "C" __global__ void pack_prefix(const u16 *src,u32 *words,u32 *headers,u32 *raw_count,int bits){
    int group=blockIdx.x,lane=threadIdx.x;
    const u16 *w=src+group*256;
    __shared__ u32 codes[256];
    u32 high=0;
    for(int i=lane;i<256;i+=32) high=max(high,(u32)(w[i]&32767));
    for(int d=16;d;d/=2) high=max(high,__shfl_xor_sync(~0u,high,d));
    int exponent=(int)(high>>7)-127-(bits-2);
    float scale=high ? ldexpf(1.f,exponent) : 1.f;
    bool exact=high<0x7f80;
    for(int i=lane;i<256;i+=32){
        u32 original=(u32)w[i]<<16;
        float x=__uint_as_float(original&0x7fffffffu);
        u32 mag=__float2uint_rz(ldexpf(x,-exponent));
        u32 code=mag|((original>>31)<<(bits-1));
        exact=exact && mag<(1u<<(bits-1)) && __float_as_uint(midpoint(code,bits,scale))==original;
        codes[i]=code;
    }
    __syncwarp();
    exact=__all_sync(~0u,exact);
    if(!lane)headers[group]=exact ? __float_as_uint(scale) : (0x80000000u|atomicAdd(raw_count,1u));
    if(!exact)return;
    for(int word=lane;word<8*bits;word+=32){
        int bit=32*(word/8),at=(bit/bits)*8+word%8,skip=bit%bits;
        u32 value=codes[at]>>skip;
        for(int n=bits-skip;n<32;n+=bits){at+=8;value|=codes[at]<<n;}
        words[group*8*bits+word]=value;
    }
}
extern "C" __global__ void copy_raw(const u16 *src,const u32 *header,u16 *raw){
    int group=blockIdx.x;
    u32 meta=header[group];
    if(meta>>31) raw[(meta&0x7fffffff)*256+threadIdx.x]=src[group*256+threadIdx.x];
}
// Every numerical lane owns 32 successive coefficients in one block. The packed layout
// groups the eight lanes' first words together, then their second words, and so on.
template<int B> __device__ void compact_project(const u32 *w,const u32 *header,const u16 *raw,
                                                const float*x,float*y,int width,int rows){
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/8,lane=threadIdx.x%8;
    if(r>=rows)return;
    float s=0;
    for(int base=0;base<width;base+=256){
        int group=(r*width+base)/256;
        u32 meta=header[group];
        if(meta>>31){
            const u16 *p=raw+(meta&0x7fffffff)*256+lane;
            #pragma unroll
            for(int j=0;j<32;j++)s=__fadd_rn(s,__fmul_rn(__uint_as_float((u32)p[8*j]<<16),x[base+8*j+lane]));
        }else{
            const u32 *p=w+group*8*B+lane;
            u32 packed[B+1];
            #pragma unroll
            for(int j=0;j<B;j++)packed[j]=p[8*j];
            packed[B]=0;
            #pragma unroll
            for(int j=0;j<32;j++){
                int at=j*B;
                u32 code=__funnelshift_r(packed[at/32],packed[at/32+1],at%32)&((1u<<B)-1);
                float v=midpoint(code,B,__uint_as_float(meta));
                s=__fadd_rn(s,__fmul_rn(v,x[base+8*j+lane]));
            }
        }
    }
    float total=-0.f;
    unsigned mask=__activemask();
    #pragma unroll
    for(int j=0;j<8;j++)total=__fadd_rn(total,__shfl_sync(mask,s,j,8));
    if(!lane)y[r]=total;
}
#define COMPACT(B) extern "C" __global__ void compact##B(const u32*w,const u32*h,const u16*raw,const float*x,float*y,int width,int rows){compact_project<B>(w,h,raw,x,y,width,rows);}
COMPACT(4) COMPACT(5) COMPACT(6) COMPACT(7) COMPACT(8) COMPACT(9)
// Reuse the admitted tied output matrix for an embedding lookup. One thread decodes one column.
extern "C" __global__ void compact_row(const u32 *codes,const u32 *headers,const u16 *raw,
                                        float *output,int row,int width,int bits) {
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=width)return;
    int i=row*width+col, group=i/256, within=i%256;
    u32 header=headers[group];
    if(header>>31) {
        output[col]=__uint_as_float((u32)raw[(header&0x7fffffff)*256+within]<<16);
        return;
    }
    int bit=(within/8)*bits, shift=bit%32;
    const u32 *word=codes+group*8*bits+8*(bit/32)+within%8;
    u32 code=*word>>shift;
    if(shift+bits>32)code|=word[8]<<(32-shift);
    output[col]=midpoint(code&((1u<<bits)-1),bits,__uint_as_float(header));
}
// A grid row owns a weight slab for one complete verification window.
// Fully disjoint routes retain the direct path. Z pairs equal-format banks.
template<int K> __device__ void routed(const unsigned long long *banks,const float *x,float*y,
                                        int width,int stride,int rows,int experts_per_input,int jobs){
    int group=blockIdx.y,r=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(r>=rows)return;
    const bool shared=gridDim.y!=jobs;
    const int offset=(blockIdx.z*gridDim.y+group)*(shared?2:1);
    const u8 *w=(const u8*)banks[offset]+(unsigned long long)r*stride;
    y+=blockIdx.z*jobs*rows;
    int job=group;
    if(shared) {
        unsigned long long map=banks[offset+1];
        int count=map&255;
        if(count>1) {
            constexpr int N=5;
            int inputs[N], outputs[N];
            #pragma unroll
            for(int t=0;t<N;t++) {
                int index=(map>>(8*(t+1)))&255;
                outputs[t]=index;
                inputs[t]=index/experts_per_input;
            }
            dot_panel<K,N>(w,x,y+r,width,rows,count,inputs,outputs);
            return;
        }
        job=(map>>8)&255;
    }
    x+=(job/experts_per_input)*width;
    float s=row_dot<K>(w,x,width,lane);
    float total=gguf_sum(s);
    if(!lane)y[job*rows+r]=total;
}
#define ROUTE(K) extern "C" __global__ void routed##K(const unsigned long long*b,const float*x,float*y,int width,int stride,int rows,int n,int jobs){routed<K>(b,x,y,width,stride,rows,n,jobs);}
ROUTE(2) ROUTE(6) ROUTE(8) ROUTE(12) ROUTE(13) ROUTE(14) ROUTE(23) ROUTE(30)

// One thread owns one value lane of a Gated DeltaNet head. Preserve the scalar FP32 order
// of the innovation, state update and query contraction so a checkpoint can change devices.
extern "C" __global__ void delta_step(float *matrix,const float *in,float *out) {
    const int h=blockIdx.x,i=threadIdx.x,g=(h%16)*128;
    const float *q=in+g,*k=in+2048+g,*v=in+4096+128*h;
    float decay=in[8192+h],beta=in[8224+h];
    float *m=matrix+h*128*128+i;
    float prediction=0;
    for(int j=0;j<128;j++)prediction=__fadd_rn(prediction,__fmul_rn(__fmul_rn(m[j*128],decay),k[j]));
    float innovation=__fmul_rn(__fsub_rn(v[i],prediction),beta),y=0;
    for(int j=0;j<128;j++){
        float updated=__fadd_rn(__fmul_rn(m[j*128],decay),__fmul_rn(k[j],innovation));
        m[j*128]=updated;
        y=__fadd_rn(y,__fmul_rn(updated,q[j]));
    }
    out[h*128+i]=y;out[4096+h*128+i]=innovation;
}

// On resumption each output coefficient folds its short innovation history in time order.
extern "C" __global__ void delta_replay(const float *records,int count,float *matrix) {
    const int h=blockIdx.y,key=blockIdx.x,lane=threadIdx.x;
    float element=0;
    for(int t=0;t<count;t++, records+=32+2048+4096) {
        float increment=__fmul_rn(records[32+(h%16)*128+key],records[32+2048+128*h+lane]);
        element=__fadd_rn(__fmul_rn(element,records[h]),increment);
    }
    matrix[(h*128+key)*128+lane]=element;
}

// SiLU uses the same host exp as the single-expert path. Only the gate
// crosses that boundary. The up rows remain in device scratch.
extern "C" __global__ void routed_product(float *gate, const float *up, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) gate[i] = __fmul_rn(gate[i], up[i]);
}

// One thread per mixed coordinate. Start at +0 and preserve the Rust
// multiply, then add, in router order even when two rows share an expert.
extern "C" __global__ void routed_mix(const float *down, const float *weights,
                                      float *mixed, int rows, int active, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int start = (i / rows) * active;
    float sum = 0.f;
    for (int j = start; j < start + active; j++)
        sum = __fadd_rn(sum, __fmul_rn(weights[j], down[j * rows + i % rows]));
    mixed[i] = sum;
}

// Inkling packs gate and up in two adjacent halves per assignment.
extern "C" __global__ void routed_situ(float *dst, const float *packed, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int offset=i+(i/1152)*1152;
    float g=packed[offset], u=packed[offset+1152];
    float gate=4.f*tanhf(g/4.f)/(1.f+expf(-g));
    dst[i]=gate*(25.f*tanhf(u/25.f));
}
