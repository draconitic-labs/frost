// One stream owns a stage. Page layout is [layer, K/V, 16, kv_heads, 128].
typedef unsigned short bf;
__device__ inline bf pack(float x) {
    bf b;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(b) : "f"(x));
    return b;
}
__device__ inline float unpack(bf b) { return __uint_as_float(unsigned(b)<<16); }
__device__ inline float rounded(float x) { return unpack(pack(x)); }
__device__ inline float sum32(float x) {
    for(int i=16;i;i>>=1) x+=__shfl_down_sync(~0u,x,i);
    return __shfl_sync(~0u,x,0);
}
__device__ inline float max32(float x) {
    for(int i=16;i;i>>=1) x=fmaxf(x,__shfl_down_sync(~0u,x,i));
    return __shfl_sync(~0u,x,0);
}
__device__ inline float rms_scale(float s,int n,float eps) {
    __shared__ float sums[4];
    s=sum32(s);
    if(!(threadIdx.x%32)) sums[threadIdx.x/32]=s;
    __syncthreads();
    float ss=(sums[0]+sums[2])+(sums[1]+sums[3]);
    return 1.f/sqrtf(ss/float(n)+eps);
}
__device__ inline float rms(const float *x,int n,float eps) {
    float s=0;
    for(int i=threadIdx.x;i<n;i+=128) s+=x[i]*x[i];
    return rms_scale(s,n,eps);
}

extern "C" __global__ void normalize(const float *x,const float *weight,float *y,int n,float eps){
    x+=blockIdx.x*n;
    y+=blockIdx.x*n;
    float scale=rms(x,n,eps);
    for(int i=threadIdx.x;i<n;i+=128) y[i]=rounded((x[i]*scale)*weight[i]);
}

// Keep the FP32 residual for the skip path. Reuse the consumed projection
// output for the next normalized input, with the same lane order as rms.
extern "C" __global__ void residual_normalize(float *x,float *delta,const float *weight,int n,float eps){
    x+=blockIdx.x*n;
    delta+=blockIdx.x*n;
    float s=0;
    for(int i=threadIdx.x;i<n;i+=128){
        float v=__fadd_rn(x[i],delta[i]);
        x[i]=v;
        s+=v*v;
    }
    float scale=rms_scale(s,n,eps);
    for(int i=threadIdx.x;i<n;i+=128) delta[i]=rounded((x[i]*scale)*weight[i]);
}

// The first word packs the current panel start and exclusive valid end.
// Remaining words are leased page addresses, replaced on every submission.
typedef unsigned long long Word;
__device__ inline bf *page(const Word *table,int pos) {
    return reinterpret_cast<bf *>(table[1+pos/16]);
}

// Grid X covers all K heads, then only live Q heads, for each input row.
// Both halves read the original projection before either overwrites it.
extern "C" __global__ void rotary(float *q,const float *k,const float *v,const float *qn,
    const float *kn,const float *phases,const Word *table,int layer,
    int qheads,int kvheads,int skip,float eps){
    int pos=int(table[0]);
    int r=blockIdx.y,h=blockIdx.x,t=threadIdx.x;
    bool key=h<kvheads;
    if(!key && r<skip) return;
    int start=128*(key ? r*kvheads+h : (r-skip)*qheads+(h-kvheads));
    const float *x=(key?k:q)+start;
    const float *w=key?kn:qn;
    float scale=rms(x,128,eps);
    int other=t^64;
    float a=(x[t]*scale)*w[t], b=(x[other]*scale)*w[other];
    float sn=phases[128*r+2*(t%64)], cs=phases[128*r+2*(t%64)+1];
    float y=t<64?a*cs-b*sn:a*cs+b*sn;
    __syncthreads();
    if(key){
        int stride=128*kvheads,p=pos+r;
        bf *dst=page(table,p)+(32*layer+p%16)*stride+128*h+t;
        dst[0]=pack(y);
        dst[16*stride]=pack(v[start+t]);
    }else q[start+t]=rounded(y);
}

// One CTA loads each 64-position tile once for up to five rows and four
// sibling heads. Each warp owns one query. No score tensor or masked page
// reads survive the tile. The reduction order is independent of panel size.
extern "C" __global__ void attend(const float *q,const Word *table,float *out,
    int layer,int skip,int kvheads,int group){
    int first=int(table[0])+skip,live=int(table[0]>>32)-first;
    __shared__ bf keys[64][130];
    __shared__ bf values[64][128];
    int t=threadIdx.x,lane=t%32,warp=t/32;
    int kvhead=blockIdx.x,row=blockIdx.y*5+warp/group;
    int query=(row*kvheads*group+kvhead*group+warp%group)*128;
    int end=first+min(live, int(blockIdx.y+1)*5);
    int stride=128*kvheads;
    float m=-__int_as_float(0x7f800000),mass=0,acc[4]={};
    for(int base=0;base<end;base+=64){
        int count=min(64,end-base);
        for(int i=t;i<count*128;i+=blockDim.x){
            int j=i/128,c=i%128,p=base+j;
            const bf *src=page(table,p)+(32*layer+p%16)*stride+128*kvhead+c;
            keys[j][c]=src[0];
            values[j][c]=src[16*stride];
        }
        __syncthreads();
        int legal=min(64,first+row+1-base);
        if(row<live && legal>0){
            float a=0,b=0;
            // The padded key stride keeps adjacent positions in distinct banks.
            #pragma unroll 4
            for(int j=0;j<128;j++){
                float x=q[query+j];
                if(lane<legal) a+=x*unpack(keys[lane][j]);
                if(lane+32<legal) b+=x*unpack(keys[lane+32][j]);
            }
            const float inv=0.08838834764831845f;
            a=lane<legal?a*inv:-__int_as_float(0x7f800000);
            b=lane+32<legal?b*inv:-__int_as_float(0x7f800000);
            float high=fmaxf(m,max32(fmaxf(a,b)));
            float old=expf(m-high);
            a=expf(a-high); b=expf(b-high);
            mass=mass*old+sum32(a+b);
            m=high;
            #pragma unroll
            for(int j=0;j<4;j++) acc[j]*=old;
            for(int p=0;p<legal;p++){
                float weight=__shfl_sync(~0u,p<32?a:b,p%32);
                #pragma unroll
                for(int j=0;j<4;j++) acc[j]+=weight*unpack(values[p][32*j+lane]);
            }
        }
        __syncthreads();
    }
    if(row<live){
        #pragma unroll
        for(int j=0;j<4;j++) out[query+32*j+lane]=rounded(acc[j]/mass);
    }
}

extern "C" __global__ void add_residual(float *x,const float *delta,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) x[i]+=delta[i];
}

// As in packed.cu, lane i keeps the ordered FMA chain for columns i mod 32.
// The eight E2M1 magnitudes fit in two registers as the high bytes of FP16.
// Byte permutation preserves signed zero and avoids a digit-table load.
typedef unsigned char u8;
__device__ inline float weight(const u8 *row,int i,float tensor){
    const u8 *b=row+9*(i/16);
    unsigned code=b[0];
    float scale=code<8 ? code*(1.f/512.f) : __uint_as_float((code+960)<<20);
    unsigned d=(b[1+i%8]>>(4*((i/8)%2)))&15;
    unsigned mag=__byte_perm(0x3e3c3800,0x46444240,d&7)&255;
    unsigned short bits=(mag<<8)|((d&8)<<12);
    float digit;
    asm("cvt.f32.f16 %0,%1;" : "=f"(digit) : "h"(bits));
    return digit*(scale*tensor);
}

// One warp traverses a complete weight row once for the whole panel.
// For the paired projection each activation feeds both FP32 accumulators.
template<int B,bool pair=false>
__device__ inline void product(const u8 *w,float tensor,const float *x,float *out,
    int r,int rows,int width,int stride,int n,const u8 *up=nullptr,float us=0,const float *mix=nullptr){
    int lane=threadIdx.x%32;
    unsigned long long offset=(unsigned long long)r*stride;
    float dot[B]={},other[B]={};
    for(int i=lane;i<width;i+=32){
        float a=weight(w+offset,i,tensor);
        float b=pair?weight(up+offset,i,us):0;
        #pragma unroll
        for(int j=0;j<B;j++) if(B==1 || j<n){
            float v=x[j*width+i];
            dot[j]=__fmaf_rn(a,v,dot[j]);
            if(pair) other[j]=__fmaf_rn(b,v,other[j]);
        }
    }
    // Broadcast each reduction to the lane owning that token. The entire
    // panel's epilogue then needs just one warp-wide SiLU.
    float g=0,u=0;
    #pragma unroll
    for(int j=0;j<B;j++) if(B==1 || j<n){
        float a=sum32(dot[j]);
        float b=pair?sum32(other[j]):0;
        if(lane==j){g=a;u=b;}
    }
    if(lane>=n)return;
    if(pair){
        if(mix){
            const float *m=mix+4*r;
            float a=m[0]*g+m[1]*u,b=m[2]*g+m[3]*u;
            g=a;u=b;
        }
        g=rounded((g/(1.f+expf(-g)))*u);
    }
    out[lane*rows+r]=g;
}

// A single launch spans disjoint Q/K/V rows. When only the last query
// survives, K and V still consume every input and Q starts at the suffix.
template<int B>
__device__ inline void qkv(const u8 *q,const u8 *k,const u8 *v,const float *x,
    float *qo,float *ko,float *vo,int width,int stride,int qr,int kr,float qs,float ks,float vs,int n,int skip){
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(r>=qr+2*kr)return;
    bool query=r<qr,key=r<qr+kr;
    const u8 *w=query?q:key?k:v;
    float scale=query?qs:key?ks:vs;
    float *out=query?qo:key?ko:vo;
    int start=query?skip:0;
    r-=query?0:key?qr:qr+kr;
    product<B>(w,scale,x+start*width,out,r,query?qr:kr,width,stride,n-start);
}

// Separate entry points keep narrow panels independent of wide register use.
#define PROJECTIONS(B) \
extern "C" __global__ void project_##B(const u8 *w,const float *x,float *out, \
    int width,int stride,int rows,float scale,int n){ \
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32; \
    if(r<rows)product<B>(w,scale,x,out,r,rows,width,stride,n); \
} \
extern "C" __global__ void qkv_##B(const u8 *q,const u8 *k,const u8 *v,const float *x, \
    float *qo,float *ko,float *vo,int width,int stride,int qr,int kr,float qs,float ks,float vs,int n,int skip){ \
    qkv<B>(q,k,v,x,qo,ko,vo,width,stride,qr,kr,qs,ks,vs,n,skip); \
} \
extern "C" __global__ void gated_##B(const u8 *w,const u8 *up,const float *x,float *out, \
    int width,int stride,int rows,float scale,float us,int n,const float *mix,int has_mix){ \
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32; \
    if(r<rows)product<B,true>(w,scale,x,out,r,rows,width,stride,n,up,us,has_mix?mix:nullptr); \
}
PROJECTIONS(1)
PROJECTIONS(4)
PROJECTIONS(8)
PROJECTIONS(16)
