// Replicate the local binary32 sigmoid. Cubic coefficients from the Arm
// exp2f design (glibc sysdeps/ieee754/flt-32/e_exp2f_data.c, N = 32).
// Powers are independently rounded binary64 values for 2^(index/32).
__device__ __constant__ double powers[32] = {
    1.0, 1.0218971486541166, 1.0442737824274138, 1.0671404006768237,
    1.0905077326652577, 1.1143867425958924, 1.1387886347566916, 1.1637248587775775,
    1.189207115002721, 1.215247359980469, 1.241857812073484, 1.2690509571917332,
    1.2968395546510096, 1.3252366431597413, 1.3542555469368927, 1.383909881963832,
    1.4142135623730951, 1.4451808069770467, 1.4768261459394993, 1.5091644275934228,
    1.5422108254079407, 1.5759808451078865, 1.6104903319492543, 1.645755478153965,
    1.681792830507429, 1.718619298122478, 1.7562521603732995, 1.7947090750031072,
    1.8340080864093424, 1.8741676341103, 1.9152065613971474, 1.9571441241754002,
};

__device__ __forceinline__ float logistic(float g) {
    if (g>=18.f) return 1.f;
    if (g< -89.f) return 0.f;
    if (g!=g) return g;
    const double q=-double(g)*0x1.71547652b82fep5;
    const int k=__double2int_rn(q);
    const double r=q-double(k);
    const double a=__fma_rn(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
    const double b=__fma_rn(0x1.62e42ff0c52d6p-6, r, 1.);
    const double v=__fma_rn(a,r*r,b);
    // Adjust only the integer part of the base-2 exponent. For
    // -89 <= g < 18 all scales are normal binary64 numbers.
    unsigned long long bits=__double_as_longlong(powers[k & 31]);
    bits+=((unsigned long long)(k>>5))<<52;
    const float e=__double2float_rn(v*__longlong_as_double((long long)bits));
    return __fdiv_rn(1.f,__fadd_rn(1.f,e));
}

// Reuse the existing input arena. Layout: X, activated rank, Y, injection.
// Low and full gate panels reuse the output arena, in stream order.
extern "C" __global__ void mixer_low(float *arena, const float *down, int n, int rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*rows)return;
    float x=__fmul_rn(down[i],0.25f);
    int row=i/rows, c=i%rows;
    float *low=arena+8192*n;
    float g=logistic(x);
    if(c<256)low[row*256+c]=__fmul_rn(x,g);
    else low[(256+2048)*n+row*4+(c-256)]=__fmul_rn(2.f,g);
}

extern "C" __global__ void mixer_streams(float *arena, const float *gate, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*2048)return;
    int j=(i/2048)*8192+i%2048;
    float y=0.f;
    #pragma unroll
    for(int s=0;s<4;s++){
        float weight=logistic(gate[j+s*2048]);
        y=__fadd_rn(y,__fmul_rn(arena[j+s*2048],weight));
    }
    arena[(8192+256)*n+i]=__fmul_rn(y,0.25f);
}

// Routed gate and up occupy consecutive panels. The caller keeps the
// router weights beyond dst[n-1] for the subsequent ordered reduction.
extern "C" __global__ void expert_product(float *dst, const float *pair, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float g=pair[i];
    dst[i]=__fmul_rn(__fmul_rn(g,logistic(g)),pair[n+i]);
}

// Launch the active rows only. In reserves space for 64 prepared
// recurrent rows, then Z, the norm gains and a sticky validation word.
constexpr int rows=64, channels=8192, values=4096, head=128, pitch=8256;
constexpr int zg=rows*pitch, gain_at=zg+rows*values, bad_at=gain_at+head;
__device__ __forceinline__ void check_grid(float *in, float x) {
    if(!isfinite(x))atomicExch((unsigned int*)(in+bad_at),1u);
}

// Preserve the left-to-right binary32 norm of each 128-lane head.
// The pad makes simultaneous reads of different heads use different banks.
template<bool rms>
__device__ __forceinline__ void normalize_grid(float (&v)[8]) {
    __shared__ float squares[8][head+1];
    const int lane=threadIdx.x;
    #pragma unroll
    for(int i=0;i<8;i++)squares[i][lane]=__fmul_rn(v[i],v[i]);
    __syncthreads();
    if(lane<8){
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<head;i++)sum=__fadd_rn(sum,squares[lane][i]);
        if(rms)sum=__fmul_rn(sum,1.f/128.f);
        squares[lane][0]=__fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(sum,1.e-6f)));
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<8;i++)v[i]=__fmul_rn(v[i],squares[i][0]);
}

// QKVZ is followed by the beta/alpha projection, the three prior frames
// in time order, four coefficient rows and the host-computed scalar gates.
extern "C" __global__ void delta_taps(float *in,const float *raw) {
    const int t=blockIdx.y, start=blockIdx.x*8*head+threadIdx.x;
    const int stride=channels+values;
    const float *past=raw+rows*(stride+64);
    const float *w=past+3*channels;
    if(!blockIdx.x && threadIdx.x<64)in[t*pitch+channels+threadIdx.x]=w[4*channels+t*64+threadIdx.x];
    float v[8];
    #pragma unroll
    for(int i=0;i<8;i++){
        const int c=start+i*head;
        float q=0.f;
        #pragma unroll
        for(int j=0;j<4;j++){
            const int r=t+j;
            const float x=r<3 ? past[r*channels+c] : raw[(r-3)*stride+c];
            if(j==3)check_grid(in,x);
            const float prod=__fmul_rn(x,w[j*channels+c]);
            q=j ? __fadd_rn(q,prod) : prod;
        }
        v[i]=__fmul_rn(q,logistic(q));
        if(blockIdx.x>=4){
            const float z=raw[t*stride+c+4096];
            check_grid(in,z);
            in[zg+t*values+c-4096]=z;
        }
    }
    if(blockIdx.x<4)normalize_grid<false>(v);
    #pragma unroll
    for(int i=0;i<8;i++){
        float a=v[i];
        if(blockIdx.x<2)a=__fmul_rn(a,__fdiv_rn(1.f,__fsqrt_rn(128.f)));
        check_grid(in,a);
        in[t*pitch+start+i*head]=a;
    }
}

// The last projection reads only the leading 64 x 4096 elements of in.
extern "C" __global__ void delta_gate(float *in,const float *out) {
    const int first=blockIdx.x*8*head+threadIdx.x;
    float v[8];
    #pragma unroll
    for(int i=0;i<8;i++){
        v[i]=out[first+i*head];
        check_grid(in,v[i]);
    }
    normalize_grid<true>(v);
    #pragma unroll
    for(int i=0;i<8;i++){
        const int k=first+i*head;
        float h=__fmul_rn(v[i],in[gain_at+threadIdx.x]);
        in[k]=__fmul_rn(h,logistic(in[zg+k]));
    }
}

// The four residual streams stay on one device between successive
// mixers. Each stream has its own RMS denominator. The eight independent
// sums and the final scalar fold match the original host evaluation.
extern "C" __global__ void hc_norm(float *out,const float *state,const float *gain) {
    __shared__ float square[2048];
    __shared__ float inverse;
    const int id=threadIdx.x;
    const int start=blockIdx.x*2048;
    float x[8];
    #pragma unroll
    for(int j=0;j<8;j++){
        const int i=id+j*256;
        x[j]=state[start+i];
        square[i]=__fmul_rn(x[j],x[j]);
    }
    __syncthreads();
    if(id<8) {
        float s=0.f;
        #pragma unroll 16
        for(int i=id;i<2048;i+=8)s=__fadd_rn(s,square[i]);
        square[id]=s;
    }
    __syncthreads();
    if(!id){
        float total=0.f;
        #pragma unroll
        for(int i=0;i<8;i++)total=__fadd_rn(total,square[i]);
        inverse=__fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(__fmul_rn(total,1.f/2048.f),1.e-6f)));
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<8;j++){
        const int i=id+j*256;
        out[start+i]=__fmul_rn(__fmul_rn(x[j],inverse),gain[(blockIdx.x%4)*2048+i]);
    }
}

extern "C" __global__ void hc_add(float *state,const float *branch,int n) {
    const int t=blockIdx.x/8;
    const int i=(blockIdx.x%8)*256+threadIdx.x;
    const float v=branch[t*2048+i];
    #pragma unroll
    for(int stream=0;stream<4;stream++){
        const int pos=t*4+stream;
        const int at=pos*2048+i;
        state[at]=__fadd_rn(state[at],__fmul_rn(branch[n*2048+pos],v));
    }
}
