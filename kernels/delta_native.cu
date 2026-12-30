// Native DeltaNet: compile with scripts/compile_ptx.py delta_native.cu (--fmad=false).
// One block per value head. Lane i owns column i, so base and innovation
// loads coalesce. All products and sums below have the CPU program's order.
constexpr int W=128, K=2048, V=4096, H=32, R=6176, X=8256, TILE=16;

// All rows see the same frozen matrix. Keep two sums per row in registers
// through the entire j loop. Stage the completed pairs for dynamic indexing
// by the causal solve. Each lane reads only its own column, even after a fold.
template<int N>
__device__ __forceinline__ bool contract(
    const float *base, const float *closed, float *next, const float *input,
    int fold, int count, bool zero_base, const float *prior, float old_scale,
    float2 dots[][W])
{
    const int h=blockIdx.x, i=threadIdx.x, g=(h%16)*W, v=h*W;
    // Coalesce key/query loads, then broadcast each pair to all value
    // lanes. Zero-padding avoids a per-cell branch on partial tiles.
    if (N>1) {
        #pragma unroll
        for (int r=0; r<N; ++r) {
            float2 pair={};
            if (r<count) pair={input[r*X+K+g+i], input[r*X+g+i]};
            dots[r][i]=pair;
        }
        __syncthreads();
    }
    float2 acc[N]={};
    bool valid=true;
    for (int j=0; j<W; ++j) {
        const int index=(v+j)*W+i;
        float cell=zero_base ? 0.f : base[index];
        if (fold) {
            // Even the first fold must multiply +0 by a signed old_scale.
            cell*=old_scale;
            for (int s=0; s<fold; ++s) {
                const float *r=closed+s*R;
                cell+=(prior[s]*r[H+g+j])*r[H+K+v+i];
            }
            valid &= isfinite(cell);
            next[index]=cell;
        }
        #pragma unroll
        for (int r=0; r<N; ++r) {
            acc[r].x+=cell*(N==1 ? input[K+g+j] : dots[r][j].x);
            acc[r].y+=cell*(N==1 ? input[g+j] : dots[r][j].y);
        }
    }
    // Reuse shared memory only after all warps finish reading the operands.
    if (N>1) __syncthreads();
    #pragma unroll
    for (int r=0; r<N; ++r) dots[r][i]=acc[r];
    return valid;
}

extern "C" __global__ void delta_native(
    const float *base, const float *closed, float *next, float *records,
    const float *input, float *output, int fold, int start, int rows, int zero_base)
{
    const int h=blockIdx.x, i=threadIdx.x, g=(h%16)*W, v=h*W;
    __shared__ float prior[64], old_scale;
    __shared__ float weight[64], scale, lower[64], query[64], diagonal;
    __shared__ float2 dots[TILE][W];
    if (fold && !i) {
        float product=1;
        for (int j=fold-1; j>=0; --j) {
            prior[j]=product;
            product*=closed[j*R+h];
        }
        old_scale=product;
    }
    __syncthreads();

    for (int t=0; t<rows; ++t) {
        const int n=start+t;
        const float *x=input+t*X, *q=x+g, *k=x+K+g;
        const float decay=x[8192+h], beta=x[8224+h];
        if (!i) {
            float product=decay;
            for (int j=n-1; j>=0; --j) {
                weight[j]=product;
                product*=records[j*R+h];
            }
            scale=product;
            records[n*R+h]=decay;
        }
        if (h<16) records[n*R+H+g+i]=k[i];
        __syncthreads();

        // Never read keys written by another block in this launch.
        if (i<=n) {
            const float *key=i<start ? records+i*R+H+g : input+(i-start)*X+K+g;
            float kk=0, kq=0;
            for (int j=0; j<W; ++j) {
                const float a=key[j];
                kk+=a*k[j];
                kq+=a*q[j];
            }
            if (i==n) diagonal=kq;
            else {
                lower[i]=(beta*weight[i])*kk;
                query[i]=weight[i]*kq;
            }
        }
        // For an implicit all-+0 base both sums stay +0 for finite inputs.
        const int row=t%TILE;
        bool valid=true;
        float prediction=0, y=0;
        if (fold || !zero_base) {
            if (!row) {
                const float *matrix=fold && t ? next : base;
                const int close=t ? 0 : fold;
                const bool zero=!t && zero_base;
                const float product=close ? old_scale : 1.f;
                const int count=rows-t;
                if (count==1)
                    valid=contract<1>(matrix,closed,next,x,close,1,zero,prior,product,dots);
                else if (count<=4)
                    valid=contract<4>(matrix,closed,next,x,close,count,zero,prior,product,dots);
                else if (count<=8)
                    valid=contract<8>(matrix,closed,next,x,close,count,zero,prior,product,dots);
                else
                    valid=contract<TILE>(matrix,closed,next,x,close,count,zero,prior,product,dots);
            }
            prediction=dots[row][i].x;
            y=dots[row][i].y;
        }
        __syncthreads();
        float d=(x[2*K+v+i]-scale*prediction)*beta;
        y*=scale;
        for (int j=0; j<n; ++j) {
            const float previous=records[j*R+H+K+v+i];
            d-=lower[j]*previous;
            y+=query[j]*previous;
        }
        y+=diagonal*d;
        records[n*R+H+K+v+i]=d;
        // The host checks every returned word before publishing any state.
        // Mark this lane's first result on a bad fold, or any bad innovation.
        output[t*V+v+i]=valid && isfinite(d) ? y : __int_as_float(0x7fc00000);
        __syncthreads();
    }
}
