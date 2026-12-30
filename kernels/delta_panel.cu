// Ordered FP32 program. Rebuild with scripts/compile_ptx.py delta_panel.cu.
// The existing native journal, decay order and block cuts remain canonical.
constexpr int W=128, K=2048, V=4096, H=32, R=6176, X=8256;
constexpr int ROWS=16, SOLVE=8;

// 16 independent eight-key-row strips per head. Work in the same order
// down the old journal for each cell, sharing the rounded weight times key.
extern "C" __global__ void delta_close(
    const float *base, const float *closed, float *next, int fold, int zero_base) {
    const int h=blockIdx.x, i=threadIdx.x, offset=blockIdx.y*8;
    const int g=(h%16)*W, v=h*W;
    __shared__ float weight[64], scale, keys[64][8];
    if(i<fold)weight[i]=closed[i*R+h];
    __syncthreads();
    if(i==0){
        float p=1.f;
        for(int j=fold-1;j>=0;--j){
            float decay=weight[j];
            weight[j]=p;
            p*=decay;
        }
        scale=p;
    }
    __syncthreads();
    if(i<fold){
        #pragma unroll
        for(int a=0;a<8;++a) keys[i][a]=weight[i]*closed[i*R+H+g+offset+a];
    }
    __syncthreads();
    float c[8];
    #pragma unroll
    for(int a=0;a<8;++a)
        c[a]=scale*(zero_base ? 0.f : base[(v+offset+a)*W+i]);
    for(int j=0;j<fold;++j){
        float d=closed[j*R+H+K+v+i];
        #pragma unroll
        for(int a=0;a<8;++a)c[a]+=keys[j][a]*d;
    }
    // Every column is consumed by a full contraction on the same stream.
    // Poison invalid cells even if a coefficient in the contraction is zero.
    #pragma unroll
    for(int a=0;a<8;++a)
        next[(v+offset+a)*W+i]=isfinite(c[a])?c[a]:__int_as_float(0x7fc00000);
}

// First 32 blocks of each time tile contract base columns. The remaining
// 16 blocks contract prior keys once for both users of the key head.
// Scratch consists of rows*4096 float2 dots then rows*16*64 float2 pairs.
extern "C" __global__ void delta_products(
    const float *base, const float *old, const float *input, float2 *scratch,
    int start, int rows, int zero_base) {
    const int h=blockIdx.x, i=threadIdx.x, at=blockIdx.y*ROWS;
    const int g=(h%16)*W, v=h*W;
    const bool keys=h>=H;
    const int count=start+at+ROWS;
    __shared__ float2 qk[ROWS][W];
    __shared__ float prior[64][17];
    float2 a[ROWS]={};
    if(keys || !zero_base){
        #pragma unroll
        for(int r=0;r<ROWS;++r){
            const float *x=input+(at+r)*X+g;
            qk[r][i]={x[K+i],x[i]};
        }
        __syncthreads();
        #pragma unroll 1
        for(int first=0;first<W;first+=16){
            if(keys){
                // Cooperative transpose of 16 consecutive coordinates.
                for(int s=i/16;s<count;s+=8){
                    const float *k=s<start?old+s*R+H+g:input+(s-start)*X+K+g;
                    prior[s][i%16]=k[first+i%16];
                }
                __syncthreads();
            }
            if(!keys || i<count){
                #pragma unroll 4
                for(int j=0;j<16;++j){
                    float value=keys?prior[i][j]:base[(v+first+j)*W+i];
                    #pragma unroll
                    for(int r=0;r<ROWS;++r){
                        a[r].x+=value*qk[r][first+j].x;
                        a[r].y+=value*qk[r][first+j].y;
                    }
                }
            }
            if(keys)__syncthreads();
        }
    }
    if(!keys || i<count){
        #pragma unroll
        for(int r=0;r<ROWS;++r){
            int t=at+r;
            int index=keys ? rows*V+((h-H)*rows+t)*64+i : t*V+v+i;
            scratch[index]=a[r];
        }
    }
}

// Each lane owns all rows in its value column. Only coefficients are
// shared across lanes. The two heads sharing a key retain distinct decays.
extern "C" __global__ void delta_forward(
    float *records, const float *input, float *output, const float2 *scratch,
    int start, int rows) {
    const int h=blockIdx.x, i=threadIdx.x, g=(h%16)*W, v=h*W;
    __shared__ float decay[64];
    __shared__ float2 coeff[64][64];
    if(i<start+rows)
        decay[i]=i<start?records[i*R+h]:input[(i-start)*X+8192+h];
    __syncthreads();
    if(i<rows){
        int n=start+i;
        const float2 *pairs=scratch+rows*V+((h%16)*rows+i)*64;
        float beta=input[i*X+8224+h], scale=decay[n];
        records[n*R+h]=scale;
        for(int j=n-1;j>=0;--j){
            coeff[i][j]={(beta*scale)*pairs[j].x,scale*pairs[j].y};
            scale*=decay[j];
        }
        coeff[i][n]={scale,pairs[n].y};
    }
    __syncthreads();
    for(int at=0;at<rows;at+=SOLVE){
        float d[SOLVE],y[SOLVE],diag[SOLVE];
        #pragma unroll
        for(int r=0;r<SOLVE;++r){
            int t=at+r;
            const float2 diag_pair=coeff[t][start+t];
            const float2 dot=scratch[t*V+v+i];
            const float *x=input+t*X;
            if(h<16)records[(start+t)*R+H+g+i]=x[K+g+i];
            d[r]=(x[2*K+v+i]-diag_pair.x*dot.x)*x[8224+h];
            y[r]=dot.y*diag_pair.x;
            diag[r]=diag_pair.y;
        }
        // All eight new accumulators consume this prior innovation.
        for(int j=0;j<start+at;++j){
            float previous=records[j*R+H+K+v+i];
            #pragma unroll
            for(int r=0;r<SOLVE;++r){
                float2 a=coeff[at+r][j];
                d[r]-=a.x*previous;
                y[r]+=a.y*previous;
            }
        }
        #pragma unroll
        for(int r=0;r<SOLVE;++r){
            int t=at+r, n=start+t;
            records[n*R+H+K+v+i]=d[r];
            y[r]+=diag[r]*d[r];
            output[t*V+v+i]=isfinite(d[r])?y[r]:__int_as_float(0x7fc00000);
            #pragma unroll
            for(int k=r+1;k<SOLVE;++k){
                float2 a=coeff[at+k][n];
                d[k]-=a.x*d[r];
                y[k]+=a.y*d[r];
            }
        }
    }
}
