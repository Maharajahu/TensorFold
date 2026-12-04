#pragma once

namespace tf_inkling_mini {

// The bank of residual streams is frozen throughout one recurrent pass. Compute
// its messages for all 48 controller queries in parallel before the first visit.
__global__ void prepare_bank(Streams bank, const float* q, const float* kv, float* cache,
                             Bf* normalized, int capacity) {
    const int slot = blockIdx.y, row = blockIdx.x;
    const int layer = slot / 4, kind = slot % 4;
    const float* query = kind == 0 || kind == 3
        ? q + (2 * layer + (kind == 3)) * width
        : kv + (2 * layer + kind - 1) * width;
    __shared__ MixExactScratch scratch;
    __shared__ float squares[8];
    const int offset = row * width, target = (slot * capacity + row) * width;
    mix_exact_coefficients<1>(bank, query, offset, scratch);
    float values[width / 256], sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < width / 256; ++i) {
        const int column = threadIdx.x + i * 256;
        const float v = mix_exact_value(bank, scratch.coefficients, offset + column);
        values[i] = v;
        cache[target + column] = v;
        sum += v * v;
    }
    const float scale = rsqrtf(block_sum(sum, squares) / width + 1e-6f);
    #pragma unroll
    for (int i = 0; i < width / 256; ++i)
        normalized[target + threadIdx.x + i * 256] = bf(values[i] * scale);
}

__global__ void prepare_controller_pair(const float* x, const Bf* normalized_message, Bf* pairs) {
    __shared__ float squares[8];
    const int source = blockIdx.x * width, dest = blockIdx.x * 2 * width;
    float v[width / 256], sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < width / 256; ++i) {
        const int c = threadIdx.x + i * 256;
        v[i] = x[source + c];
        pairs[dest + width + c] = normalized_message[source + c];
        sum += v[i] * v[i];
    }
    const float scale = rsqrtf(block_sum(sum, squares) / width + 1e-6f);
    #pragma unroll
    for (int i = 0; i < width / 256; ++i) pairs[dest + threadIdx.x + i * 256] = bf(v[i] * scale);
}

// Four distinct queries consume each frozen bank row once. Keep only their
// coefficients until the individual controllers run, rather than 48 full vectors.
__global__ void prefill_bank_coefficients(Streams bank,const float* q,const float* kv,float* coeff,int pitch){
    constexpr int kinds=4;
    __shared__ float partial[kinds+1][8],norm[max_blocks],scores[kinds][max_blocks];
    const int row=blockIdx.x,layer=blockIdx.y,t=threadIdx.x,lane=t&31;
    const float* queries[kinds]={q+2*layer*width,kv+2*layer*width,kv+(2*layer+1)*width,q+(2*layer+1)*width};
    for(int stream=0;stream<bank.count;++stream){
        float sq=0,dot[kinds]{};
        for(int c=t;c<width;c+=256){
            const float v=bank.rows[stream][row*width+c];
            sq+=v*v;
            #pragma unroll
            for(int j=0;j<kinds;++j)dot[j]+=v*queries[j][c];
        }
        sq=warp_sum(sq);
        if(lane==0)partial[kinds][t/32]=sq;
        #pragma unroll
        for(int j=0;j<kinds;++j){dot[j]=warp_sum(dot[j]);if(lane==0)partial[j][t/32]=dot[j];}
        __syncthreads();
        if(t<32){
            const float sum=warp_sum(lane<8?partial[kinds][lane]:0.f);
            const float inverse=rsqrtf(sum/width+1e-6f);
            if(lane==0)norm[stream]=inverse;
            #pragma unroll
            for(int j=0;j<kinds;++j){
                const float score=warp_sum(lane<8?partial[j][lane]:0.f);
                if(lane==0)scores[j][stream]=score*inverse*(1.0f/48.0f);
            }
        }
        __syncthreads();
    }
    if(t<kinds){
        float best=scores[t][0];
        for(int j=1;j<bank.count;++j)best=fmaxf(best,scores[t][j]);
        float sum=0;
        for(int j=0;j<bank.count;++j)sum+=(scores[t][j]=expf(scores[t][j]-best));
        for(int j=0;j<bank.count;++j)
            coeff[((layer*kinds+t)*pitch+row)*max_blocks+j]=scores[t][j]*(norm[j]/sum);
    }
}
__global__ void prefill_controller_pairs(Streams bank,const float* coeff,const float* x,float* msg,Bf* pair){
    __shared__ float partial_x[8],partial_m[8];
    const int r=blockIdx.x,t=threadIdx.x,off=r*width;
    float xv[width/256],mv[width/256],sx=0,sm=0;
    #pragma unroll
    for(int i=0;i<width/256;++i){
        const int c=t+i*256;
        xv[i]=x[off+c];float value=0;
        for(int s=0;s<bank.count;++s)value+=coeff[r*max_blocks+s]*bank.rows[s][off+c];
        mv[i]=value;msg[off+c]=value;sx+=xv[i]*xv[i];sm+=value*value;
    }
    const float nx=rsqrtf(block_sum(sx,partial_x)/width+1e-6f);
    const float nm=rsqrtf(block_sum(sm,partial_m)/width+1e-6f);
    #pragma unroll
    for(int i=0;i<width/256;++i){
        const int c=t+i*256;
        pair[2*off+c]=bf(xv[i]*nx);
        pair[2*off+width+c]=bf(mv[i]*nm);
    }
}
} // namespace tf_inkling_mini
