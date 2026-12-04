#pragma once
namespace tf_inkling_mini {
constexpr int dp_pair_rows=16;
__global__ void prepare_bank_pairs_exact(Streams bank,const float* q,const float* kv,float* cache,Bf* slot_pairs,int capacity){
    const int slot=blockIdx.y,row=blockIdx.x,layer=slot/4,kind=slot%4;
    const float* query=kind==0||kind==3?q+(2*layer+(kind==3))*width:kv+(2*layer+kind-1)*width;
    __shared__ MixExactScratch scratch;
    __shared__ float squares[8];
    const int offset=row*width,target=(slot*capacity+row)*width;
    mix_exact_coefficients<1>(bank,query,offset,scratch);
    float values[width/256],sum=0.0f;
    #pragma unroll
    for(int i=0;i<width/256;i++){
        const int c=threadIdx.x+i*256;
        const float v=mix_exact_value(bank,scratch.coefficients,offset+c);
        values[i]=v; cache[target+c]=v; sum+=v*v;
    }
    const float scale=rsqrtf(block_sum(sum,squares)/width+1e-6f);
    Bf* dst=slot_pairs+(slot*dp_pair_rows+row)*2*width+width;
    #pragma unroll
    for(int i=0;i<width/256;i++)dst[threadIdx.x+i*256]=bf(values[i]*scale);
}

template<int kinds> __global__ void mix_pairs_exact(Streams in,const float* query,float* raw,Bf* slot_pairs){
    static_assert(kinds==1||kinds==3);
    __shared__ MixExactScratch scratch;
    __shared__ float row_values[width],squares[8],s;
    const int row=blockIdx.x,offset=row*width,t=threadIdx.x;
    mix_exact_coefficients<2>(in,query,offset,scratch);
    // Compute each original FP32 mix value once, then preserve exact materialization in both stores.
    for(int c=t;c<width;c+=512){
        const float v=mix_exact_value(in,scratch.coefficients,offset+c);
        raw[offset+c]=v;
        row_values[c]=v;
    }
    __syncthreads();
    if(t<256){
        float sum=0.0f;
        #pragma unroll
        for(int i=0;i<width/256;i++){
            const float v=row_values[t+i*256]; sum+=v*v;
        }
        sum=warp_sum(sum);
        if((t&31)==0)squares[t>>5]=sum;
    }
    __syncthreads();
    if(t<32){
        float z=t<8?squares[t]:0.0f;
        z=warp_sum(z);
        if(t==0)s=rsqrtf(z/width+1e-6f);
    }
    __syncthreads();
    for(int c=t;c<width;c+=512){
        const Bf y=bf(row_values[c]*s);
        #pragma unroll
        for(int k=0;k<kinds;k++)slot_pairs[(k*dp_pair_rows+row)*2*width+c]=y;
    }
}
} // namespace tf_inkling_mini
