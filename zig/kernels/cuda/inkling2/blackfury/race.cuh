#pragma once
// Both provisional bounds apply only to sampling. Every possible winner uses the original double score.
namespace tf_inkling_mini {
struct MaxBound {
    __device__ double operator()(double a,double b)const{return fmax(a,b);}
};
template<int threads,int items,bool block_bound,bool report=false>
__global__ void bounded_race(const float* logits,int stride,int count,SamplingRule rule,int position,
                             SampleWinner* parts,unsigned* diagnostics=nullptr){
    using Max=cub::BlockReduce<double,threads>;
    using PickBest=cub::BlockReduce<SampleWinner,threads>;
    using Counts=cub::BlockReduce<unsigned,threads>;
    __shared__ union { typename Max::TempStorage lower;typename PickBest::TempStorage pick;typename Counts::TempStorage count; } tmp;
    __shared__ double shared_lower;
    constexpr int span=threads*items;
    const int base_id=blockIdx.x*span+threadIdx.x;
    const uint64_t key=sample_mix(sample_mix(rule.seed+0x9e3779b97f4a7c15ULL)^
                         (uint64_t(position+blockIdx.y)*0xd1b54a32d192ed03ULL));
    const float* row=logits+size_t(blockIdx.y)*stride;
    uint64_t bits[items];
    float l[items];
    int invalid=0;
    double lb=-INFINITY;
    #pragma unroll
    for(int p=0;p<items;++p){
        const int token=base_id+p*threads;
        if(token<count){
            const float raw=row[token];
            invalid|=!isfinite(raw);
            l[p]=capped_logit(raw);
            bits[p]=sample_mix(key^uint64_t(token))>>12;
            const int k=__clzll(((1ULL<<52)-1)^bits[p])-11;
            // For k>=2, u>=1/2 and -ln(u) <= 2(1-u) < 2^(2-k).
            // At k=1 the smallest representable u is 2^-53 and its noise exceeds -4.
            const double low=k==1?-4.0:0.69*(k-2)-0.001;
            lb=fmax(lb,__fma_rd(rule.temperature,low,double(l[p])));
        }else {l[p]=-INFINITY;bits[p]=0;}
    }
    if constexpr(block_bound){
        double full=Max(tmp.lower).Reduce(lb,MaxBound{});
        if(threadIdx.x==0)shared_lower=full;
        __syncthreads();
        lb=shared_lower;
    }else{
        for(int s=16;s;s>>=1)lb=fmax(lb,__shfl_xor_sync(0xffffffffu,lb,s));
    }
    SampleWinner best{-INFINITY,INT_MAX,invalid};
    unsigned evaluated=0;
    #pragma unroll
    for(int p=0;p<items;++p){
        const int token=base_id+p*threads;
        if(token>=count)continue;
        const int k=__clzll(((1ULL<<52)-1)^bits[p])-11;
        // -ln(u)>=1-u>=2^-k. 0.70*k strictly exceeds k*ln(2), including the last bin.
        const double upper=__fma_ru(rule.temperature,0.70*k,double(l[p]));
        if(upper>=lb){
            const double u=(double(bits[p])+0.5)*0x1p-52;
            const double score=double(l[p])-rule.temperature*log(-log(u));
            best=BestSample{}(best,SampleWinner{score,token,0});++evaluated;
        }
    }
    if constexpr(block_bound)__syncthreads();
    const auto winner=PickBest(tmp.pick).Reduce(best,BestSample{});
    if(!threadIdx.x)parts[blockIdx.y*gridDim.x+blockIdx.x]=winner;
    if constexpr(report){
        __syncthreads();
        const unsigned n=Counts(tmp.count).Sum(evaluated);
        if(!threadIdx.x)diagnostics[blockIdx.y*gridDim.x+blockIdx.x]=n;
    }
}
template<int threads>
__global__ void finish_race(const SampleWinner* parts,int n,Pick* output){
    using R=cub::BlockReduce<SampleWinner,threads>;
    __shared__ typename R::TempStorage tmp;
    SampleWinner local{-INFINITY,INT_MAX,0};
    for(int i=threadIdx.x;i<n;i+=threads)local=BestSample{}(local,parts[blockIdx.x*n+i]);
    const auto v=R(tmp).Reduce(local,BestSample{});
    if(!threadIdx.x)output[blockIdx.x]={float(v.score),v.token,v.invalid};
}
}
