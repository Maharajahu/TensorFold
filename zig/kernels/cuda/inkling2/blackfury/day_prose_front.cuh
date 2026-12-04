#pragma once
namespace prose_front {
using namespace tf_inkling_mini;
template<bool fast> __device__ __forceinline__ void select(const float* logits,const float* bias,int row,int* ids,float* probs,int* local){
    const int lane=threadIdx.x&31;
    float raw[4],score[4];int index[4];
    #pragma unroll
    for(int i=0;i<4;++i){
        index[i]=fast?4*lane+i:32*i+lane;
        raw[i]=sigmoid(logits[row*experts+index[i]]);
        score[i]=raw[i]+bias[index[i]];
    }
    if constexpr(fast){
        #pragma unroll
        for(int a=0;a<3;++a){
            #pragma unroll
            for(int j=3;j>a;--j)if(score[j]>score[j-1]){
                const float x=score[j];score[j]=score[j-1];score[j-1]=x;
                const float y=raw[j];raw[j]=raw[j-1];raw[j-1]=y;
                const int e=index[j];index[j]=index[j-1];index[j-1]=e;
            }
        }
    }
    float total=0,weight=0;int expert=0;
    #pragma unroll
    for(int j=0;j<top;++j){
        int g=0;
        if constexpr(!fast){
            #pragma unroll
            for(int i=1;i<4;++i)if(score[i]>score[g])g=i;
        }
        const float high=score[g];const unsigned bits=__float_as_uint(high==0.f?0.f:high);
        const unsigned key=bits^((bits>>31)?0xffffffffu:0x80000000u);
        const unsigned maxkey=__reduce_max_sync(0xffffffffu,key);
        int owner,best;
        if constexpr(fast){
            owner=__ffs(__ballot_sync(0xffffffffu,key==maxkey))-1;
            best=__shfl_sync(0xffffffffu,index[g],owner);
        }else{
            best=__reduce_min_sync(0xffffffffu,key==maxkey?index[g]:experts);owner=best&31;
        }
        const float v=__shfl_sync(0xffffffffu,raw[g],owner);
        if(lane==owner){
            if constexpr(fast){
                #pragma unroll
                for(int i=0;i<3;++i){raw[i]=raw[i+1];score[i]=score[i+1];index[i]=index[i+1];}
                score[3]=-INFINITY;
            }else score[g]=-INFINITY;
        }
        if(lane==j){expert=best;weight=v;}total+=v;
    }
    if(lane<top){
        const int i=row*top+lane;ids[i]=expert;probs[i]=weight*(8.f/(total+1e-20f));if(local)local[i]=expert;
    }
}
__device__ __forceinline__ void plan(const int* local,int n,unsigned long long* groups){
    __shared__ unsigned long long mask[experts];
    __shared__ int offset[64],warp0;
    const unsigned s=threadIdx.x;
    mask[s]=0;
    __syncthreads();
    const int e=s<n?local[s]:0;
    const auto bit=1ull<<(s&63);
    if(s<n)atomicOr(mask+e,bit);
    __syncthreads();
    const auto matches=mask[e];int prev=__popcll(matches&(bit-1)),first=__ffsll(matches)-1;
    int need=s<n && prev==0?(__popcll(matches)+1)/2:0,acc=need;
    #pragma unroll
    for(int d=1;d<32;d*=2){int v=__shfl_up_sync(0xffffffffu,acc,d);if((s&31)>=d)acc+=v;}
    if(s==31)warp0=acc;
    if(s<64)offset[s]=acc-need;
    if(s<n)groups[s]=0;
    __syncthreads();
    if(s>=n || (prev&1))return;
    int group=offset[first]+(first>=32?warp0:0)+prev/2;
    int next=__ffsll(matches&~(bit|(bit-1)));
    groups[group]=s+1|(static_cast<unsigned long long>(next)<<32);
}
template<bool fast,bool fused> __global__ void front(const float* logits,const float* bias,const Bf* input,
    Bf* rounded,float* maxima,int* ids,float* weights,unsigned long long* groups,int rows){
    const int b=blockIdx.x;
    if(b<rows){quantize_expert_row<true,width>(input+b*width,rounded+b*width,maxima+b);return;}
    const int warp=threadIdx.x>>5;
    if constexpr(fused){
        __shared__ int local[64];
        for(int r=warp;r<rows;r+=4)select<fast>(logits,bias,r,ids,weights,local);
        __syncthreads();plan(local,rows*top,groups);
    }else{
        int r=(b-rows)*4+warp;
        if(r<rows)select<fast>(logits,bias,r,ids,weights,nullptr);
    }
}
}
