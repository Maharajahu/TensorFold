#pragma once
namespace day_routes {
template<int warps,bool contiguous,bool sorted,bool combine>
__global__ void route(const float* logits,const float* bias,int* indices,float* probabilities,
                      int* counts,int* slots,int rows,int grouped) {
    using namespace tf_inkling_mini;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,r=blockIdx.x*warps+warp;
    // The last CTA may have incomplete rows. Predicated loads allow all warps
    // to participate in the optional CTA staging below.
    int ec[4];float raw[4],score[4];
    float4 x{},b{};
    if constexpr(contiguous){if(r<rows){
        x=reinterpret_cast<const float4*>(logits+size_t(r)*experts)[lane];
        b=reinterpret_cast<const float4*>(bias)[lane];
    }}
    #pragma unroll
    for(int i=0;i<4;++i){
        ec[i]=contiguous?4*lane+i:32*i+lane;
        const float logit=contiguous?(&x.x)[i]:(r<rows?logits[size_t(r)*experts+ec[i]]:0.f);
        raw[i]=sigmoid(logit);
        score[i]=raw[i]+(contiguous?(&b.x)[i]:bias[ec[i]]);
    }
    if constexpr(sorted){
        #pragma unroll
        for(int a=0;a<3;++a){
            #pragma unroll
            for(int j=3;j>a;--j){
                if(score[j]>score[j-1] || (score[j]==score[j-1] && ec[j]<ec[j-1])){
                    float s=score[j-1];score[j-1]=score[j];score[j]=s;
                    s=raw[j-1];raw[j-1]=raw[j];raw[j]=s;
                    int e=ec[j-1];ec[j-1]=ec[j];ec[j]=e;
                }
            }
        }
    }
    int winner_id=0;float winner_weight=0,total=0;
    #pragma unroll
    for(int j=0;j<top;++j){
        int best=0;
        if constexpr(!sorted){
            #pragma unroll
            for(int i=1;i<4;++i)if(score[i]>score[best])best=i;
        }
        const float a=score[best];
        const unsigned bits=__float_as_uint(a==0.f?0.f:a);
        const unsigned key=bits^((bits>>31)?0xffffffffu:0x80000000u);
        const unsigned maximum=__reduce_max_sync(0xffffffffu,key);
        int winner,own;
        if constexpr(contiguous){
            own=__ffs(__ballot_sync(0xffffffffu,key==maximum))-1;
            winner=__shfl_sync(0xffffffffu,ec[best],own);
        }else{
            winner=__reduce_min_sync(0xffffffffu,key==maximum?ec[best]:experts);own=winner&31;
        }
        const float rw=__shfl_sync(0xffffffffu,raw[best],own);
        if(lane==j){winner_id=winner;winner_weight=rw;}total+=rw;
        if(lane==own){
            if constexpr(sorted){
                #pragma unroll
                for(int i=0;i<3;++i){score[i]=score[i+1];raw[i]=raw[i+1];ec[i]=ec[i+1];}
                score[3]=-INFINITY;
            }else score[best]=-INFINITY;
        }
    }
    if(lane<top && r<rows){
        const int slot=r*top+lane;indices[slot]=winner_id;
        probabilities[slot]=winner_weight*(8.f/(total+1e-20f));
        if constexpr(!combine)if(grouped)slots[winner_id*rows+atomicAdd(counts+winner_id,1)]=slot;
    }
    if constexpr(combine){
        if(!grouped)return;
        __shared__ int local[warps*top];
        if(lane<top)local[warp*top+lane]=winner_id;
        __syncthreads();
        if(threadIdx.x<warps*top){
            const int slot=blockIdx.x*warps*top+threadIdx.x;
            const auto mask=__activemask();
            const unsigned live=__ballot_sync(mask,slot<rows*top);
            if(slot<rows*top){
                const int e=local[threadIdx.x];
                const unsigned same=__match_any_sync(live,e);const int leader=__ffs(same)-1;
                const int start=lane==leader?atomicAdd(counts+e,__popc(same)):0;
                slots[size_t(e)*rows+__shfl_sync(live,start,leader)+__popc(same&((1u<<lane)-1u))]=slot;
            }
        }
    }
}
}
