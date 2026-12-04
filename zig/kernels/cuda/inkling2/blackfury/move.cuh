namespace ink2p {
template<bool key,int threads,bool clean>
__device__ __forceinline__ void edgeMove(uint16_t* out,const uint16_t* source,inkling_kv::Fp8 cache,
                                        float2* scales,size_t head_base,int kt,int hi) {
    if(clean || kt+kKeys-1<=hi){
        loadMirror<key,threads>(out,source,cache,scales,head_base,kt);
        return;
    }
    if constexpr(key)if(threadIdx.x<kKeys){
        const size_t row=head_base/kDim+kt+threadIdx.x;
        scales[threadIdx.x]=(kt+int(threadIdx.x)<=hi)?make_float2(cache.ks[row],cache.vs[row]):make_float2(0,0);
    }
    for(int e=threadIdx.x;e<kKeys*(kDim/8);e+=threads){
        const int row=e/16;
        const size_t from=head_base+size_t(kt)*kDim+8*e;
        tf_common::cp16z(out+piece(row,e%16),source+from,kt+row<=hi);
    }
    tf_common::cp_commit();
}
}
