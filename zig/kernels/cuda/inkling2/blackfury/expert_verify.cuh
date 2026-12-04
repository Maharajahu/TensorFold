#pragma once

namespace tf_inkling_mini {

// Build pairs of routes with the same expert so the projection can share each
// packed weight word across two tokens without changing the dot product order.
__global__ void plan_verify_experts(const int* ids, int routes, unsigned long long* groups) {
    constexpr unsigned full = 0xffffffffu;
    __shared__ unsigned long long by_expert[experts];
    __shared__ int first_warp_count, base_rank[64];
    const int slot = threadIdx.x;
    for (int e = slot; e < experts; e += blockDim.x) by_expert[e] = 0;
    __syncthreads();

    const int expert = slot < routes ? ids[slot] : 0;
    const unsigned long long bit = 1ull << slot;
    if (slot < routes) atomicOr(by_expert + expert, bit);
    __syncthreads();

    const auto matches = by_expert[expert];
    const int earlier = __popcll(matches & (bit - 1));
    const int first = __ffsll(matches) - 1;
    const int need = slot < routes && earlier == 0 ? (__popcll(matches)+1)/2 : 0;
    int prefix = need;
    #pragma unroll
    for (int delta=1;delta<32;delta*=2) {
        const int other=__shfl_up_sync(full,prefix,delta);
        if((slot&31)>=delta) prefix+=other;
    }
    if(slot==31) first_warp_count=prefix;
    base_rank[slot]=prefix-need;
    if(slot<routes) groups[slot]=0;
    __syncthreads();
    if(slot>=routes || (earlier&1)) return;
    const int group=base_rank[first]+(first>=32 ? first_warp_count : 0)+earlier/2;
    const int next = __ffsll(matches & ~(bit | (bit - 1)));
    groups[group] = unsigned(slot + 1) | (static_cast<unsigned long long>(next) << 32);
}

template<bool fp4, bool paired>
__device__ __forceinline__ void verify_expert_dot(const uint32_t* codes, const u8* scales,
                                                const Bf* first, const Bf* second, int words,
                                                float& dot_first, float& dot_second) {
    constexpr int pack = fp4 ? 8 : 4;
    for (int word = threadIdx.x & 31; word < words; word += 32) {
        const uint32_t code = codes[word];
        const u8 scale_code = scales[word / (fp4 ? 2 : 8)];
        const float scale = fp4 ? e4m3(scale_code)
            : (scale_code == 0 ? 0x1p-127f : __uint_as_float(unsigned(scale_code) << 23));
        float block_first = 0.0f, block_second = 0.0f;
#if TF_FP_NATIVE
        uint32_t input_first[pack / 2], input_second[pack / 2];
        if constexpr (fp4) {
            const uint4 x = *reinterpret_cast<const uint4*>(first + word * pack);
            input_first[0] = x.x; input_first[1] = x.y; input_first[2] = x.z; input_first[3] = x.w;
            if constexpr (paired) {
                const uint4 y = *reinterpret_cast<const uint4*>(second + word * pack);
                input_second[0] = y.x; input_second[1] = y.y; input_second[2] = y.z; input_second[3] = y.w;
            }
        } else {
            const uint2 x = *reinterpret_cast<const uint2*>(first + word * pack);
            input_first[0] = x.x; input_first[1] = x.y;
            if constexpr (paired) {
                const uint2 y = *reinterpret_cast<const uint2*>(second + word * pack);
                input_second[0] = y.x; input_second[1] = y.y;
            }
        }
        #pragma unroll
        for (int j = 0; j < pack / 2; ++j) {
            const uint32_t w2 = fp4 ? tf_common::e2m1x2(code >> (8 * j)) : tf_common::e4m3x2(code >> (16 * j));
            const float lo = __uint_as_float(w2 << 16), hi = __uint_as_float(w2 & 0xffff0000u);
            block_first += lo * __uint_as_float(input_first[j] << 16);
            block_first += hi * __uint_as_float(input_first[j] & 0xffff0000u);
            if constexpr (paired) {
                block_second += lo * __uint_as_float(input_second[j] << 16);
                block_second += hi * __uint_as_float(input_second[j] & 0xffff0000u);
            }
        }
#else
        #pragma unroll
        for (int j = 0; j < pack; ++j) {
            const float v = fp4 ? e2m1(u8(code >> (4 * j))) : e4m3(u8(code >> (8 * j)));
            block_first += v * value(first[word * pack + j]);
            if constexpr (paired) block_second += v * value(second[word * pack + j]);
        }
#endif
        dot_first += block_first * scale;
        if constexpr (paired) dot_second += block_second * scale;
    }
}

template<bool fp4, bool gate_up>
__global__ void expert_verify(Packed w, const Bf* x, const int* ids, const float* row_amax,
                              const unsigned long long* groups, float* out) {
    constexpr int k = gate_up ? width : mid;
    constexpr int pack = fp4 ? 8 : 4;
    const auto group = groups[blockIdx.x / 8];
    if (!group) return;
    const int first = int(unsigned(group)) - 1;
    const int second = int(group >> 32) - 1;
    const int row = (blockIdx.y * 8 + (blockIdx.x & 7)) * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= width) return;
    const int expert = ids[first];
    const size_t base = size_t(expert) * width + row;
    const auto* codes = reinterpret_cast<const uint32_t*>(w.data) + base * (k / pack);
    const u8* scales = w.scale + base * (k / (fp4 ? 16 : 32));
    const int r0 = gate_up ? first / top : first;
    const Bf* src = x + r0 * k;
    float dot_first = 0.0f, dot_second = 0.0f;
    if (second >= 0) {
        const int r1 = gate_up ? second / top : second;
        verify_expert_dot<fp4, true>(codes, scales, src, x + r1 * k, k / pack, dot_first, dot_second);
        dot_second = warp_sum(dot_second);
        if (lane == 0) out[second * width + row] = expert_result<fp4>(dot_second, w, row_amax, r1, expert);
    } else {
        verify_expert_dot<fp4, false>(codes, scales, src, nullptr, k / pack, dot_first, dot_second);
    }
    dot_first = warp_sum(dot_first);
    if (lane == 0) out[first * width + row] = expert_result<fp4>(dot_first, w, row_amax, r0, expert);
}

// Two or four independent weight rows share each vector of routed activations.
template<bool fp4, bool up, int nrows, bool paired, bool gate = false>
__device__ __forceinline__ void verify_multi_dot(Packed w, const Bf* x, int first, int second,
        int expert, int row, const float* maxima, float* out, Bf* activated=nullptr, const float* weights=nullptr) {
    constexpr int k = up ? width : mid, pack = fp4 ? 8 : 4;
    const int lane=threadIdx.x & 31;
    const int r0=up ? first/top : first, r1=paired ? (up ? second/top : second) : r0;
    const Bf* a=x+size_t(r0)*k;
    const Bf* b=x+size_t(r1)*k;
    const int wr=expert*width+row;
    float acc[nrows]{}, acc2[nrows]{};
    for(int i=lane;i<k/pack;i+=32){
        uint32_t x0[pack/2],x1[pack/2];
        if constexpr(fp4){
            const uint4 v=*reinterpret_cast<const uint4*>(a+i*pack);
            x0[0]=v.x;x0[1]=v.y;x0[2]=v.z;x0[3]=v.w;
            if constexpr(paired){
                const uint4 q=*reinterpret_cast<const uint4*>(b+i*pack);
                x1[0]=q.x;x1[1]=q.y;x1[2]=q.z;x1[3]=q.w;
            }
        }else{
            const uint2 v=*reinterpret_cast<const uint2*>(a+i*pack);x0[0]=v.x;x0[1]=v.y;
            if constexpr(paired){const uint2 q=*reinterpret_cast<const uint2*>(b+i*pack);x1[0]=q.x;x1[1]=q.y;}
        }
        #pragma unroll
        for(int r=0;r<nrows;++r){
            const uint32_t code=reinterpret_cast<const uint32_t*>(w.data)[(wr+r)*(k/pack)+i];
            const u8 sf=w.scale[(wr+r)*(k/(fp4?16:32))+i/(fp4?2:8)];
            const float scale=fp4 ? e4m3(sf) : (sf==0 ? 0x1p-127f : __uint_as_float(unsigned(sf)<<23));
            float a0=0.f,a1=0.f;
            #pragma unroll
            for(int j=0;j<pack/2;++j){
#if TF_FP_NATIVE
                const uint32_t w2=fp4 ? tf_common::e2m1x2(code>>(8*j)) : tf_common::e4m3x2(code>>(16*j));
                const float lo=__uint_as_float(w2<<16),hi=__uint_as_float(w2&0xffff0000u);
#else
                const float lo=fp4 ? e2m1(u8(code>>(8*j))) : e4m3(u8(code>>(16*j)));
                const float hi=fp4 ? e2m1(u8(code>>(8*j+4))) : e4m3(u8(code>>(16*j+8)));
#endif
                a0+=lo*__uint_as_float(x0[j]<<16);
                a0+=hi*__uint_as_float(x0[j]&0xffff0000u);
                if constexpr(paired){
                    a1+=lo*__uint_as_float(x1[j]<<16);
                    a1+=hi*__uint_as_float(x1[j]&0xffff0000u);
                }
            }
            acc[r]+=a0*scale;
            if constexpr(paired) acc2[r]+=a1*scale;
        }
    }
    if constexpr (gate) {
        static_assert(up && nrows == 2);
        const float lo=warp_sum(acc[0]), hi=warp_sum(acc[1]);
        if(lane==0) activated[size_t(first)*mid+row/2]=swiglu(
            expert_result<fp4>(lo,w,maxima,r0,expert),expert_result<fp4>(hi,w,maxima,r0,expert),weights[first]);
        if constexpr (paired) {
            const float lo2=warp_sum(acc2[0]), hi2=warp_sum(acc2[1]);
            if(lane==0) activated[size_t(second)*mid+row/2]=swiglu(
                expert_result<fp4>(lo2,w,maxima,r1,expert),expert_result<fp4>(hi2,w,maxima,r1,expert),weights[second]);
        }
        return;
    }
    #pragma unroll
    for(int r=0;r<nrows;++r){
        const float first_dot=warp_sum(acc[r]);
        if(lane==0) out[first*width+row+r]=expert_result<fp4>(first_dot,w,maxima,r0,expert);
        if constexpr(paired){
            const float second_dot=warp_sum(acc2[r]);
            if(lane==0) out[second*width+row+r]=expert_result<fp4>(second_dot,w,maxima,r1,expert);
        }
    }
}
template<bool fp4, bool up, int nrows>
__global__ void expert_verify_multi(Packed w, const Bf* x,const int* ids,const float* maxima,
                                    const unsigned long long* groups,float* out){
    const auto group=groups[blockIdx.x/8];
    if(!group) return;
    const int first=int(unsigned(group))-1, second=int(group>>32)-1;
    const int row=((blockIdx.y*8+(blockIdx.x&7))*4+threadIdx.x/32)*nrows;
    if(row>=width) return;
    const int expert=ids[first];
    if(second>=0) verify_multi_dot<fp4,up,nrows,true>(w,x,first,second,expert,row,maxima,out);
    else verify_multi_dot<fp4,up,nrows,false>(w,x,first,second,expert,row,maxima,out);
}

template<bool fp4>
__global__ void expert_verify_gate(Packed w,const Bf* x,const int* ids,const float* maxima,
                                   const unsigned long long* groups,const float* weights,Bf* activated){
    const auto group=groups[blockIdx.x/8];
    if(!group) return;
    const int first=int(unsigned(group))-1,second=int(group>>32)-1;
    const int row=((blockIdx.y*8+(blockIdx.x&7))*4+threadIdx.x/32)*2;
    if(row>=width)return;
    const int expert=ids[first];
    if(second>=0)verify_multi_dot<fp4,true,2,true,true>(w,x,first,second,expert,row,maxima,nullptr,activated,weights);
    else verify_multi_dot<fp4,true,2,false,true>(w,x,first,second,expert,row,maxima,nullptr,activated,weights);
}
} // namespace tf_inkling_mini
