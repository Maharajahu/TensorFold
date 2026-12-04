#pragma once

namespace tf_inkling_mini::native_verify_fp4 {

// The CUDA m16n8k64 fragment maps sixteen weight rows to the A operand and
// up to eight routed token rows to the B operand. Both inputs stay NVFP4.
__device__ __forceinline__ void mma(float (&acc)[4], const unsigned (&a)[4], uint2 b,
                                    unsigned weights_sf, unsigned input_sf) {
    const unsigned short zero = 0;
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%12,%12},%11,{%12,%12};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y),
                   "r"(weights_sf), "r"(input_sf), "h"(zero));
}

template<bool up>
__global__ void project(Packed w, const u8* codes, const u8* scales, const float* maxima,
                        const int2* tasks, const int* task_count, const int* counts,
                        const int* slots, const float* route_weights, int rows, Bf* acts, float* down) {
    constexpr int k = up ? width : mid;
    constexpr int code_words = k / 8, scale_words = k / 64;
    static_assert(width % 64 == 0 && k % 64 == 0);
    const int task = blockIdx.y;
    if (task >= *task_count) return;
    const int expert = tasks[task].x, begin = tasks[task].y;
    const int lane = threadIdx.x & 31, pair = lane & 3, subrow = lane >> 2;
    const int out_base = blockIdx.x * 64 + (threadIdx.x >> 5) * 16;
    const int live = min(8, counts[expert] - begin);
    const int* routes = slots + expert * rows + begin;
    const int route = subrow < live ? routes[subrow] : 0;
    const int input_row = up ? route / top : route;
    const auto* wp = reinterpret_cast<const unsigned*>(w.data)
        + (expert * width + out_base + subrow) * code_words;
    const auto* ws = reinterpret_cast<const unsigned*>(w.scale)
        + (expert * width + out_base + subrow + 8 * (pair & 1)) * scale_words;
    const auto* xp = reinterpret_cast<const unsigned*>(codes) + input_row * code_words;
    const auto* xs = reinterpret_cast<const unsigned*>(scales) + input_row * scale_words;
    float acc[4]{};
    #pragma unroll 1
    for (int tile = 0; tile < scale_words; ++tile) {
        const int at = 8 * tile + pair;
        const unsigned a[4] = {wp[at], wp[at + 8 * code_words], wp[at + 4], wp[at + 8 * code_words + 4]};
        const uint2 b = subrow < live
            ? make_uint2(xp[at], xp[at + 4]) : make_uint2(0, 0);
        mma(acc, a, b, ws[tile], subrow < live ? xs[tile] : 0u);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int token = 2 * pair + (j & 1);
        const int output = out_base + subrow + 8 * (j / 2);
        const int slot = token < live ? routes[token] : 0;
        const float value = expert_result<true>(acc[j], w, maxima, up ? slot / top : slot, expert);
        if constexpr (up) {
            const float odd = __shfl_xor_sync(0xffffffffu, value, 4);
            if (token < live && (output & 1) == 0)
                acts[slot * mid + output / 2] = swiglu(value, odd, route_weights[slot]);
        } else {
            if (token < live) down[slot * width + output] = value;
        }
    }
}

template<bool first_half>
__device__ __forceinline__ void mx_half(float (&acc)[4],unsigned a0,unsigned a1,unsigned a2,unsigned a3,
                                         unsigned b0,unsigned b1,unsigned sa,unsigned sb){
    const unsigned short zero=0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%12,%12},%11,{%12,%12};"
            :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]):"r"(first_half?a0:0),"r"(first_half?a1:0),"r"(first_half?0:a2),"r"(first_half?0:a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(zero));
}

// Reuse the weight fragments across consecutive eight-route groups of the same expert.
template<bool up,int groups>
__global__ void mx_expert_tiles(Packed w,const u8* codes,const u8* scale,const int* counts,const int* slots,
                     const int2* tasks,const int* num,const float* weights,int rows,Bf* out) {
    constexpr int kdim=up?width:mid;
    constexpr int block_rows=8*groups,slices=packed_expert_rows/block_rows;
    static_assert(packed_expert_rows%block_rows==0);
    const int task=blockIdx.y/slices;
    if(task>=*num)return;
    const int2 desc=tasks[task];
    const int e=desc.x,begin=desc.y+(blockIdx.y%slices)*block_rows;
    const int live=min(block_rows,counts[e]-begin);if(live<=0)return;
    const int lane=threadIdx.x%32,subrow=lane/4,pair=lane%4,row0=blockIdx.x*64+16*(threadIdx.x/32);
    const auto* routes=slots+e*rows+begin;
    const unsigned* wt=reinterpret_cast<const unsigned*>(w.data)+(size_t(e)*width+row0+subrow)*(kdim/4);
    const u8* ws=w.scale+(size_t(e)*width+row0+subrow+8*(pair&1))*(kdim/32);
    int input[groups];
    #pragma unroll
    for(int g=0;g<groups;++g)input[g]=(8*g+subrow<live?routes[8*g+subrow]:0)/(up?top:1);
    float sums[groups][4]={};
    for(int k=0;k<kdim/32;++k){
        const int word=k*8+pair;
        const unsigned a0=wt[word],a1=wt[word+8*(kdim/4)],a2=wt[word+4],a3=wt[word+8*(kdim/4)+4],sa=ws[k];
        #pragma unroll
        for(int g=0;g<groups;++g){
            const auto* xp=reinterpret_cast<const unsigned*>(codes)+size_t(input[g])*(kdim/4);
            const unsigned b0=xp[word],b1=xp[word+4],sb=scale[size_t(input[g])*(kdim/32)+k];
            mx_half<true>(sums[g],a0,a1,a2,a3,b0,b1,sa,sb);
            mx_half<false>(sums[g],a0,a1,a2,a3,b0,b1,sa,sb);
        }
    }
    #pragma unroll
    for(int g=0;g<groups;++g){
        #pragma unroll
        for(int j=0;j<4;++j){
            const int token=g*8+2*pair+(j&1),outrow=row0+subrow+(j/2)*8;
            const float val=expert_result<false>(sums[g][j],w,nullptr,0,e);
            if constexpr(up){
            const float odd=__shfl_xor_sync(0xffffffffu,val,4);
            if(token<live && !(outrow&1)){
                const int route=routes[token];out[size_t(route)*mid+outrow/2]=swiglu(val,odd,weights[route]);
            }
            }else if(token<live)out[size_t(routes[token])*width+outrow]=bf(val);
        }
    }
}
template<class T>
__global__ void compare(const T* reference, const T* candidate, int n, unsigned* stats, bool inject = false) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) atomicAdd(stats + 1, n);
    bool different = false;
    if (i < n) {
        if constexpr (sizeof(T) == 2) {
            const auto* first = reinterpret_cast<const uint16_t*>(reference);
            const auto* second = reinterpret_cast<const uint16_t*>(candidate);
            different = first[i] != (second[i] ^ unsigned(inject && i == 0));
        } else {
            const auto* first = reinterpret_cast<const uint32_t*>(reference);
            const auto* second = reinterpret_cast<const uint32_t*>(candidate);
            different = first[i] != (second[i] ^ unsigned(inject && i == 0));
        }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, different);
    if (mask && (threadIdx.x & 31) == 0) atomicAdd(stats, __popc(mask));
}

} // namespace tf_inkling_mini::native_verify_fp4
