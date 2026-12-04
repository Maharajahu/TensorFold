#pragma once
#include "kv_fp8.cuh"
#include "common/fp_pairs.cuh"

namespace inkling_kv {

__device__ __forceinline__ int piece(int key, int chunk) {
    return key * 128 + ((chunk ^ (key & 7)) << 3);
}

// Target visits use head-major rings. DSpark shares token-major rings between
// committed context and its temporary proposal block. Each row has its own scale.
struct Fp8 {
    unsigned char *k = nullptr, *v = nullptr;
    float *ks = nullptr, *vs = nullptr;
};

template<class Memory>
Fp8 allocate(Memory& mem, size_t rows) {
    return {mem.template make<unsigned char>(rows * 128), mem.template make<unsigned char>(rows * 128),
            mem.template make<float>(rows), mem.template make<float>(rows)};
}

// Head-major rings use the same token order and per-row FP32 scales.
__global__ void copy_window(Fp8 src,int src_ring,Fp8 dst,int dst_ring,int first,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*8)return;
    const int token=first+i/8,vec=i%8,head=blockIdx.y;
    const size_t a=size_t(head)*src_ring+token%src_ring;
    const size_t b=size_t(head)*dst_ring+token%dst_ring;
    const bool key=blockIdx.z==0;
    reinterpret_cast<uint4*>(key?dst.k:dst.v)[b*8+vec]=reinterpret_cast<const uint4*>(key?src.k:src.v)[a*8+vec];
    if(vec==0)(key?dst.ks:dst.vs)[b]=(key?src.ks:src.vs)[a];
}

__device__ __forceinline__ uint32_t widen_pair(uint32_t bits);
constexpr int short_ring = 1088; // 1024 live keys, eight speculative positions, aligned to 64.

template<bool token_major,bool mirror=false>
__global__ void store(const uint16_t* keys, const uint16_t* values, Fp8 cache, int heads, int ring,
                      int start, const int* position, int source_row = 0, uint16_t* wide_k=nullptr, uint16_t* wide_v=nullptr) {
    __shared__ float reduction[4];
    const int d = threadIdx.x, h = blockIdx.y, r = blockIdx.x + source_row;
    const int slot = ((position ? *position : start) + r) % ring;
    const size_t row = token_major ? size_t(slot) * heads + h : size_t(h) * ring + slot;
    const size_t src = (size_t(r) * heads + h) * 128 + d;
    const bool key = blockIdx.z == 0;
    const float x = __uint_as_float(uint32_t((key ? keys : values)[src]) << 16);
    const auto code=tf_kv_fp8::quant_row<128, true>(x, d, (key ? cache.k : cache.v) + row * 128,
                                    (key ? cache.ks : cache.vs) + row, reduction);
    if constexpr(mirror){
        // Only the newest ringful may write. Rejected decode writes can at most
        // displace entries older than the sliding window including lookahead.
        if(int(blockIdx.x)+short_ring>=int(gridDim.x)){
            const int pos=(position?*position:start)+r;
            const size_t at=(size_t(h)*short_ring+pos%short_ring)*128+d;
            (key?wide_k:wide_v)[at]=uint16_t(widen_pair(code));
        }
    }
}

__device__ __forceinline__ uint32_t widen_pair(uint32_t bits) {
#if TF_FP_NATIVE
    return tf_common::e4m3x2(bits);
#else
    return tf_common::fp8pair(bits);
#endif
}

// Restore just the preceding local window in the shared BF16 prompt buffer.
__global__ void restore_wide(Fp8 small,Fp8 large,const uint16_t* sk,const uint16_t* sv,uint16_t* lk,uint16_t* lv,
                             int ring,int first,int count){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*16)return;
    const int pos=first+i/16,j=i%16,h=blockIdx.y;
    const size_t a=size_t(h)*short_ring+pos%short_ring,b=size_t(h)*ring+pos%ring;
    const bool key=blockIdx.z==0;
    reinterpret_cast<uint4*>(key?lk:lv)[b*16+j]=reinterpret_cast<const uint4*>(key?sk:sv)[a*16+j];
    if(!j)(key?large.ks:large.vs)[b]=(key?small.ks:small.vs)[a];
}

__global__ void store_wide(const uint16_t* keys,const uint16_t* values,Fp8 small,Fp8 large,
                    uint16_t* sk,uint16_t* sv,uint16_t* lk,uint16_t* lv,int ring,int start){
    __shared__ float red[4];
    const int r=blockIdx.x,h=blockIdx.y,d=threadIdx.x,pos=start+r;
    const size_t b=size_t(h)*ring+pos%ring,a=size_t(h)*short_ring+pos%short_ring;
    const bool key=blockIdx.z==0;
    const float x=__uint_as_float(unsigned((key?keys:values)[(size_t(r)*gridDim.y+h)*128+d])<<16);
    const unsigned char code=tf_kv_fp8::quant_row<128,true,false>(x,d,nullptr,(key?large.ks:large.vs)+b,red);
    const uint16_t wide=uint16_t(widen_pair(code));
    (key?lk:lv)[b*128+d]=wide;
    if(r+short_ring>=int(gridDim.x)){
        (key?small.k:small.v)[a*128+d]=code;
        (key?sk:sv)[a*128+d]=wide;
        if(d==0)(key?small.ks:small.vs)[a]=(key?large.ks:large.vs)[b];
    }
}

__global__ void verify_wide(Fp8 small,Fp8 large,const uint16_t* lk,const uint16_t* lv,int ring,int start,int count,
                     int end,unsigned* diff,bool inject){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*16)return;
    const int pos=start+i/16,j=i%16,h=blockIdx.y;
    const size_t b=size_t(h)*ring+pos%ring,a=size_t(h)*short_ring+pos%short_ring;
    const bool key=blockIdx.z==0;
    const auto* buf=(key?large.k:large.v)+b*128+j*8;
    const auto* live=(key?lk:lv)+b*128+j*8;
    bool wrong=false;
    #pragma unroll
    for(int k=0;k<8;++k)wrong|=(live[k]!=uint16_t(widen_pair(buf[k])));
    if(pos>=end-short_ring){
        const auto* tail=(key?small.k:small.v)+a*128+j*8;
        wrong|=(*reinterpret_cast<const uint64_t*>(tail)!=*reinterpret_cast<const uint64_t*>(buf));
        if(!j)wrong|=__float_as_uint((key?small.ks:small.vs)[a])!=__float_as_uint((key?large.ks:large.vs)[b]);
    }
    if(inject && i==0 && h==0 && key)wrong=!wrong;
    if(wrong)atomicAdd(diff,1u);
}

// Scale K once per dot product and V once per probability in the attention tile.
__device__ __forceinline__ uint4 load8(const unsigned char* codes, size_t at) {
    const uint2 w = *reinterpret_cast<const uint2*>(codes + at);
    return make_uint4(widen_pair(w.x), widen_pair(w.x >> 16), widen_pair(w.y), widen_pair(w.y >> 16));
}

} // namespace inkling_kv
