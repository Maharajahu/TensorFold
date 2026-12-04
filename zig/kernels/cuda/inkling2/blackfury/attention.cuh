// Inkling 2 attention: q/k/v/rel preparation, the relative-bias table, chunked tensor-core attention and the merge.
#include <cstdint>
#include <cuda_bf16.h>

#include "common/qmm_frag.cuh"

namespace ink2 {

constexpr int kDim = 128;
constexpr int kRel = 16;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
using inkling_kv::piece;
constexpr float kLog2e = 1.4426950408889634f;

// One stream's rows in a call: rows row0..row0+n-1 sit at positions p0..p0+n-1; `off` is its cache's element offset.
struct Seg {
    int row0;
    int n;
    int p0;
    int pad;
    long long off;
};

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

#if defined(TF_OPT_ATTN_DECODE) || defined(TF_OPT_ATTN_PREFILL)
__device__ __forceinline__ uint32_t pack_rn(float lo, float hi) {
    uint32_t p;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(hi), "f"(lo));
    return p;
}

template<bool fp8>
__device__ __forceinline__ uint32_t probability_pair(float a, float b, float mu, float& l,
                                                      float va, float vb) {
    const uint32_t p = pack_rn(exp2f(a - mu), exp2f(b - mu));
    const float pa = __uint_as_float(p << 16);
    const float pb = __uint_as_float(p & 0xffff0000u);
    l += pa;
    l += pb;
    if constexpr (fp8) return pack_rn(pa * va, pb * vb);
    return p;
}
#endif

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// L2 clip of one head vector held 4 values a lane: scale down to `thr` when longer, as Inkling2L2Clip.
__device__ __forceinline__ void clip(float* x, float thr) {
    const float norm = sqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
    const float f = fminf(thr / (norm + 1e-6f), 1.0f);
    for (int i = 0; i < 4; ++i) x[i] *= f;
}

// Per row and head: q = clip(q * q_scale) (* tau), rel = clip(rel * rel_scale) (* tau), k = clip(k), v = rms(v).
__device__ __forceinline__ void prepRow(const uint16_t* __restrict__ q_raw, const uint16_t* __restrict__ k_raw,
                                        const uint16_t* __restrict__ v_raw, const uint16_t* __restrict__ rel_raw,
                                        const uint16_t* __restrict__ q_scale, const uint16_t* __restrict__ rel_scale,
                                        const int* __restrict__ rpos, const int* __restrict__ rseg,
                                        const Seg* __restrict__ segs, uint16_t* __restrict__ q_out,
                                        uint16_t* __restrict__ rel_out, uint16_t* __restrict__ kc,
                                        uint16_t* __restrict__ vc, int heads, int kv_heads, int ring, int global,
                                        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps, bool stage) {

    const int row = blockIdx.x, y = blockIdx.y, lane = threadIdx.x;
    const int pos = rpos[row];
    const float tau = global ? 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)) : 1.0f;
    float x[4];
    if (y < heads) {
        const uint16_t* src = q_raw + (static_cast<size_t>(row) * heads + y) * kDim;
        for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]) * bf(q_scale[y * kDim + lane * 4 + i]);
        clip(x, qk_clip);
        uint16_t* dst = q_out + (static_cast<size_t>(row) * heads + y) * kDim;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = global ? tobf(bf(tobf(x[i])) * tau) : tobf(x[i]);
        float r = lane < kRel ? bf(rel_raw[(static_cast<size_t>(row) * heads + y) * kRel + lane]) *
                                    bf(rel_scale[y * kRel + lane])
                              : 0.0f;
        const float norm = sqrtf(warpSum(r * r));
        r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < kRel) {
            const uint16_t v = global ? tobf(bf(tobf(r)) * tau) : tobf(r);
            rel_out[(static_cast<size_t>(row) * heads + y) * kRel + lane] = v;
        }
        return;
    }
    const bool key = y < heads + kv_heads;
    const int h = key ? y - heads : y - heads - kv_heads;
    const uint16_t* src = (key ? k_raw : v_raw) + (static_cast<size_t>(row) * kv_heads + h) * kDim;
    for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]);
    if (key) {
        clip(x, qk_clip);
    } else {
        const float r = rsqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / kDim + eps);
        for (int i = 0; i < 4; ++i) x[i] *= r;
    }
    const Seg s = segs[rseg[row]];
    const size_t offset = stage ? (size_t(row) * kv_heads + h) * kDim
                                : s.off + (size_t(h) * ring + pos % ring) * kDim;
    uint16_t* dst = (key ? kc : vc) + offset;
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = tobf(x[i]);
}

}  // namespace ink2

using ink2::Seg;

#define TF_INK2_PREP_ARGS                                                                                          \
    const uint16_t *__restrict__ q_raw, const uint16_t *__restrict__ k_raw, const uint16_t *__restrict__ v_raw,    \
        const uint16_t *__restrict__ rel_raw, const uint16_t *__restrict__ q_scale,                                \
        const uint16_t *__restrict__ rel_scale, const int *__restrict__ rpos, const int *__restrict__ rseg,        \
        const Seg *__restrict__ segs, uint16_t *__restrict__ q_out, uint16_t *__restrict__ rel_out,                \
        uint16_t *__restrict__ kc, uint16_t *__restrict__ vc, int heads, int kv_heads, int ring, int global,       \
        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps, bool stage
#define TF_INK2_PREP_PASS                                                                                          \
    q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg, segs, q_out, rel_out, kc, vc, heads, kv_heads,   \
        ring, global, qk_clip, rel_clip, floor_pos, alpha, eps, stage

extern "C" __global__ void tf_ink2_prep(TF_INK2_PREP_ARGS) {
    ink2::prepRow(TF_INK2_PREP_PASS);
}

extern "C" __global__ void tf_ink2_prep_tail(TF_INK2_PREP_ARGS,int first_q) {
    if(blockIdx.y<heads && blockIdx.x<first_q)return;
    ink2::prepRow(TF_INK2_PREP_PASS);
}

// tab[row, head, d] = bf16(rel[row, head, :] . proj[:, d]) for d < 1024, fp32 sums in tap order (rel_logits_proj).
extern "C" __global__ void tf_ink2_rel_table(const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj,
                                             uint16_t* __restrict__ tab) {
    using namespace ink2;
    const size_t rh = blockIdx.x;
    float r[kRel];
    for (int j = 0; j < kRel; ++j) r[j] = bf(rel[rh * kRel + j]);
    for (int d = threadIdx.x; d < kExtent; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kRel; ++j) acc += r[j] * bf(proj[j * kExtent + d]);
        tab[rh * kExtent + d] = tobf(acc);
    }
}

// Four positions and four query heads share each projection load in tap order.
extern "C" __global__ void tf_ink2_rel_table_tiled(const uint16_t* __restrict__ rel,
                                                  const uint16_t* __restrict__ proj,
                                                  uint16_t* __restrict__ tab, int query_heads) {
    using namespace ink2;
    constexpr int rows_per_block = 4;
    const int first = blockIdx.x * rows_per_block;
    const int d = 4 * threadIdx.x;
    float sum[rows_per_block][4] = {};
    #pragma unroll
    for (int j = 0; j < kRel; ++j) {
        const uint2 taps = *reinterpret_cast<const uint2*>(proj + j * kExtent + d);
        const float weight[4] = {
            __uint_as_float(taps.x << 16), __uint_as_float(taps.x & 0xffff0000u),
            __uint_as_float(taps.y << 16), __uint_as_float(taps.y & 0xffff0000u)
        };
        #pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
            if (first + i < query_heads) {
                const float query = bf(rel[(first + i) * kRel + j]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) sum[i][k] += query * weight[k];
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < rows_per_block; ++i) {
        if (first + i < query_heads)
            *reinterpret_cast<uint2*>(tab + size_t(first + i) * kExtent + d) =
                make_uint2(pack(tobf(sum[i][0]), tobf(sum[i][1])), pack(tobf(sum[i][2]), tobf(sum[i][3])));
    }
}

namespace ink2 {

// A global chunk's keys fold in sub-chunks of kSub, in a block each (split) or in order in the chunk's: same bits.
constexpr int kSub = 1024;

// A part (m, l) into a running (mm, ll); a, b scale old and new sums (explicit roundings: both kernels fold alike).
__device__ __forceinline__ void fold(float& mm, float& ll, float m, float l, float& a, float& b) {
    const float mn = fmaxf(mm, m);
    a = exp2f(mm - mn);
    b = exp2f(m - mn);
    ll = __fadd_rn(__fmul_rn(ll, a), __fmul_rn(l, b));
    mm = mn;
}

__device__ __forceinline__ float scaled(float o, float a, float p, float b) {
    return __fadd_rn(__fmul_rn(o, a), __fmul_rn(p, b));
}

// Each key head serves 64 row/head pairs from two 8-byte stripes per KV stream.
__device__ __forceinline__ uint4 expand_fp8_stripe(unsigned long long bits) {
    const uint32_t lo = uint32_t(bits), hi = uint32_t(bits >> 32);
    return make_uint4(inkling_kv::widen_pair(lo), inkling_kv::widen_pair(lo >> 16),
                      inkling_kv::widen_pair(hi), inkling_kv::widen_pair(hi >> 16));
}

__device__ __forceinline__ void stage_pair(inkling_kv::Fp8 cache, size_t head_slot,
                                           uint16_t* ks, uint16_t* vs) {
    for (int e = threadIdx.x; e < kKeys * 16; e += 256) {
        const int key = e / 16, stripe = e % 16;
        const size_t at = head_slot + key * kDim + stripe * 8;
        unsigned long long ka, va, kb, vb;
        // Issue all four reads, spaced eight rows apart, before converting to BF16.
        asm volatile("{ .reg .b64 a,b,c,d;\n\t"
                     "ld.global.b64 a,[%4]; ld.global.b64 b,[%5];\n\t"
                     "ld.global.b64 c,[%4+1024]; ld.global.b64 d,[%5+1024];\n\t"
                     "mov.b64 %0,a; mov.b64 %1,b; mov.b64 %2,c; mov.b64 %3,d; }"
                     : "=l"(ka), "=l"(va), "=l"(kb), "=l"(vb)
                     : "l"(cache.k + at), "l"(cache.v + at) : "memory");
        *reinterpret_cast<uint4*>(ks + piece(key, stripe)) = expand_fp8_stripe(ka);
        *reinterpret_cast<uint4*>(vs + piece(key, stripe)) = expand_fp8_stripe(va);
        *reinterpret_cast<uint4*>(ks + piece(key+8, stripe)) = expand_fp8_stripe(kb);
        *reinterpret_cast<uint4*>(vs + piece(key+8, stripe)) = expand_fp8_stripe(vb);
    }
}


// K stays in E4M3 until an active query warp needs its four MMA fragments.
__device__ __forceinline__ void stage_compact_keys(inkling_kv::Fp8 cache, size_t base,
                                                    uint16_t* keys, uint16_t* values) {
    auto* packed_keys = reinterpret_cast<unsigned char*>(keys);
    for (int index = threadIdx.x; index < kKeys * 16; index += 256) {
        const int row = index / 16, stripe = index % 16;
        const size_t at = base + row * kDim + stripe * 8;
        const auto ka = *reinterpret_cast<const unsigned long long*>(cache.k + at);
        const auto kb = *reinterpret_cast<const unsigned long long*>(cache.k + at + 1024);
        *reinterpret_cast<unsigned long long*>(packed_keys + piece(row, stripe)) = ka;
        *reinterpret_cast<unsigned long long*>(packed_keys + piece(row + 8, stripe)) = kb;
        const auto va = *reinterpret_cast<const unsigned long long*>(cache.v + at);
        const auto vb = *reinterpret_cast<const unsigned long long*>(cache.v + at + 1024);
        *reinterpret_cast<uint4*>(values + piece(row, stripe)) = expand_fp8_stripe(va);
        *reinterpret_cast<uint4*>(values + piece(row + 8, stripe)) = expand_fp8_stripe(vb);
    }
}

// Stage the next packed KV tile while all warps compute the current tile.
__device__ __forceinline__ void queue_draft_fp8_tile(
    inkling_kv::Fp8 cache, unsigned char* packed, int tile, int lo, int hi,
    int ring, int kv_heads, int head) {
    constexpr int vectors_per_row = kDim / 16;
    #pragma unroll
    for (int e = threadIdx.x; e < kKeys * vectors_per_row; e += 128) {
        const int pos = tile + e / vectors_per_row;
        const bool live = pos >= lo && pos <= hi;
        const int bytes = live ? 16 : 0;
        const size_t at = live
            ? (size_t(pos % ring) * kv_heads + head) * kDim + (e % vectors_per_row) * 16
            : 0;
        const unsigned dst_k = __cvta_generic_to_shared(packed + e * 16);
        const unsigned dst_v = dst_k + kKeys * kDim;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst_k), "l"(cache.k + at), "r"(bytes) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst_v), "l"(cache.v + at), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

#include "attention_tiles.cuh"
}  // namespace ink2

// DSpark uses the target BF16 tiles with bidirectional attention and no sink or relative bias.
template<bool fp8>
__global__ void __launch_bounds__(128)
    tf_ink2_draft_mma(AttnArgs a, inkling_kv::Fp8 cache, DraftRange range) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kDim], vs[kKeys * kDim];
    attnTile<false, true, fp8>(a.q, a.kc, a.vc, nullptr, nullptr, nullptr, a.po,
        reinterpret_cast<float2*>(a.pml), a.hq, a.hk, a.ring, 0, kSub, range.lo() / kSub, gridDim.z,
        a.scale, 0, ks, vs, a.T, range.lo(), range.hi(), cache);
}

__global__ void __launch_bounds__(128)
    tf_ink2_draft_mma_pipeline(AttnArgs a, inkling_kv::Fp8 cache, DraftRange range) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kDim], vs[kKeys * kDim];
    __shared__ __align__(16) unsigned char packed[2 * kKeys * kDim];
    attnTile<false, true, true, false, false, true>(a.q, a.kc, a.vc, nullptr, nullptr, nullptr, a.po,
        reinterpret_cast<float2*>(a.pml), a.hq, a.hk, a.ring, 0, kSub, range.lo() / kSub, gridDim.z,
        a.scale, 0, ks, vs, a.T, range.lo(), range.hi(), cache, packed);
}

// Sliding layers (a chunk a block) and split global calls (a sub-chunk a block, `chunks` partials a row and head).
template<bool fp8> __global__ void __launch_bounds__(128)
    tf_ink2_attn(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                 const uint16_t* __restrict__ tab, const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                 float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                 int window, int chunk, int c0, int chunks, float scale, int split, inkling_kv::Fp8 cache) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kDim];
    __shared__ __align__(16) uint16_t vs[kKeys * kDim];
    attnTile<false, false, fp8>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window,
                    chunk, c0, chunks, scale, split, ks, vs, 0, 0, 0, cache);
}

#ifdef TF_OPT_ATTN_DECODE
__global__ void __launch_bounds__(128)
    tf_ink2_attn_decode(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                        const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                        const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                        float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                        int kv_heads, int ring, int, int chunk, int c0, int chunks, float scale,
                        int, inkling_kv::Fp8 cache) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kDim];
    __shared__ __align__(16) uint16_t vs[kKeys * kDim];
    attnTile<false, false, true, true, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0,
                                     chunk, c0, chunks, scale, 1, ks, vs, 0, 0, 0, cache);
}
template<int blocks, bool recent_first=false> __global__ void __launch_bounds__(128, blocks)
    tf_ink2_compact_keys(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                        const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                        const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                        float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                        int kv_heads, int ring, int, int chunk, int c0, int chunks, float scale,
                        int, inkling_kv::Fp8 cache) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kDim / 2];
    __shared__ __align__(16) uint16_t vs[kKeys * kDim];
    attnTile<false, false, true, true, true, false, 0, 0, true, recent_first>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0,
                                     chunk, c0, chunks, scale, 1, ks, vs, 0, 0, 0, cache);
}
#endif

template<int mode,int tweak=0>
__global__ void __launch_bounds__(128)
tf_ink2_prompt_local_mirror(const uint16_t* q,const uint16_t* kc,const uint16_t* vc,const uint16_t* tab,
    const ink2::Seg* seg,const int2* tiles,float* part,float2* ml,int heads,int kvh,int ring,int window,
    int chunk,int stride,float scale,inkling_kv::Fp8 cache){
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys*kDim],vs[kKeys*kDim];
    attnTile<false,false,true,(tweak&1)!=0,false,false,mode,tweak>(q,kc,vc,tab,seg,tiles,part,ml,heads,kvh,ring,window,
        chunk,0,stride,scale,0,ks,vs,0,0,0,cache);
}
// Global layers a chunk a block, its sub-chunks folded in order (prompt calls: no partial a sub-chunk).
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fold(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                      const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab, const Seg* __restrict__ segs,
                      const int2* __restrict__ tiles, float* __restrict__ part_o, float2* __restrict__ part_ml,
                      int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kDim];
    __shared__ __align__(16) uint16_t vs[kKeys * kDim];
    attnTile<true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks, scale,
                   0, ks, vs);
}

// Per (row, head): its chunks folded in order (subs > 1: each from its sub-chunks first), the sink, then the gate.
extern "C" __global__ void tf_ink2_merge(const float* __restrict__ part_o, const float2* __restrict__ part_ml,
                                         const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
                                         const int* __restrict__ rpos, uint16_t* __restrict__ out, int heads,
                                         int window, int chunk, int c0, int chunks, int subs) {
    using namespace ink2;
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / heads), d = threadIdx.x;
    const int pos = rpos[row];
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int c = lo / chunk; c <= pos / chunk; ++c) {
        float2 ml;
        float po;
        if (subs > 1) {
            float M = -INFINITY, L = 0.0f, O = 0.0f;
            const int last = min(subs - 1, (pos - c * chunk) / kSub);
            for (int u = 0; u <= last; ++u) {
                const size_t at = rh * chunks + (c - c0) * subs + u;
                const float2 sm = part_ml[at];
                float a, b;
                fold(M, L, sm.x, sm.y, a, b);
                O = scaled(O, a, part_o[at * kDim + d], b);
            }
            ml = make_float2(M, L);
            po = O;
        } else {
            const size_t at = rh * chunks + (c - (window > 0 ? lo / chunk : c0));
            ml = part_ml[at];
            po = part_o[at * kDim + d];
        }
        const float mn = fmaxf(mm, ml.x);
        const float a = exp2f(mm - mn), b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = o * a + po * b;
        mm = mn;
    }
    const float sk = bf(sink[rh]) * kLog2e;
    const float mf = fmaxf(mm, sk);
    const float a = exp2f(mm - mf);
    const float y = o * a / (ll * a + exp2f(sk - mf));
    const float gv = bf(gate[rh * kDim + d]);
    out[rh * kDim + d] = tobf(y * (1.0f / (1.0f + expf(-gv))));
}
