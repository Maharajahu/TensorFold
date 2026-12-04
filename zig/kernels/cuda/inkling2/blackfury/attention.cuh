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

// Four consecutive output positions and four query heads share each vector
// load of the projection. Accumulators use the incumbent tap order.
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

// 64 (row, head) pairs of a key head over a block's keys (FOLD: a global chunk, split: a sub-chunk, else a chunk).
// Two 8-byte stripes from each independent KV stream, using the original addresses.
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
        // Each lane's next stripe is eight rows away (8 * 128 bytes).
        // Keep all four reads independent before their BF16 conversions.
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

// Gather one packed tile from the token-major ring into scratch. This group
// remains in flight while all warps do the preceding tile's math.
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

template <bool FOLD, bool DRAFT = false, bool FP8 = false, bool FAST_DECODE = false, bool LOAD_PAIR = false, bool DRAFT_PIPE = false,int wide=0,int tune=0,bool compact_keys=false, bool recent_first=false>
__device__ __forceinline__ void attnTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                         const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                                         float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                                         int kv_heads, int ring, int window, int chunk, int c0, int chunks,
                                         float scale, int split, uint16_t* ks, uint16_t* vs,
                                         int draft_rows = 0, int draft_lo = 0, int draft_hi = 0,
                                         inkling_kv::Fp8 cache = {}, unsigned char* packed = nullptr) {
    static_assert(!DRAFT_PIPE || (DRAFT && FP8 && !FOLD && !LOAD_PAIR));
    __shared__ float2 scales[FP8 ? kKeys : 1];
    const int2 tile = DRAFT ? make_int2(0, 0) : tiles[blockIdx.x];
    const Seg s = DRAFT ? Seg{0, draft_rows, draft_hi + 1 - draft_rows, 0, 0} : segs[tile.x];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = tile.y;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = DRAFT ? draft_hi : s.p0 + m_last / group;
    const int tile_lo = DRAFT ? draft_lo : (window > 0 ? max(0, s.p0 + m0 / group - window + 1) : 0);
    const int subs = chunk / kSub;
    const int kvh = blockIdx.y;
    // sliding layers count chunks from the tile's first key and store them from each row's first chunk
    int c, sub = 0;
    if (split) {
        // Reorder physical CTAs only. Partial outputs keep their original logical slot.
        const int z = static_cast<int>(blockIdx.z);
        const int slice = recent_first ? ((z + 96) & 127) : z;
        c = c0 + slice / subs;
        sub = slice % subs;
    } else {
        c = (window > 0 ? tile_lo / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    if (b_lo > tile_hi || b_hi < tile_lo) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool busy = m0 + warp * 16 < total;  // a warp past the tile's pairs only loads keys
    int mr[2], pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        mr[i] = m0 + warp * 16 + g + i * 8;
        ok[i] = mr[i] < total;
        const int lr = ok[i] ? mr[i] / group : 0;
        pos[i] = ok[i] ? (DRAFT ? draft_hi : s.p0 + lr) : -1;
        lo[i] = DRAFT ? draft_lo : (window > 0 ? max(0, pos[i] - window + 1) : 0);
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr[i] % group : 0);
    }
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    float acc[16][4];
    float m[2], l[2];
    float O[FOLD ? 16 : 1][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    if (FOLD)
        for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int first_pos = s.p0 + (m0 + warp * 16) / group;
    const int step = FOLD ? kSub : b_hi - b_lo + 1;
    for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
        const int s_hi = s_lo + step - 1;
        for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.0f;
        const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
        const int first_tile = k_lo & ~(kKeys - 1);
        if constexpr (DRAFT_PIPE)
            queue_draft_fp8_tile(cache, packed, first_tile, k_lo, k_hi, ring, kv_heads, kvh);
        for (int kt = first_tile; kt <= k_hi; kt += kKeys) {
            if constexpr (DRAFT_PIPE) asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            const size_t slot0 = static_cast<size_t>(kt % ring);
            if constexpr (FP8) if (threadIdx.x < kKeys) {
                const int kp = kt + threadIdx.x;
                const size_t row = DRAFT ? size_t(kp % ring) * kv_heads + kvh : head_base / kDim + slot0 + threadIdx.x;
                scales[threadIdx.x] = (kp >= k_lo && kp <= k_hi)
                    ? make_float2(cache.ks[row], cache.vs[row]) : make_float2(0.0f, 0.0f);
            }
            if constexpr(wide>0){
                const size_t base=head_base+slot0*kDim;
                const bool full_tile=kt>=k_lo && kt+kKeys-1<=k_hi;
                #pragma unroll
                for(int e=threadIdx.x;e<kKeys*16;e+=128){
                    const int row=e/16,col=e%16,dst=piece(row,col);
                    bool in=full_tile || (kt+row>=k_lo && kt+row<=k_hi);
                    const size_t at=in ? base+e*8 : head_base;
                    if constexpr(wide==2){
                        const uint4 zero=make_uint4(0,0,0,0);
                        *reinterpret_cast<uint4*>(ks+dst)=in?*reinterpret_cast<const uint4*>(kc+at):zero;
                        *reinterpret_cast<uint4*>(vs+dst)=in?*reinterpret_cast<const uint4*>(vc+at):zero;
                    }else{
                        tf_common::cp16z(ks+dst,kc+at,in);
                        tf_common::cp16z(vs+dst,vc+at,in);
                    }
                }
                if constexpr(wide==1){tf_common::cp_commit();tf_common::cp_wait<0>();}
            }else             if constexpr (DRAFT_PIPE) {
                for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
                    const int key = e >> 4, stripe = e & 15;
                    *reinterpret_cast<uint4*>(ks + piece(key, stripe)) = inkling_kv::load8(packed, e * 8);
                    *reinterpret_cast<uint4*>(vs + piece(key, stripe)) =
                        inkling_kv::load8(packed + kKeys * kDim, e * 8);
                }
            } else if (LOAD_PAIR && kt >= k_lo && kt + kKeys - 1 <= k_hi) {
                if(kt+1*kKeys+kKeys-1<=k_hi) {
                    const size_t off=head_base+size_t((kt+1*kKeys)%ring)*kDim+((threadIdx.x&63)*128);
                    const auto* line=(threadIdx.x<64 ? cache.k : cache.v)+off;
                    asm volatile("prefetch.global.L2 [%0];"::"l"(line));
                }
                if constexpr (compact_keys) stage_compact_keys(cache, head_base + slot0 * kDim, ks, vs);
                else stage_pair(cache, head_base + slot0 * kDim, ks, vs);
            } else {
                for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
                    const int key = e >> 4, col = (e & 15) * 8;
                    const int kp = kt + key;
                    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                    if (kp >= k_lo && kp <= k_hi) {
                        const size_t at = DRAFT ? (static_cast<size_t>(kp % ring) * kv_heads + kvh) * kDim + col
                                                : head_base + (slot0 + key) * kDim + col;
                        if constexpr (FP8) {
                            if constexpr (compact_keys) {
                                auto* dst = reinterpret_cast<unsigned char*>(ks) + piece(key, e & 15);
                                *reinterpret_cast<unsigned long long*>(dst) = *reinterpret_cast<const unsigned long long*>(cache.k + at);
                            } else kv = inkling_kv::load8(cache.k, at);
                            vv = inkling_kv::load8(cache.v, at);
                        } else {
                            kv = *reinterpret_cast<const uint4*>(kc + at);
                            vv = *reinterpret_cast<const uint4*>(vc + at);
                        }
                    }
                    if constexpr (compact_keys) {
                        if (kp < k_lo || kp > k_hi) {
                            auto* dst = reinterpret_cast<unsigned char*>(ks) + piece(key, e & 15);
                            *reinterpret_cast<unsigned long long*>(dst) = 0;
                        }
                    } else *reinterpret_cast<uint4*>(ks + piece(key, e & 15)) = kv;
                    *reinterpret_cast<uint4*>(vs + piece(key, e & 15)) = vv;
                }
            }
            __syncthreads();
            // Every warp queues its copy before any warp can skip the tile math.
            // The previous packed tile is no longer read after the CTAs' barrier.
            if constexpr (DRAFT_PIPE)
                if (kt + kKeys <= k_hi)
                    queue_draft_fp8_tile(cache, packed, kt + kKeys, k_lo, k_hi, ring, kv_heads, kvh);
            if (!busy) continue;
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    if constexpr (compact_keys) {
                        #pragma unroll
                        for (int f = 0; f < 4; ++f) {
                            const int offset = piece(8*j + g, 2*k + f) + 2*t;
                            const auto* src = reinterpret_cast<const unsigned char*>(ks) + offset;
                            b[f] = inkling_kv::widen_pair(*reinterpret_cast<const uint16_t*>(src));
                        }
                    } else qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + (lane & 7), 2 * k + (lane >> 3))));
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[j], qa[k+1][0], qa[k+1][1], qa[k+1][2], qa[k+1][3], b[2], b[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            // All 16 warp query/head pairs may use an entire 64-key tile.
            // The predicate is uniform, so its hot path can omit per-score bounds tests.
            const int warp_first=m0+warp*16,warp_end=warp_first+15;
            const bool all_live=(tune&2) && warp_end<total && kt>=s_lo && kt+63<=s_hi &&
                kt>=s.p0+warp_end/group-window+1 && kt+63<=s.p0+warp_first/group;
            if(all_live){
                #pragma unroll
                for(int j=0;j<8;++j){
                    #pragma unroll
                    for(int i=0;i<2;++i){
                        const int k=8*j+2*t;
                        const int d=pos[i]-(kt+k);
                        const uint16_t* bias=tab+prow[i]*kExtent+d;
                        float a=sc[j][2*i]*scales[k].x;
                        float b=sc[j][2*i+1]*scales[k+1].x;
                        sc[j][2*i]=(a*scale+bf(bias[0]))*kLog2e;
                        sc[j][2*i+1]=(b*scale+bf(bias[-1]))*kLog2e;
                        mx[i]=fmaxf(fmaxf(mx[i],sc[j][2*i]),sc[j][2*i+1]);
                    }
                }
            }else
#ifdef TF_OPT_ATTN_DECODE
            // Earlier blocks have no relative bias or causal mask on a live
            // row. Test this once per warp instead of once per score.
            if (FAST_DECODE && window==0 && kt + kKeys - 1 + kExtent <= first_pos) {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int key = 8 * j + 2 * t + (e & 1);
                        if constexpr (FP8) sc[j][e] *= scales[key].x;
                        sc[j][e] = ok[i] ? (sc[j][e] * scale + 0.0f) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else
#endif
            {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                        const int d = pos[i] - kp;
                        const float bias = !DRAFT && live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                        if constexpr (FP8) sc[j][e] *= scales[kp - kt].x;
                        sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            }
            float alpha[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
#ifdef TF_OPT_ATTN_DECODE
            uint32_t pairs[FAST_DECODE ? 8 : 1][2];
#endif
            uint16_t p[FAST_DECODE ? 1 : 8][4];
#ifdef TF_OPT_ATTN_DECODE
            if constexpr (FAST_DECODE) {
                for (int j = 0; j < 8; ++j) {
                    const int key = 8 * j + 2 * t;
                    const float va = scales[key].y, vb = scales[key + 1].y;
                    pairs[j][0] = probability_pair<true>(sc[j][0], sc[j][1], mu[0], l[0], va, vb);
                    pairs[j][1] = probability_pair<true>(sc[j][2], sc[j][3], mu[1], l[1], va, vb);
                }
            } else
#endif
            {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        p[j][e] = tobf(exp2f(sc[j][e] - mu[i]));
                        l[i] += bf(p[j][e]);
                        if constexpr (FP8) p[j][e] = tobf(bf(p[j][e]) * scales[8 * j + 2 * t + (e & 1)].y);
                    }
                }
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                uint32_t a0, a1, a2, a3;
#ifdef TF_OPT_ATTN_DECODE
                if constexpr (FAST_DECODE) {
                    a0 = pairs[2 * u][0];
                    a1 = pairs[2 * u][1];
                    a2 = pairs[2 * u + 1][0];
                    a3 = pairs[2 * u + 1][1];
                } else
#endif
                {
                    a0 = pack(p[2 * u][0], p[2 * u][1]);
                    a1 = pack(p[2 * u][2], p[2 * u][3]);
                    a2 = pack(p[2 * u + 1][0], p[2 * u + 1][1]);
                    a3 = pack(p[2 * u + 1][2], p[2 * u + 1][3]);
                }
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + (lane & 15), n + (lane >> 4))));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
        if (FOLD) {
            for (int i = 0; i < 2; ++i) {
                if (!ok[i] || s_lo > pos[i]) continue;  // the merge folds a row's sub-chunks up to its own
                float a, b;
                fold(M[i], L[i], m[i], l[i], a, b);
                for (int n = 0; n < 16; ++n) {
                    O[n][2 * i] = scaled(O[n][2 * i], a, acc[n][2 * i], b);
                    O[n][2 * i + 1] = scaled(O[n][2 * i + 1], a, acc[n][2 * i + 1], b);
                }
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        // a chunk outside the row's keys stores nothing: its slot is a neighbour (row, head)'s (kernels.partialSlot)
        if (!ok[i] || c < lo[i] / chunk || c > pos[i] / chunk || b_lo > pos[i]) continue;
        const size_t at = DRAFT ? static_cast<size_t>(blockIdx.z) * s.n * heads + prow[i]
            : (split ? prow[i] * chunks + (c - c0) * subs + sub
                     : prow[i] * chunks + (c - (window > 0 ? lo[i] / chunk : c0)));
        if (t == 0) part_ml[at] = FOLD ? make_float2(M[i], L[i]) : make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) {
            const float x = FOLD ? O[FOLD ? n : 0][2 * i] : acc[n][2 * i];
            const float y = FOLD ? O[FOLD ? n : 0][2 * i + 1] : acc[n][2 * i + 1];
            *reinterpret_cast<float2*>(o + 8 * n) = make_float2(x, y);
        }
    }
}

}  // namespace ink2

// The DSpark block reads the whole proposal block bidirectionally, with no relative
// bias or sink. It shares the same BF16 Tensor Core tiles as the target.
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
