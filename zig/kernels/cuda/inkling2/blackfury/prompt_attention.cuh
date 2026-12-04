// Inkling 2 global-layer prompt attention: 128 (row, head) pairs share each K/V tile, with the split path's bits.
#include <cstdint>
#include <cuda_bf16.h>

#include "common/qmm_frag.cuh"

namespace ink2p {

constexpr int kDim = 128;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kSub = 1024;
constexpr int kWarps = 8;
constexpr int kPairs = kWarps * 16;
constexpr int kThreads = kWarps * 32;
constexpr int kStages = 3;
constexpr int kTile = kKeys * kDim;  // halves in a K or V tile: [key][128], 16-byte pieces swizzled by key
constexpr int kStage = 2 * kTile;    // a stage: its K tile, then its V tile
constexpr float kLog2e = 1.4426950408889634f;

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

// The half offset of a tile's 16-byte piece `c` (dims 8c..8c+7) of key `key`: pieces XOR-swizzled by key & 7.
using inkling_kv::piece;

// Load one stage of widened K/V or copy the corresponding BF16 cache directly.
template<bool widen>
__device__ __forceinline__ void loadTileData(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ kc,
                                             const uint16_t* __restrict__ vc, size_t head_base, size_t slot0,
                                             int kt, int k_lo, int k_hi, inkling_kv::Fp8 cache) {
    for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += kThreads) {
        const int key = e >> 4, col = (e & 15) * 8;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
        if constexpr (widen) {
            const uint4 zero = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(ks + piece(key, e & 15)) = in ? inkling_kv::load8(cache.k, at) : zero;
            *reinterpret_cast<uint4*>(vs + piece(key, e & 15)) = in ? inkling_kv::load8(cache.v, at) : zero;
        } else {
            tf_common::cp16z(ks + piece(key, e & 15), kc + at, in);
            tf_common::cp16z(vs + piece(key, e & 15), vc + at, in);
        }
    }
}

// The K/V tile load: keys kt..kt+63 of a key head into the stage's bf16 tiles, zeros outside [k_lo, k_hi] (async).
template<bool fp8, bool interior = false, int threads = kThreads>
__device__ __forceinline__ void loadTile(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, size_t head_base, int ring, int kt,
                                         int k_lo, int k_hi, inkling_kv::Fp8 cache, float2* scales) {
    const size_t slot0 = static_cast<size_t>(interior || kt < ring ? kt : kt % ring);
#ifdef TF_OPT_KV_MIRROR
    if constexpr (fp8) {
        // An interior tile of the existing mirror has no masking or widening work.
        // The last partial tile and callers without a mirror keep the general path.
        if (interior || (kc && vc && kt >= k_lo && kt + kKeys - 1 <= k_hi && slot0 + kKeys <= ring)) {
            if (threadIdx.x < kKeys) {
                const size_t row = head_base / kDim + slot0 + threadIdx.x;
                scales[threadIdx.x] = make_float2(cache.ks[row], cache.vs[row]);
            }
            const size_t base = head_base + slot0 * kDim;
            #pragma unroll
            for (int step = 0; step < kKeys * (kDim / 8) / threads; ++step) {
                const int vector = int(threadIdx.x) + step * threads;
                const int dest = piece(vector >> 4, vector & 15);
                const size_t src = base + vector * 8;
                tf_common::cp16(ks + dest, kc + src);
                tf_common::cp16(vs + dest, vc + src);
            }
            tf_common::cp_commit();
            return;
        }
    }
#endif
    if constexpr (fp8) if (threadIdx.x < kKeys) {
        const int kp = kt + threadIdx.x;
        const size_t row = head_base / kDim + slot0 + threadIdx.x;
        scales[threadIdx.x] = (kp >= k_lo && kp <= k_hi)
            ? make_float2(cache.ks[row], cache.vs[row]) : make_float2(0.0f, 0.0f);
    }
#ifdef TF_OPT_KV_MIRROR
    // Both pointers denote the unscaled BF16 widening of the quantized codes.
    // A missing mirror keeps the compressed load, including FP8 row scales.
    if constexpr (fp8) {
        if (kc != nullptr && vc != nullptr) {
            loadTileData<false>(ks, vs, kc, vc, head_base, slot0, kt, k_lo, k_hi, cache);
        } else {
            loadTileData<true>(ks, vs, kc, vc, head_base, slot0, kt, k_lo, k_hi, cache);
        }
    } else
#endif
    {
        loadTileData<fp8>(ks, vs, kc, vc, head_base, slot0, kt, k_lo, k_hi, cache);
    }
    tf_common::cp_commit();
}

// Complete global tiles use the unscaled BF16 mirror and separate FP8 row scales.
template<bool key, int threads>
__device__ __forceinline__ void loadMirror(uint16_t* destination, const uint16_t* source,
                                          inkling_kv::Fp8 cache, float2* scales,
                                          size_t head_base, int position) {
    // The next tile's scale pair must be published together with K.
    // Probability formation reads V scales before the V data wait.
    if constexpr (key) {
        if (threadIdx.x < kKeys) {
            const size_t row = head_base / kDim + position + threadIdx.x;
            scales[threadIdx.x] = make_float2(cache.ks[row], cache.vs[row]);
        }
    }
    const size_t base = head_base + size_t(position) * kDim;
    #pragma unroll
    for (int step = 0; step < kKeys * (kDim / 8) / threads; ++step) {
        const int vector = int(threadIdx.x) + step * threads;
        tf_common::cp16(destination + piece(vector >> 4, vector & 15), source + base + vector * 8);
    }
    tf_common::cp_commit();
}

// A block's prompt pairs (tile of kPairs pairs, key head, chunk).
template<bool fp8 = false, bool interior = false, int warps = kWarps, int stages = kStages, bool split_copy = false>
__device__ __forceinline__ void promptTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                           const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                           const Seg* __restrict__ segs, float* __restrict__ part_o,
                                           float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                           int chunk, int c0, int chunks, float scale, uint16_t* smem,
                                           inkling_kv::Fp8 cache = {}) {
    constexpr int pairs = warps * 16;
    __shared__ float2 row_scales[fp8 ? stages : 1][fp8 ? kKeys : 1];
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = static_cast<int>(blockIdx.x) * pairs;
    if (m0 >= total) return;
    const int tile_hi = s.p0 + min(m0 + pairs - 1, total - 1) / group;
    const int kvh = blockIdx.y;
    const int c = c0 + static_cast<int>(blockIdx.z);
    const int b_lo = c * chunk, b_hi = b_lo + chunk - 1;
    if (b_lo > tile_hi) return;
    const int k_hi = interior ? b_hi : min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    const int w_first = s.p0 + w0 / group, w_last = s.p0 + min(w0 + 15, total - 1) / group;
    int pos[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = interior || mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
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
    float O[16][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    // ldmatrix lanes: K rows 8j + (lane & 7), pieces 2k + lane / 8; V rows 16u + lane % 16, pieces n + lane / 16
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    const uint16_t* k16 = kc;
    const uint16_t* v16 = vc;
    static_assert(!split_copy || (fp8 && interior && stages == 1));
    if constexpr (split_copy)
        loadMirror<true, warps * 32>(smem, k16, cache, row_scales[0], head_base, b_lo);
    for (int st = 0; st < stages - 1; ++st) {
        if (st < n_tiles) loadTile<fp8, interior, warps * 32>(smem + st * kStage, smem + st * kStage + kTile, k16, v16, head_base, ring,
                                       b_lo + st * kKeys, b_lo, k_hi, cache, fp8 ? row_scales[st] : nullptr);
        else tf_common::cp_commit();
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeys;
        const int s_lo = b_lo + (it / (kSub / kKeys)) * kSub, s_hi = s_lo + kSub - 1;
        if (it % (kSub / kKeys) == 0) {
            for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            m[0] = m[1] = -INFINITY;
            l[0] = l[1] = 0.0f;
        }
        if constexpr (split_copy) {
            // Wait for K and for all consumers of the previous V. The new V copy
            // overlaps QK and softmax, which require only K and its row scales.
            tf_common::cp_wait<0>();
            __syncthreads();
            loadMirror<false, warps * 32>(smem + kTile, v16, cache, row_scales[0], head_base, kt);
        } else if constexpr (stages == 1) {
            // Every warp finishes using this tile before another warp can overwrite it.
            if (it != 0) __syncthreads();
            loadTile<fp8, interior, warps * 32>(smem, smem + kTile, k16, v16, head_base, ring,
                                                kt, b_lo, k_hi, cache, row_scales[0]);
            tf_common::cp_wait<0>();
            __syncthreads();
        } else {
            tf_common::cp_wait<stages - 2>();
            __syncthreads();  // tile `it` is in; every warp is past tile it-1, whose stage the next load takes
            if (it + stages - 1 < n_tiles) {
                uint16_t* nx = smem + ((it + stages - 1) % stages) * kStage;
                loadTile<fp8, interior, warps * 32>(nx, nx + kTile, k16, v16, head_base, ring, kt + (stages - 1) * kKeys, b_lo, k_hi,
                              cache, fp8 ? row_scales[(it + stages - 1) % stages] : nullptr);
            } else {
                tf_common::cp_commit();
            }
        }
        const uint16_t* ks = smem + (it % stages) * kStage;
        const uint16_t* vs = ks + kTile;
        if (interior || (busy && kt <= w_last)) {
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + k_row, 2 * k + k_pc)));
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            if constexpr (fp8) {
                for (int j = 0; j < 8; ++j) for (int e = 0; e < 4; ++e)
                    sc[j][e] *= row_scales[it % stages][8 * j + 2 * t + (e & 1)].x;
            }
            if (interior || (full && kt + kKeys - 1 + kExtent <= w_first)) {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const float bias = 0.0f;
                        sc[j][e] = (sc[j][e] * scale + bias) * kLog2e;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                        const int d = pos[i] - kp;
                        const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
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
            uint32_t pk[8][2];  // P as the A fragments: pk[j][i] packs keys 8j+2t, +1 of row g + 8i
            for (int j = 0; j < 8; ++j) {
#ifdef TF_OPT_ATTN_PREFILL
                const int key = 8 * j + 2 * t;
                const float va = fp8 ? row_scales[it % stages][key].y : 0.0f;
                const float vb = fp8 ? row_scales[it % stages][key + 1].y : 0.0f;
                pk[j][0] = ink2::probability_pair<fp8>(sc[j][0], sc[j][1], mu[0], l[0], va, vb);
                pk[j][1] = ink2::probability_pair<fp8>(sc[j][2], sc[j][3], mu[1], l[1], va, vb);
#else
                uint16_t p[4];
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[e]);
                    if constexpr (fp8) p[e] = tobf(bf(p[e]) * row_scales[it % stages][8 * j + 2 * t + (e & 1)].y);
                }
                pk[j][0] = pack(p[0], p[1]);
                pk[j][1] = pack(p[2], p[3]);
#endif
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            if constexpr (split_copy) {
                // All warps have consumed K here. Fetch the next K while PV
                // consumes the current V from the other half of shared memory.
                tf_common::cp_wait<0>();
                __syncthreads();
                if (it + 1 < n_tiles)
                    loadMirror<true, warps * 32>(smem, k16, cache, row_scales[0], head_base, kt + kKeys);
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if ((interior || busy) && (it % (kSub / kKeys) == kSub / kKeys - 1 || it == n_tiles - 1)) {
            for (int i = 0; i < 2; ++i) {
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            }
            for (int i = 0; i < 2; ++i) {
                if (!interior && (!ok[i] || s_lo > pos[i])) continue;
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
        if (!interior && (!ok[i] || b_lo > pos[i])) continue;
        const size_t at = prow[i] * chunks + (c - c0);
        if (t == 0) part_ml[at] = make_float2(M[i], L[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n) = make_float2(O[n][2 * i], O[n][2 * i + 1]);
    }
}

}  // namespace ink2p

#define TF_INK2_PROMPT_ARGS                                                                                       \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,             \
        const uint16_t *__restrict__ tab, const ink2p::Seg *__restrict__ segs, float *__restrict__ part_o,      \
        float2 *__restrict__ part_ml, int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale

// One stream's prompt rows on a global layer with bf16 caches.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt(TF_INK2_PROMPT_ARGS) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale, smem);
}

extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
tf_ink2_attn_prompt_fp8(TF_INK2_PROMPT_ARGS, inkling_kv::Fp8 cache) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale, smem, cache);
}

extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
tf_ink2_attn_prompt_interior(TF_INK2_PROMPT_ARGS, inkling_kv::Fp8 cache) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<true,true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale, smem, cache);
}

// Smaller complete-chunk CTAs allow at least two blocks to share an SM.
extern "C" __global__ void __launch_bounds__(128, 2)
tf_ink2_attn_prompt_interior_4w(TF_INK2_PROMPT_ARGS, inkling_kv::Fp8 cache) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<true, true, 4, 1>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads,
                                       ring, chunk, c0, chunks, scale, smem, cache);
}


extern "C" __global__ void __launch_bounds__(128, 2)
tf_ink2_attn_prompt_interior_overlap(TF_INK2_PROMPT_ARGS, inkling_kv::Fp8 cache) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<true, true, 4, 1, true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads,
                                             ring, chunk, c0, chunks, scale, smem, cache);
}


// A long prompt block contains interiors even across its own diagonal. Classify
// the containing 128-pair CTA identically for the 128- and 64-pair kernels.
template<bool accelerated>
__global__ void __launch_bounds__(accelerated ? 128 : 256,1)
prompt_diagonal(TF_INK2_PROMPT_ARGS, inkling_kv::Fp8 cache) {
    constexpr int pairs=accelerated ? 64 : 128;
    const ink2p::Seg seg=segs[0];
    const int group=heads/kv_heads, pair0=(int(blockIdx.x)*pairs/128)*128;
    const int last_key=(c0+int(blockIdx.z)+1)*chunk-1;
    const bool old=pair0+128<=seg.n*group && last_key<ring &&
                   last_key+ink2p::kExtent<=seg.p0+pair0/group;
    if(old!=accelerated)return;
    extern __shared__ __align__(16) uint16_t smem[];
    if constexpr(accelerated)
        ink2p::promptTile<true,true,4,1,true>(q,kc,vc,tab,segs,part_o,part_ml,heads,kv_heads,ring,chunk,c0,chunks,scale,smem,cache);
    else
        ink2p::promptTile<true>(q,kc,vc,tab,segs,part_o,part_ml,heads,kv_heads,ring,chunk,c0,chunks,scale,smem,cache);
}
