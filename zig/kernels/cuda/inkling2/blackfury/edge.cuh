#include <type_traits>
#include "move.cuh"
namespace ink2p {
template<int warps,bool phased,bool bias_hot>
__device__ __forceinline__ void edgeTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                           const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                           const Seg* __restrict__ segs, float* __restrict__ part_o,
                                           float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                           int chunk, int c0, int chunks, float scale, uint16_t* smem,
                                           inkling_kv::Fp8 cache = {}) {
    constexpr int pairs=warps*16,stages=1;constexpr bool fp8=true,interior=false,split_copy=true;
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
    auto phase=[&](auto mode,int first,int stop){
        constexpr bool clean=decltype(mode)::value;
        if (first>=stop)return;
        edgeMove<true,warps*32,clean>(smem,k16,cache,row_scales[0],head_base,b_lo+first*kKeys,k_hi);
        for(int it=first;it<stop;++it){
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
            edgeMove<false,warps*32,clean>(smem+kTile,v16,cache,row_scales[0],head_base,kt,k_hi);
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
        {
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
            if (clean || (full && kt + kKeys - 1 + kExtent <= w_first)) {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const float bias = 0.0f;
                        sc[j][e] = (sc[j][e] * scale + bias) * kLog2e;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else if(bias_hot && full && kt+63<=w_first && w_last-kt<kExtent) {
                for(int j=0;j<8;++j)for(int e=0;e<4;++e){
                    const int i=e>>1,kp=kt+8*j+2*t+(e&1);
                    const float bias=bf(tab[prow[i]*kExtent+pos[i]-kp]);
                    sc[j][e]=(sc[j][e]*scale+bias)*kLog2e;
                    mx[i]=fmaxf(mx[i],sc[j][e]);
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
                if(it+1<stop)edgeMove<true,warps*32,clean>(smem,k16,cache,row_scales[0],head_base,kt+kKeys,k_hi);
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
    };
    const int first_query=s.p0+m0/group;
    const int full_tiles=phased && m0+pairs<=total ?
        min(n_tiles/16,max(0,(first_query+1-kExtent-b_lo)/kSub))*16 : 0;
    if constexpr(phased){
        phase(std::true_type{},0,full_tiles);
        if(full_tiles>0 && full_tiles<n_tiles)__syncthreads();
    }
    phase(std::false_type{},full_tiles,n_tiles);
    for (int i = 0; i < 2; ++i) {
        if (!interior && (!ok[i] || b_lo > pos[i])) continue;
        const size_t at = prow[i] * chunks + (c - c0);
        if (t == 0) part_ml[at] = make_float2(M[i], L[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n) = make_float2(O[n][2 * i], O[n][2 * i + 1]);
    }
}


}
