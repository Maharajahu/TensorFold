namespace ink2 {
template <int bias_mode,int partitions, bool share_scores, int threads, int style, int mode, bool FOLD, bool DRAFT = false, bool FP8 = false, bool FAST_DECODE = false, bool LOAD_PAIR = false, bool DRAFT_PIPE = false,int wide=0,int tune=0,bool compact_keys=false, bool recent_first=false>
__device__ __forceinline__ void large_tiled(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                         const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                                         float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                                         int kv_heads, int ring, int window, int chunk, int c0, int chunks,
                                         float scale, int split, uint16_t* ks, uint16_t* vs,
                                         int schedule, int draft_rows = 0, int draft_lo = 0, int draft_hi = 0,
                                         inkling_kv::Fp8 cache = {}, unsigned char* packed = nullptr) {
    static_assert(!DRAFT_PIPE || (DRAFT && FP8 && !FOLD && !LOAD_PAIR));
    __shared__ uint16_t bias_tile[bias_mode==2?48*64:1];
    __shared__ float2 scales[FP8 ? kKeys : 1];
    const int2 tile = DRAFT ? make_int2(0, 0) : (mode>=2 ? make_int2(0,0) : tiles[blockIdx.x]);
    const Seg s = DRAFT ? Seg{0, draft_rows, draft_hi + 1 - draft_rows, 0, 0} : segs[tile.x];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = tile.y;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = DRAFT ? draft_hi : s.p0 + m_last / group;
    const int tile_lo = DRAFT ? draft_lo : (window > 0 ? max(0, s.p0 + m0 / group - window + 1) : 0);
    const int subs = chunk / kSub;
    const int linear=int(blockIdx.z)*8+int(blockIdx.y);
    const int block_bits=(schedule>>7)&7, span=1<<block_bits;
    const int kvh=(linear>>block_bits)&7;
    const int section=(linear>>(block_bits+3))*span+(linear&(span-1));
    const int reordered=(section+(schedule&127)+kvh*(schedule>>10))&127;
    // sliding layers count chunks from the tile's first key and store them from each row's first chunk
    int c, sub = 0;
    if (split) {
        // Reorder physical CTAs only. Partial outputs keep their original logical slot.
        const int z = static_cast<int>(blockIdx.z);
        const int slice=reordered;
        c = c0 + slice / subs;
        sub = slice % subs;
    } else {
        c = (window > 0 ? tile_lo / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    if (b_lo > tile_hi || b_hi < tile_lo) return;
    constexpr int cols=16/partitions;
    const int partition=(threadIdx.x>>5)%partitions, first_col=partition*cols;
    const int warp = (threadIdx.x >> 5)/partitions, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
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
    float acc[cols][4];
    float m[2], l[2];
    float O[FOLD ? 16 : 1][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    if (FOLD)
        for (int n = 0; n < cols; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int first_pos = s.p0 + (m0 + warp * 16) / group;
    const int step = FOLD ? kSub : b_hi - b_lo + 1;
    for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
        const int s_hi = s_lo + step - 1;
        for (int n = 0; n < cols; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.0f;
        const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
        const int first_tile = k_lo & ~(kKeys - 1);
        if constexpr (DRAFT_PIPE)
            queue_draft_fp8_tile(cache, packed, first_tile, k_lo, k_hi, ring, kv_heads, kvh);
        for (int kt = first_tile; kt <= k_hi; kt += kKeys) {
            if constexpr (DRAFT_PIPE) asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (threads==32) __syncwarp(); else __syncthreads();
            if constexpr(bias_mode==2){
                if(kt+63+kExtent>s.p0) {
                    for(int item=threadIdx.x;item<total*64;item+=threads){
                        const int query=item/64,delta=s.p0+query/3-(kt+item%64);
                        const size_t rh=size_t(s.row0+query/3)*24+kvh*3+query%3;
                        bias_tile[item]=unsigned(delta)<kExtent ? tab[rh*kExtent+delta] : 0;
                    }
                }
            }
            const size_t slot0 = static_cast<size_t>(kt % ring);
            if constexpr (FP8) for(int sc_idx=threadIdx.x;sc_idx<kKeys;sc_idx+=threads) {
                const int kp = kt + sc_idx;
                const size_t row = DRAFT ? size_t(kp % ring) * kv_heads + kvh : head_base / kDim + slot0 + sc_idx;
                scales[sc_idx] = (kp >= k_lo && kp <= k_hi)
                    ? make_float2(cache.ks[row], cache.vs[row]) : make_float2(0.0f, 0.0f);
            }
            if constexpr(wide>0){
                const size_t base=head_base+slot0*kDim;
                const bool full_tile=kt>=k_lo && kt+kKeys-1<=k_hi;
                #pragma unroll
                for(int e=threadIdx.x;e<kKeys*16;e+=threads){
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
                for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += threads) {
                    const int key = e >> 4, stripe = e & 15;
                    *reinterpret_cast<uint4*>(ks + piece(key, stripe)) = inkling_kv::load8(packed, e * 8);
                    *reinterpret_cast<uint4*>(vs + piece(key, stripe)) =
                        inkling_kv::load8(packed + kKeys * kDim, e * 8);
                }
            } else if (LOAD_PAIR && kt >= k_lo && kt + kKeys - 1 <= k_hi) {
                constexpr int ahead=mode==4?4:1;
                if(mode!=5 && kt+ahead*kKeys+kKeys-1<=k_hi) {
                    for(int pf=threadIdx.x;pf<128;pf+=threads){
                    const size_t off=head_base+size_t((kt+ahead*kKeys)%ring)*kDim+((pf&63)*128);
                    const auto* line=(pf<64 ? cache.k : cache.v)+off;
                    asm volatile("prefetch.global.L2 [%0];"::"l"(line));
                    }
                }
                if constexpr (style==1) warp_aligned<threads>(cache,head_base+slot0*kDim,ks,vs);
                else if constexpr (compact_keys && (kKeys*16)%(2*threads)==0) warp_compact<threads>(cache,head_base+slot0*kDim,ks,vs);
                else if constexpr (compact_keys) {
                    for(int j=threadIdx.x;j<kKeys*16;j+=threads){
                        const int row=j>>4, stripe=j&15, off=piece(row,stripe);
                        const size_t addr=head_base+slot0*kDim+j*8;
                        *reinterpret_cast<unsigned long long*>(reinterpret_cast<unsigned char*>(ks)+off)=
                            *reinterpret_cast<const unsigned long long*>(cache.k+addr);
                        *reinterpret_cast<uint4*>(vs+off)=expand_fp8_stripe(*reinterpret_cast<const unsigned long long*>(cache.v+addr));
                    }
                }

                else stage_pair(cache, head_base + slot0 * kDim, ks, vs);
            } else {
                for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += threads) {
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
            if constexpr (threads==32) __syncwarp(); else __syncthreads();
            // Every warp queues its copy before any warp can skip the tile math.
            // The previous packed tile is no longer read after the CTAs' barrier.
            if constexpr (DRAFT_PIPE)
                if (kt + kKeys <= k_hi)
                    queue_draft_fp8_tile(cache, packed, kt + kKeys, k_lo, k_hi, ring, kv_heads, kvh);
            if (!busy) continue;
            __shared__ float4 exchange[share_scores ? threads/(32*partitions)*8*32 : 1];
            float sc[8][4];
            constexpr int local_scores=share_scores?8/partitions:8;
            #pragma unroll
            for (int local=0;local<local_scores;++local) {
                const int j=share_scores ? partition*local_scores+local : local;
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
                if constexpr (share_scores)
                    exchange[(warp*8+j)*32+lane]=make_float4(sc[j][0],sc[j][1],sc[j][2],sc[j][3]);
            }
            if constexpr (share_scores) {
                asm volatile("bar.sync %0, %1;"::"r"(warp+1),"r"(partitions*32):"memory");
                #pragma unroll
                for(int j=0;j<8;++j) {
                    const float4 v=exchange[(warp*8+j)*32+lane];
                    sc[j][0]=v.x;sc[j][1]=v.y;sc[j][2]=v.z;sc[j][3]=v.w;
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
                // In a split global tile the chunk boundary is a multiple of 64.
                // Every key in this loop is nonnegative. The causal test is d >= 0.
                #pragma unroll
                for(int j=0;j<8;++j){
                    #pragma unroll
                    for(int i=0;i<2;++i){
                        #pragma unroll
                        for(int odd=0;odd<2;++odd){
                            const int key=8*j+2*t+odd;
                            const int delta=pos[i]-(kt+key);
                            float bias;
                            if constexpr(bias_mode==2){
                                bias=ok[i]?bf(bias_tile[mr[i]*64+key]):0.f;
                            }else{
                                bias=unsigned(delta)<kExtent ? bf(tab[prow[i]*kExtent+delta]) : 0.f;
                            }
                            float score=sc[j][2*i+odd]*scales[key].x;
                            score=delta>=0 ? (score*scale+bias)*kLog2e : -INFINITY;
                            sc[j][2*i+odd]=score;
                            mx[i]=fmaxf(mx[i],score);
                        }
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
            for (int n = 0; n < cols; ++n) {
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
                for (int n = 0; n < cols; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + (lane & 15), first_col + n + (lane >> 4))));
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
                for (int n = 0; n < cols; ++n) {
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
        if (partition==0 && t == 0) part_ml[at] = FOLD ? make_float2(M[i], L[i]) : make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 8*first_col + 2*t;
        for (int n = 0; n < cols; ++n) {
            const float x = FOLD ? O[FOLD ? n : 0][2 * i] : acc[n][2 * i];
            const float y = FOLD ? O[FOLD ? n : 0][2 * i + 1] : acc[n][2 * i + 1];
            *reinterpret_cast<float2*>(o + 8 * n) = make_float2(x, y);
        }
    }
}

}
template<int bias_mode,int partitions,bool share_scores,int threads,int blocks,int style=0,int mode=2> __global__ void __launch_bounds__(threads, blocks)
    large_scheduled(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                        const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                        const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                        float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                        int kv_heads, int ring, int, int chunk, int schedule, int chunks, float scale,
                        int, inkling_kv::Fp8 cache) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kDim / 2];
    __shared__ __align__(16) uint16_t vs[kKeys * kDim];
    large_tiled<bias_mode,partitions,share_scores,threads,style,mode,false,false,true,true,true,false,0,0,true,true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, mode>=2?24:heads, mode>=2?8:kv_heads, mode>=2?131072:ring, 0,
                                     mode>=2?16384:chunk, 0, mode>=2?128:chunks, scale, 1, ks, vs, schedule, 0, 0, 0, cache);
}
