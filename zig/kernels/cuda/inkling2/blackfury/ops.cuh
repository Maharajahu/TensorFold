// Text path for the fixed-loop Inkling 2 Mini checkpoint.
// These kernels retain the expert codes and block scales in their checkpoint layouts.
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include "common/fp_pairs.cuh"

namespace tf_inkling_mini {

using Bf = __nv_bfloat16;
using u8 = uint8_t;
constexpr int width = 2304;
constexpr int mid = 1152;
constexpr int heads = 24;
constexpr int kv_heads = 8;
constexpr int head_dim = 128;
constexpr int experts = 128;
constexpr int top = 8;
constexpr int padded_vocab = 201024;
constexpr int vocab = 200058;
constexpr int max_batch = 16384;
constexpr int layer_count = 24;
constexpr int visit_count = 48;
constexpr int window = 1024;
constexpr int core_start = 6;
constexpr int core_end = 18;
constexpr int rank = 64;
constexpr int max_blocks = 5;

__device__ __forceinline__ float value(Bf x) { return __bfloat162float(x); }
__device__ __forceinline__ Bf bf(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset /= 2) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
__device__ float block_sum(float x, float* scratch) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x / 32] = x;
    __syncthreads();
    x = threadIdx.x < blockDim.x / 32 ? scratch[threadIdx.x] : 0.0f;
    x = warp_sum(x);
    if (threadIdx.x == 0) scratch[0] = x;
    __syncthreads();
    return scratch[0];
}

__device__ __forceinline__ void normalize_embedding_row(const Bf* x, const Bf* gamma, float* y, float* partial) {
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) sum += value(x[c]) * value(x[c]);
    const float scale = rsqrtf(block_sum(sum, partial) / width + 1e-6f);
    for (int c = threadIdx.x; c < width; c += blockDim.x) y[c] = value(bf(value(x[c]) * scale * value(gamma[c])));
}

__global__ void embed(const Bf* weights, const Bf* gamma, const uint32_t* tokens, float* out) {
    __shared__ float partial[8];
    normalize_embedding_row(weights + size_t(tokens[blockIdx.x]) * width, gamma, out + blockIdx.x * width, partial);
}

__global__ void rms(const float* x, const Bf* gamma, Bf* y, int stride) {
    __shared__ float partial[8];
    x += blockIdx.x * width;
    y += blockIdx.x * stride;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) sum += x[c] * x[c];
    const float scale = rsqrtf(block_sum(sum, partial) / width + 1e-6f);
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        y[c] = bf(x[c] * scale * (gamma ? value(gamma[c]) : 1.0f));
}

struct Streams {
    const float* rows[max_blocks];
    int count;
};

// Normalized values and depth scores share the same RMS. One CTA computes one token/query pair.
__global__ void mix(Streams streams, const float* query, float* out) {
    __shared__ float2 partial[8];
    __shared__ float norm[max_blocks], logit[max_blocks], coefficients[max_blocks];
    const int offset = blockIdx.x * width;
    for (int i = 0; i < streams.count; ++i) {
        const float* x = streams.rows[i] + offset;
        float dot = 0.0f;
        float sq = 0.0f;
        for (int c = threadIdx.x; c < width; c += blockDim.x) {
            const float v = x[c];
            dot += v * query[c];
            sq += v * v;
        }
        sq = warp_sum(sq);
        dot = warp_sum(dot);
        if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = make_float2(sq, dot);
        __syncthreads();
        if (threadIdx.x < 32) {
            const float2 v = threadIdx.x < 8 ? partial[threadIdx.x] : make_float2(0.0f, 0.0f);
            const float sum = warp_sum(v.x), score = warp_sum(v.y);
            if (threadIdx.x == 0) {
                norm[i] = rsqrtf(sum / width + 1e-6f);
                logit[i] = score * norm[i] * (1.0f / 48.0f);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float best = logit[0];
        for (int i = 1; i < streams.count; ++i) best = fmaxf(best, logit[i]);
        float total = 0.0f;
        for (int i = 0; i < streams.count; ++i) total += (coefficients[i] = expf(logit[i] - best));
        for (int i = 0; i < streams.count; ++i) coefficients[i] *= norm[i] / total;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float result = 0.0f;
        for (int i = 0; i < streams.count; ++i) result += coefficients[i] * streams.rows[i][offset + c];
        out[offset + c] = result;
    }
}

template<bool joined>
__global__ void apply_controller(const float* x, const float* msg, const float* gain, const float* forget, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int j = joined ? i + (i / width) * width : i;
    const float f = joined ? gain[j + width] : forget[i];
    y[i] = (1.0f - tanhf(f)) * x[i] + tanhf(gain[j]) * msg[i];
}

__global__ void residual(const float* prior, const Bf* delta, float* dest, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dest[i] = (prior ? prior[i] : 0.0f) + value(delta[i]);
}

// Static taps are stored oldest-to-newest. Dynamic taps are stored by lag (current-to-oldest).
__global__ void convolve(const Bf* x, const Bf* tap, const Bf* dynamic, Bf* state, Bf* out, int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols) return;
    float sum = value(x[r * cols + c]);
    for (int lag = 0; lag < 4; ++lag) {
        const int j = r - lag;
        const float sample = value(j >= 0 ? x[j * cols + c] : state[(j + 3) * cols + c]);
        float weight = dynamic ? value(tap[lag * cols + c]) : value(tap[c * 4 + 3 - lag]);
        if (dynamic) weight += value(dynamic[r * kv_heads * 4 + (c / head_dim) * 4 + lag]);
        sum += sample * weight;
    }
    out[r * cols + c] = bf(sum * (dynamic ? 1.0f / 3.0f : 0.4472135954999579f));
}

__global__ void convolve_save(const Bf* x, const Bf* tap, const Bf* dynamic, Bf* state, Bf* out, int rows, int cols, Bf* saved) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols) return;
    const Bf center = x[r * cols + c];
    saved[r * cols + c] = center;
    float sum = value(center);
    for (int lag = 0; lag < 4; ++lag) {
        const int j = r - lag;
        const float sample = value(j >= 0 ? x[j * cols + c] : state[(j + 3) * cols + c]);
        float weight = dynamic ? value(tap[lag * cols + c]) : value(tap[c * 4 + 3 - lag]);
        if (dynamic) weight += value(dynamic[r * kv_heads * 4 + (c / head_dim) * 4 + lag]);
        sum += sample * weight;
    }
    out[r * cols + c] = bf(sum * (dynamic ? 1.0f / 3.0f : 0.4472135954999579f));
}

// Keep the convolution's BF16 output boundary, then immediately add the FP32 residual.
__global__ void compare_residual_bits(const float* a, const float* b, int n, unsigned* diff,
                                       bool flip = false) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned mismatches=__ballot_sync(0xffffffffu, i<n &&
        (__float_as_uint(a[i]) ^ unsigned(flip && i==0)) != __float_as_uint(b[i]));
    if((threadIdx.x & 31)==0 && mismatches) atomicAdd(diff,__popc(mismatches));
}
template<int block_rows, bool save>
__global__ void convolve_residual(const Bf* x, const Bf* tap, const Bf* state, Bf* saved,
                                  float* residual, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int start = blockIdx.y * block_rows;
    if (c >= width) return;
    const float k0 = value(tap[c*4+3]), k1 = value(tap[c*4+2]);
    const float k2 = value(tap[c*4+1]), k3 = value(tap[c*4]);
    float history[3];
    #pragma unroll
    for(int j=0; j<3; ++j){
        const int index=start-3+j;
        history[j]=value(index<0 ? state[(index+3)*width+c] : x[index*width+c]);
    }
    #pragma unroll
    for(int r=0; r<block_rows; ++r){
        if(start+r>=rows) break;
        const int i=(start+r)*width+c;
        const Bf raw=x[i];
        const float current=value(raw);
        if constexpr(save) saved[i]=raw;
        float sum=current;
        sum+=current*k0; sum+=history[2]*k1; sum+=history[1]*k2; sum+=history[0]*k3;
        residual[i]+=value(bf(sum*0.4472135954999579f));
        history[0]=history[1]; history[1]=history[2]; history[2]=current;
    }
}

__global__ void conv_commit(const Bf* x, Bf* state, int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    for (int i = 0; i < 3; ++i) {
        const int j = rows - 3 + i;
        state[i * cols + c] = j >= 0 ? x[j * cols + c] : state[(j + 3) * cols + c];
    }
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Selection bias affects membership only. The original sigmoid scores supply the route weights.
__global__ void route(const float* logits, const float* bias, int* ids, float* weights,
                      int* counts, int* destinations, int rows) {
    static_assert(experts == 128 && top <= 32);
    const int r = blockIdx.x, lane = threadIdx.x;
    float raw[4], scores[4];
    for (int i = 0; i < 4; ++i) {
        const int e = 32 * i + lane;
        raw[i] = sigmoid(logits[r * experts + e]);
        scores[i] = raw[i] + bias[e];
    }
    float total = 0.0f, selected_weight = 0.0f;
    int selected = 0;
    for (int j = 0; j < top; ++j) {
        int group = 0;
        for (int i = 1; i < 4; ++i) if (scores[i] > scores[group]) group = i;
        float high = scores[group];
        // Map finite signed floats to integers in numeric order; equal logits select the lowest expert ID.
        const unsigned bits = __float_as_uint(high == 0.0f ? 0.0f : high);
        const unsigned ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
        const unsigned best = __reduce_max_sync(0xffffffffu, ordered);
        const int winner = __reduce_min_sync(0xffffffffu, ordered == best ? 32 * group + lane : experts);
        const float weight = __shfl_sync(0xffffffffu, raw[group], winner & 31);
        if (lane == (winner & 31)) scores[group] = -INFINITY;
        if (lane == j) { selected = winner; selected_weight = weight; }
        total += weight;
    }
    if (lane < top) {
        const int i = r * top + lane;
        ids[i] = selected;
        weights[i] = selected_weight * (8.0f / (total + 1e-20f));
        if (rows) {
            const int at = atomicAdd(counts + selected, 1);
            destinations[selected * rows + at] = i;
        }
    }
}

__global__ void expert_tasks(const int* counts, int2* tasks, int* n, int rows_per_tile) {
    const int e = threadIdx.x;
    const int blocks = (counts[e] + rows_per_tile - 1) / rows_per_tile;
    if (blocks == 0) return;
    const int first = atomicAdd(n, blocks);
    for (int i = 0; i < blocks; ++i) tasks[first + i] = make_int2(e, i * rows_per_tile);
}

struct Packed {
    const u8* data;
    const u8* scale;
    const float* amax;
    float inverse_denominator;
};

#include "expert_quant.cuh"

__device__ __forceinline__ float e4m3(u8 x) {
    __nv_fp8_e4m3 v;
    v.__x = x;
    return float(v);
}

__device__ __forceinline__ float e2m1(u8 x) {
    const unsigned m = x & 7;
    const unsigned exponent = ((m >> 1) + 126) << 23;
    const unsigned normal = exponent | ((m & 1) << 22);
    const unsigned tiny = (m & 1) * 0x3f000000;
    return __uint_as_float((m < 2 ? tiny : normal) | ((x & 8u) << 28));
}

template<bool fp4>
__device__ __forceinline__ float packed_value(const u8* data, const u8* scale, int c) {
    if constexpr (fp4) {
        return e2m1(data[c / 2] >> ((c & 1) * 4)) * e4m3(scale[c / 16]);
    } else {
        const unsigned exponent = scale[c / 32];
        const float factor = exponent == 0 ? 0x1p-127f : __uint_as_float(exponent << 23);
        return e4m3(data[c]) * factor;
    }
}

template<bool fp4>
__device__ __forceinline__ float expert_result(float acc, Packed w, const float* row_amax, int row, int expert) {
    float v = value(bf(acc));
    if constexpr (fp4) v = value(bf(v * ((row_amax[row] * w.amax[expert]) * w.inverse_denominator)));
    return v;
}

__device__ __forceinline__ Bf swiglu(float gate, float up, float gamma) {
    float sig, g, u;
    asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
        "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 %0, t; }" : "=f"(sig) : "f"(gate));
    asm("tanh.approx.f32 %0, %1;" : "=f"(g) : "f"(gate * 0.25f));
    asm("tanh.approx.f32 %0, %1;" : "=f"(u) : "f"(__fdiv_rn(up, 25.0f)));
    return bf((4.0f * g * sig) * (25.0f * u) * gamma);
}

// One warp per output row for single-token decode. Each lane reads a complete code word.
template<bool fp4, bool gate_up>
__global__ void expert_vector(Packed w, const Bf* x, const int* ids, const float* row_amax, float* out) {
    constexpr int k = gate_up ? width : mid;
    constexpr int n = width;
    constexpr int pack = fp4 ? 8 : 4;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    if (row >= n) return;
    const int expert = ids[r];
    const size_t base = size_t(expert) * n + row;
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(w.data) + base * (k / pack);
    const u8* scales = w.scale + base * (k / (fp4 ? 16 : 32));
    const Bf* src = x + (gate_up ? (r / top) * k : r * k);
    float dot = 0.0f;
    for (int word = lane; word < k / pack; word += 32) {
        const uint32_t code = codes[word];
        const u8 scale_code = scales[word / (fp4 ? 2 : 8)];
        const float scale = fp4 ? e4m3(scale_code)
            : (scale_code == 0 ? 0x1p-127f : __uint_as_float(unsigned(scale_code) << 23));
        float block = 0.0f;
#if TF_FP_NATIVE
        uint32_t input[pack / 2];
        if constexpr (fp4) {
            const uint4 x4 = *reinterpret_cast<const uint4*>(src + word * pack);
            input[0] = x4.x; input[1] = x4.y; input[2] = x4.z; input[3] = x4.w;
        } else {
            const uint2 x2 = *reinterpret_cast<const uint2*>(src + word * pack);
            input[0] = x2.x; input[1] = x2.y;
        }
        #pragma unroll
        for (int j = 0; j < pack / 2; ++j) {
            const uint32_t w2 = fp4 ? tf_common::e2m1x2(code >> (8 * j)) : tf_common::e4m3x2(code >> (16 * j));
            block += __uint_as_float(w2 << 16) * __uint_as_float(input[j] << 16);
            block += __uint_as_float(w2 & 0xffff0000u) * __uint_as_float(input[j] & 0xffff0000u);
        }
#else
        #pragma unroll
        for (int j = 0; j < pack; ++j) {
            const float v = fp4 ? e2m1(u8(code >> (4 * j))) : e4m3(u8(code >> (8 * j)));
            block += v * value(src[word * pack + j]);
        }
#endif
        dot += block * scale;
    }
    dot = warp_sum(dot);
    if (lane == 0) out[r * n + row] = expert_result<fp4>(dot, w, row_amax, gate_up ? r / top : r, expert);
}

__global__ void activate(const float* x, const float* weights, Bf* output) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c < mid) output[r * mid + c] = swiglu(x[r * width + 2 * c], x[r * width + 2 * c + 1], weights[r]);
}

template<bool fp4>
__device__ __forceinline__ uint4 expand_expert_tile8(const u8* data, const u8* scale, int c) {
#if TF_FP_NATIVE
    using namespace tf_common;
    if constexpr (fp4) {
        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(data + c / 2));
        const uint32_t s = e4m3x2(uint32_t(scale[c / 16]) * 0x0101u);
        return make_uint4(mul2(e2m1x2(w), s), mul2(e2m1x2(w >> 8), s),
                          mul2(e2m1x2(w >> 16), s), mul2(e2m1x2(w >> 24), s));
    } else {
        const uint2 w = __ldg(reinterpret_cast<const uint2*>(data + c));
        const uint32_t exponent = scale[c / 32];
        const uint32_t s = (exponent ? exponent << 7 : 0x0040u) * 0x00010001u;
        return make_uint4(mul2(e4m3x2(w.x), s), mul2(e4m3x2(w.x >> 16), s),
                          mul2(e4m3x2(w.y), s), mul2(e4m3x2(w.y >> 16), s));
    }
#else
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned lo = __bfloat16_as_ushort(bf(packed_value<fp4>(data, scale, c + 2 * i)));
        const unsigned hi = __bfloat16_as_ushort(bf(packed_value<fp4>(data, scale, c + 2 * i + 1)));
        w[i] = lo | (hi << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
#endif
}

#ifndef TF_OPT_PREFILL
#define TF_OPT_PREFILL 0
#endif
#ifndef TF_OPT_PREFILL_BF16_DOWN
#define TF_OPT_PREFILL_BF16_DOWN 0
#endif

constexpr int packed_expert_rows = [] {
    switch (TF_OPT_PREFILL) {
    case 1: case 2: case 6: return 64;
    case 3: case 7: return 96;
    case 5: return 128;
    default: return 32;
    }
}();
constexpr int packed_expert_k = TF_OPT_PREFILL == 6 || TF_OPT_PREFILL == 7 ? 128 : 64;

// Grouped prefill GEMM. Each packed weight tile serves multiple 16-row fragments.
template<bool fp4, bool gate_up, bool packed = false, bool cache_routes = false>
__global__ void expert_matrix(Packed w, const Bf* x, const int* counts, const int* destination,
                              const int2* tasks, const int* n_tasks, int rows, const float* row_amax,
                              const float* weights, Bf* up, float* down) {
    namespace wm = nvcuda::wmma;
    constexpr int k = gate_up ? width : mid;
    constexpr int tile_n = 64, tile_m = packed ? packed_expert_rows : 16;
    constexpr int tile_k = packed ? packed_expert_k : 32;
    constexpr bool async_input = packed && TF_OPT_PREFILL >= 2;
    constexpr int a_stride = tile_k + ((fp4 && async_input) ? 8 : 0);
    constexpr int b_stride = tile_k + (async_input ? 8 : 0);
    static_assert(k % tile_k == 0 && tile_k % 16 == 0 && b_stride % 8 == 0);
    static_assert((tile_m * a_stride + tile_n * b_stride) * sizeof(Bf) + 4 * 16 * 16 * sizeof(float) < 48 * 1024);
    if (int(blockIdx.y) >= *n_tasks) return;
    const int2 task = tasks[blockIdx.y];
    const int expert = task.x, start = task.y;
    const int count = min(tile_m, counts[expert] - start);
    const int* routes = destination + expert * rows + start;
    const int c0 = blockIdx.x * tile_n;
    const int warp = threadIdx.x / 32;
    const u8* data = w.data + (size_t(expert) * width + c0) * (fp4 ? k / 2 : k);
    const u8* scale = w.scale + (size_t(expert) * width + c0) * (k / (fp4 ? 16 : 32));
    __shared__ __align__(32) Bf a[tile_m * a_stride], b[tile_n * b_stride];
    __shared__ __align__(32) float tile[4][16 * 16];
    const int active = (count + 15) / 16;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[tile_m / 16];
    for (auto& z : acc) wm::fill_fragment(z, 0.0f);
    // An 8192-row prompt gathers the same routed input for every 64-column K step.
    // Each lane owns one vector in eight rows. Pin those 32-bit element offsets once.
    auto accumulate = [&](auto full) {
        constexpr bool full_tile = decltype(full)::value;
        constexpr int vecs = tile_k / 8;
        int offsets[cache_routes ? tile_m * vecs / 128 : 1];
        if constexpr (cache_routes) {
            static_assert(packed && tile_m == 128 && tile_k == 64);
            #pragma unroll
            for (int v = 0; v < tile_m * vecs / 128; ++v) {
                const int row = (128 * v + threadIdx.x) / vecs;
                const int slot = (full_tile || row < count) ? routes[row] : 0;
                offsets[v] = (gate_up ? slot / top : slot) * k;
            }
        }
        for (int p = 0; p < k; p += tile_k) {
            if constexpr (packed) {
                constexpr int vecs = tile_k / 8;
                if constexpr (cache_routes) {
                    #pragma unroll
                    for (int v = 0; v < tile_m * vecs / 128; ++v) {
                        const int i = threadIdx.x + v * 128;
                        const int r = i / vecs, c = p + (i % vecs) * 8;
                        const Bf* input = x + offsets[v] + c;
                        if constexpr (async_input) {
                            const unsigned dst = __cvta_generic_to_shared(a + r * a_stride + (i % vecs) * 8);
                            const int bytes = full_tile || r < count ? 16 : 0;
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                         :: "r"(dst), "l"(input), "r"(bytes) : "memory");
                        } else {
                            reinterpret_cast<uint4*>(a)[i] = r < count
                                ? __ldg(reinterpret_cast<const uint4*>(input)) : make_uint4(0, 0, 0, 0);
                        }
                    }
                } else {
                    for (int i = threadIdx.x; i < tile_m * vecs; i += blockDim.x) {
                        const int r = i / vecs, c = p + (i % vecs) * 8;
                        const int from = r < count ? routes[r] : 0;
                        const Bf* input = x + (gate_up ? from / top : from) * k + c;
                        if constexpr (async_input) {
                            const unsigned dst = __cvta_generic_to_shared(a + r * a_stride + (i % vecs) * 8);
                            const int bytes = r < count ? 16 : 0;
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                         :: "r"(dst), "l"(input), "r"(bytes) : "memory");
                        } else {
                            reinterpret_cast<uint4*>(a)[i] = r < count
                                ? __ldg(reinterpret_cast<const uint4*>(input)) : make_uint4(0, 0, 0, 0);
                        }
                    }
                }
                for (int i = threadIdx.x; i < tile_n * vecs; i += blockDim.x) {
                    const int r = i / vecs, c = p + (i % vecs) * 8;
                    *reinterpret_cast<uint4*>(b + r * b_stride + (i % vecs) * 8) =
                        expand_expert_tile8<fp4>(data + r * (fp4 ? k / 2 : k),
                        scale + r * (k / (fp4 ? 16 : 32)), c);
                }
            } else {
                for (int i = threadIdx.x; i < tile_m * tile_k; i += blockDim.x) {
                    const int r = i / tile_k;
                    const int from = r < count ? routes[r] : 0;
                    a[i] = r < count ? x[(gate_up ? from / top : from) * k + p + i % tile_k] : bf(0.0f);
                }
                for (int i = threadIdx.x; i < tile_n * tile_k; i += blockDim.x) {
                    const int r = i / tile_k;
                    b[i] = bf(packed_value<fp4>(data + r * (fp4 ? k / 2 : k),
                        scale + r * (k / (fp4 ? 16 : 32)), p + i % tile_k));
                }
            }
            if constexpr (async_input) asm volatile("cp.async.wait_all;" ::: "memory");
            __syncthreads();
            for (int j = 0; j < tile_k; j += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, Bf, wm::row_major> sa;
                wm::fragment<wm::matrix_b, 16, 16, 16, Bf, wm::col_major> sb;
                wm::load_matrix_sync(sb, b + warp * 16 * b_stride + j, b_stride);
                #pragma unroll
                for (int m = 0; m < tile_m / 16; ++m) {
                    if constexpr (!full_tile) if (m >= active) break;
                    wm::load_matrix_sync(sa, a + m * 16 * a_stride + j, a_stride);
                    wm::mma_sync(acc[m], sa, sb, acc[m]);
                }
            }
            __syncthreads();
        }
    };
    if constexpr (cache_routes) {
        if (count == tile_m) accumulate(std::true_type{});
        else accumulate(std::false_type{});
    } else {
        accumulate(std::false_type{});
    }
    constexpr int columns = gate_up ? 8 : 16;
    #pragma unroll
    for (int m = 0; m < tile_m / 16; ++m) {
        if (m >= active) break;
        wm::store_matrix_sync(tile[warp], acc[m], 16, wm::mem_row_major);
        __syncwarp();
        const int n = min(16, count - 16 * m);
        for (int i = threadIdx.x & 31; i < n * columns; i += 32) {
            const int r = i / columns;
            const int c = i % columns;
            const int slot = routes[m * 16 + r];
            if constexpr (gate_up) {
                const float* pair = tile[warp] + r * 16 + 2 * c;
                const float gate = expert_result<fp4>(pair[0], w, row_amax, slot / top, expert);
                const float val = expert_result<fp4>(pair[1], w, row_amax, slot / top, expert);
#ifdef TF_FFN_PARITY
                if (!fp4 && down) {
                    const int raw = slot * width + c0 + warp * 16 + 2 * c;
                    down[raw] = gate;
                    down[raw + 1] = val;
                }
#endif
                up[slot * mid + c0 / 2 + warp * 8 + c] = swiglu(gate, val, weights[slot]);
            } else {
                const int output = slot * width + c0 + warp * 16 + c;
                const float result = expert_result<fp4>(tile[warp][i], w, row_amax, slot, expert);
                // expert_result already rounds to BF16, including the FP4 outer scale.
                if constexpr (packed && TF_OPT_PREFILL_BF16_DOWN)
                    reinterpret_cast<Bf*>(down)[output] = bf(result);
                else
                    down[output] = result;
            }
        }
        if constexpr (packed) __syncwarp();
    }
}

template<bool bf16_down = false>
__global__ void combine(const float* routed, Bf* out) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float y = 0.0f;
    for (int i = 0; i < top; ++i) {
        const int slot = r * top + i;
        if constexpr (bf16_down)
            y += value(reinterpret_cast<const Bf*>(routed)[slot * width + c]);
        else
            y += routed[slot * width + c];
    }
    out[r * width + c] = bf(y);
}

// One warp per speculative row, eight warps sharing its short convolution history.
__global__ void verify_fold_residual(const float* routed,const Bf* tap,const Bf* state,Bf* saved,float* residual,int rows){
    __shared__ float recent[8][32];
    const int row=threadIdx.x/32, lane=threadIdx.x%32, col=blockIdx.x*32+lane;
    if(row<rows){
        float sum=0.f;
        for(int e=0;e<top;++e)sum+=routed[(row*top+e)*width+col];
        const Bf raw=bf(sum);
        recent[row][lane]=value(raw);
        saved[row*width+col]=raw;
    }
    __syncthreads();
    if(row>=rows)return;
    const float current=recent[row][lane];
    float sum=current;
    sum+=current*value(tap[col*4+3]);
    #pragma unroll
    for(int d=1;d<=3;++d){
        const int prior=row-d;
        const float history=prior<0 ? value(state[(3+prior)*width+col]) : recent[prior][lane];
        sum+=history*value(tap[col*4+3-d]);
    }
    residual[row*width+col]+=value(bf(sum*0.4472135954999579f));
}
struct Pick { float score; int token; int invalid; };
__global__ void pick(const float* logits, Pick* result, int stride = 0) {
    __shared__ Pick picks[256];
    logits += size_t(blockIdx.x) * stride;
    const int t = threadIdx.x;
    Pick best{-INFINITY, 0, 0};
    for (int i = t; i < vocab; i += blockDim.x) {
        const float score = logits[i];
        best.invalid |= !isfinite(score);
        if (score > best.score) {
            best.score = score;
            best.token = i;
        }
    }
    picks[t] = best;
    __syncthreads();
    for (int d = blockDim.x / 2; d > 0; d /= 2) {
        if (t < d) {
            const Pick other = picks[t + d];
            const int invalid = picks[t].invalid | other.invalid;
            if (other.score > picks[t].score || (other.score == picks[t].score && other.token < picks[t].token))
                picks[t] = other;
            picks[t].invalid = invalid;
        }
        __syncthreads();
    }
    if (t == 0) result[blockIdx.x] = picks[0];
}

} // namespace tf_inkling_mini
