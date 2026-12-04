// Keep expert codes and block scales in the checkpoint's layouts.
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

#include "expert_ops.cuh"
} // namespace tf_inkling_mini
