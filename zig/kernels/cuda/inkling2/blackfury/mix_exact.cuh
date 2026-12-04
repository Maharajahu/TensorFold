#pragma once

namespace tf_inkling_mini {

constexpr int mix_threads = 256;
constexpr int mix_warps = mix_threads / 32;
static_assert(width % mix_threads == 0);

struct MixExactScratch {
    float2 partial[max_blocks][mix_warps];
    float norm[max_blocks];
    float logit[max_blocks];
    float coefficients[max_blocks];
    float rms_partial[mix_warps];
};

// Preserve the 256 original accumulators and both XOR reduction trees for
// every source. A physical group owns a complete set of logical accumulators.
template<int groups>
__device__ __forceinline__ void mix_exact_coefficients(
    Streams streams, const float* query, int offset, MixExactScratch& scratch) {
    static_assert(groups == 1 || groups == 2 || groups == 4);
    const int logical_thread = threadIdx.x % mix_threads;
    const int group = threadIdx.x / mix_threads;
    const int lane = threadIdx.x % 32;
    for (int i = group; i < streams.count; i += groups) {
        const float* x = streams.rows[i] + offset;
        float dot = 0.0f;
        float sq = 0.0f;
        #pragma unroll
        for (int c = logical_thread; c < width; c += mix_threads) {
            const float v = x[c];
            dot += v * query[c];
            sq += v * v;
        }
        sq = warp_sum(sq);
        dot = warp_sum(dot);
        if (lane == 0)
            scratch.partial[i][logical_thread / 32] = make_float2(sq, dot);
    }
    __syncthreads();

    const int warp = threadIdx.x / 32;
    if (warp < streams.count) {
        const float2 v = lane < mix_warps ? scratch.partial[warp][lane] : make_float2(0.0f, 0.0f);
        const float sum = warp_sum(v.x), score = warp_sum(v.y);
        if (lane == 0) {
            scratch.norm[warp] = rsqrtf(sum / width + 1e-6f);
            scratch.logit[warp] = score * scratch.norm[warp] * (1.0f / 48.0f);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float best = scratch.logit[0];
        for (int i = 1; i < streams.count; ++i) best = fmaxf(best, scratch.logit[i]);
        float total = 0.0f;
        for (int i = 0; i < streams.count; ++i)
            total += (scratch.coefficients[i] = expf(scratch.logit[i] - best));
        for (int i = 0; i < streams.count; ++i)
            scratch.coefficients[i] *= scratch.norm[i] / total;
    }
    __syncthreads();
}

__device__ __forceinline__ float mix_exact_value(Streams streams, const float* coefficients, int column) {
    float result = 0.0f;
    for (int i = 0; i < streams.count; ++i) result += coefficients[i] * streams.rows[i][column];
    return result;
}

template<int groups>
__global__ void mix_exact(Streams streams, const float* query, float* out) {
    __shared__ MixExactScratch scratch;
    const int offset = blockIdx.x * width;
    mix_exact_coefficients<groups>(streams, query, offset, scratch);
    for (int c = threadIdx.x; c < width; c += mix_threads * groups)
        out[offset + c] = mix_exact_value(streams, scratch.coefficients, offset + c);
}

template<int groups>
__global__ void mix_rms_exact(Streams streams, const float* query, const Bf* gamma, Bf* out, int stride) {
    __shared__ MixExactScratch scratch;
    const int offset = blockIdx.x * width;
    mix_exact_coefficients<groups>(streams, query, offset, scratch);

    // Only the first 256 threads own the original RMS accumulators.
    float values[width / mix_threads];
    if (threadIdx.x < mix_threads) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < width / mix_threads; ++i) {
            const int c = threadIdx.x + i * mix_threads;
            const float v = mix_exact_value(streams, scratch.coefficients, offset + c);
            values[i] = v;
            sum += v * v;
        }
        sum = warp_sum(sum);
        if ((threadIdx.x & 31) == 0) scratch.rms_partial[threadIdx.x / 32] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float sum = threadIdx.x < mix_warps ? scratch.rms_partial[threadIdx.x] : 0.0f;
        sum = warp_sum(sum);
        if (threadIdx.x == 0) scratch.rms_partial[0] = sum;
    }
    __syncthreads();
    if (threadIdx.x >= mix_threads) return;
    const float scale = rsqrtf(scratch.rms_partial[0] / width + 1e-6f);
    out += blockIdx.x * stride;
    #pragma unroll
    for (int i = 0; i < width / mix_threads; ++i) {
        const int c = threadIdx.x + i * mix_threads;
        out[c] = bf(values[i] * scale * (gamma ? value(gamma[c]) : 1.0f));
    }
}

} // namespace tf_inkling_mini
