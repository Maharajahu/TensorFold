#pragma once

namespace tf_inkling_mini {

template<int rank>
__global__ void dsp_rnn_pack_exact(const uint16_t* __restrict__ weights,
                                   uint16_t* __restrict__ packed, int weight_stride) {
    constexpr int columns = 2 * rank;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3 * rank * columns)
        packed[i] = weights[static_cast<size_t>(i / columns) * weight_stride + i % columns];
}

// Each warp computes one output using the reference lane-to-column mapping.
template<int rank>
__global__ void __launch_bounds__(128) dsp_rnn_project_exact(
    const float* __restrict__ ctx, const uint16_t* __restrict__ weights,
    const uint16_t* __restrict__ w1, const int* __restrict__ walk, int step,
    const uint16_t* __restrict__ state, float* __restrict__ raw, int weight_stride) {
    static_assert(rank % 32 == 0);
    const int lane = threadIdx.x & 31;
    const int output = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (output >= 3 * rank) return;
    const uint16_t* w = weights + static_cast<size_t>(output) * weight_stride;
    const uint16_t* prev = w1 + static_cast<size_t>(walk[step]) * rank;
    float sum = 0.0f;
    #pragma unroll
    for (int k = lane; k < rank; k += 32)
        sum += ink2d::bf(w[k]) * ink2d::bf(state[k]);
    #pragma unroll
    for (int k = lane; k < rank; k += 32)
        sum += ink2d::bf(w[rank + k]) * ink2d::bf(prev[k]);
    sum = ink2d::warpSum(sum);
    if (lane == 0) raw[output] = sum + ctx[output];
}

template<int rank>
__global__ void __launch_bounds__(256) dsp_rnn_update_exact(
    const float* __restrict__ raw, uint16_t* __restrict__ state, uint16_t* __restrict__ latent) {
    using namespace ink2d;
    const int c = threadIdx.x;
    const float gate = bfr(1.0f / (1.0f + expf(-bfr(raw[c]))));
    const float cand = bfr(tanhf(bfr(raw[rank + c])));
    const float keep = bfr(gate * ink2d::bf(state[c]));
    const float upd = bfr(bfr(1.0f - gate) * cand);
    state[c] = tobf(keep + upd);
    latent[c] = tobf(tanhf(bfr(raw[2 * rank + c])));
}

} // namespace tf_inkling_mini
