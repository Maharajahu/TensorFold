
#pragma once

// Symmetric per-row quantization. Keep any invalid row visible to the picker's finite check.
template<int cols>
__global__ void draft_quantize_int8(const Bf* src, int8_t* dst, float* scales) {
    constexpr int warp_count = 4;
    const int row = blockIdx.x, lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const size_t offset = size_t(row) * cols;
    __shared__ float maxima[warp_count];
    __shared__ int invalids[warp_count];
    __shared__ float maximum;
    float a = 0.0f;
    bool invalid = false;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float x = value(src[offset + i]);
        a = fmaxf(a, fabsf(x));
        invalid |= !isfinite(x);
    }
    const unsigned bad = __ballot_sync(0xffffffff, invalid);
    for (int step = 16; step > 0; step /= 2)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, step));
    if (lane == 0) {
        maxima[warp] = a;
        invalids[warp] = bad != 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float max_abs = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
        const bool bad_row = invalids[0] || invalids[1] || invalids[2] || invalids[3];
        maximum = bad_row ? 0.0f : max_abs;
        scales[row] = bad_row ? __int_as_float(0x7fc00000) : max_abs / 127.0f;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        int q = 0;
        if (maximum > 0.0f) q = __float2int_rn((value(src[offset + i]) / maximum) * 127.0f);
        dst[offset + i] = static_cast<int8_t>(q);
    }
}

__global__ void draft_dequantize_base(const int* dots, const float* weights, const float* inputs, Bf* output) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (token >= padded_vocab) return;
    const size_t i = size_t(row) * padded_vocab + token;
    output[i] = bf(float(dots[i]) * (weights[token] * inputs[row]));
}

__global__ void draft_fold_int8(const int8_t* weight, const int8_t* latent,
                               const float* weights, const float* scale, float* scores) {
    constexpr int words = draft_rank / 4;
    const int token = blockIdx.x * 8 + int(threadIdx.x) / 32;
    if (token >= vocab) return;
    const auto* w = reinterpret_cast<const int*>(weight + size_t(token) * draft_rank);
    const auto* x = reinterpret_cast<const int*>(latent);
    const int lane = threadIdx.x & 31;
    int dot = 0;
    for (int i = lane; i < words; i += 32) dot = __dp4a(w[i], x[i], dot);
    for (int step = 16; step > 0; step /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, step);
    if (lane == 0) scores[token] = float(dot) * (weights[token] * scale[0]);
}


template<class Out>
__global__ void draft_dequantize_ffn(const int* dots, const float* weights, const float* inputs,
                                     Out* output, int columns) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= columns) return;
    const size_t i = size_t(row) * columns + col;
    const float restored = float(dots[i]) * (weights[col] * inputs[row]);
    if constexpr (std::is_same_v<Out, Bf>) output[i] = bf(restored);
    else output[i] = restored;
}
