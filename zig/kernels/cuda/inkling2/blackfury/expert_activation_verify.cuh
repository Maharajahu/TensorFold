#pragma once

namespace tf_inkling_mini {

template<bool fp4>
__global__ void activate_quantize_verify(const float* x, const float* weights, Bf* output, float* maxima) {
    constexpr int threads = 128;
    const int r = blockIdx.x;
    const float* row = x + size_t(r) * width;
    const float weight = weights[r];
    __shared__ __align__(4) Bf rounded[mid];
    float local_max = 0.0f;
    for (int c = 2 * threadIdx.x; c < mid; c += 2 * threads) {
        const float4 pair = *reinterpret_cast<const float4*>(row + 2 * c);
        const Bf lo = swiglu(pair.x, pair.y, weight);
        const Bf hi = swiglu(pair.z, pair.w, weight);
        rounded[c] = lo;
        rounded[c + 1] = hi;
        if constexpr (fp4) local_max = fmaxf(local_max, fmaxf(fabsf(value(lo)), fabsf(value(hi))));
    }
    // The row quantizer reads the same pair indices from each thread that wrote them.
    quantize_expert_row<fp4, mid, true>(rounded, output + size_t(r) * mid, fp4 ? maxima + r : nullptr, local_max);
}

} // namespace tf_inkling_mini
