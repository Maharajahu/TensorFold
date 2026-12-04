#pragma once
#include <mma.h>

namespace tf_inkling_mini {
namespace control_fusion {
constexpr int span = 32;

// The reference calls GemmEx(T,N), multiplying transposed weights by input.
// Each warp evaluates 16 weight rows and 16 input rows, in K=16 steps.
template<bool inspect = false>
__global__ void project_apply(const Bf* hidden, const Bf* gain, const Bf* forget, const float* x,
                              const float* message, float* out, float* projected_gain = nullptr,
                              float* projected_forget = nullptr) {
    namespace wm = nvcuda::wmma;
    static_assert(rank == 64 && width % span == 0);
    __shared__ __align__(32) Bf staged[3][span * rank];
    __shared__ __align__(32) float values[4][2][16 * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c0 = blockIdx.x * span, r0 = blockIdx.y * span;
    for (int i = tid; i < span * rank / 8; i += blockDim.x) {
        const int at = i * 8;
        *reinterpret_cast<uint4*>(staged[0] + at) = *reinterpret_cast<const uint4*>(hidden + r0 * rank + at);
        *reinterpret_cast<uint4*>(staged[1] + at) = *reinterpret_cast<const uint4*>(gain + c0 * rank + at);
        *reinterpret_cast<uint4*>(staged[2] + at) = *reinterpret_cast<const uint4*>(forget + c0 * rank + at);
    }
    __syncthreads();

    const int r = (warp >> 1) * 16, c = (warp & 1) * 16;
    wm::fragment<wm::accumulator,16,16,16,float> g, f;
    wm::fill_fragment(g, 0.0f);
    wm::fill_fragment(f, 0.0f);
    #pragma unroll
    for (int k = 0; k < rank; k += 16) {
        wm::fragment<wm::matrix_a,16,16,16,Bf,wm::row_major> gw, fw;
        wm::fragment<wm::matrix_b,16,16,16,Bf,wm::col_major> input;
        wm::load_matrix_sync(gw, staged[1] + c * rank + k, rank);
        wm::load_matrix_sync(fw, staged[2] + c * rank + k, rank);
        wm::load_matrix_sync(input, staged[0] + r * rank + k, rank);
        wm::mma_sync(g, gw, input, g);
        wm::mma_sync(f, fw, input, f);
    }
    wm::store_matrix_sync(values[warp][0], g, 16, wm::mem_col_major);
    wm::store_matrix_sync(values[warp][1], f, 16, wm::mem_col_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        const int idx = (r0 + r + i / 16) * width + c0 + c + i % 16;
        const float gp = values[warp][0][i], fp = values[warp][1][i];
        if constexpr (inspect) {
            projected_gain[idx] = gp;
            projected_forget[idx] = fp;
        }
        // Legacy apply_controller rounds the message term, then fuses the residual term.
        const float message_term = __fmul_rn(tanhf(gp), message[idx]);
        const float residual_scale = __fsub_rn(1.0f, tanhf(fp));
        out[idx] = __fmaf_rn(residual_scale, x[idx], message_term);
    }
}

__global__ void compare(const float* baseline, const float* candidate, unsigned* result, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const unsigned expected = __float_as_uint(baseline[i]), actual = __float_as_uint(candidate[i]);
        if (expected != actual) {
            const unsigned previous = atomicAdd(result, 1);
            if (!previous) { result[1] = i; result[2] = expected; result[3] = actual; }
        }
    }
}
}
}
