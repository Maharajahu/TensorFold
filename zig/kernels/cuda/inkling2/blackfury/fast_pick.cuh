#pragma once

namespace tf_inkling_mini {

constexpr int fast_pick_tile_tokens = 2048;
constexpr int fast_pick_tile_count = (vocab + fast_pick_tile_tokens - 1) / fast_pick_tile_tokens;

__device__ __forceinline__ void merge_fast_pick(Pick& best, Pick other) {
    const int invalid = best.invalid | other.invalid;
    if (other.score > best.score || (other.score == best.score && other.token < best.token))
        best = other;
    best.invalid = invalid;
}

__device__ __forceinline__ Pick warp_fast_pick(Pick best) {
    constexpr unsigned mask = 0xffffffffu;
    for (int step = 16; step; step /= 2) {
        const Pick other{
            __shfl_down_sync(mask, best.score, step),
            __shfl_down_sync(mask, best.token, step),
            __shfl_down_sync(mask, best.invalid, step)
        };
        merge_fast_pick(best, other);
    }
    return best;
}

template<int threads>
__device__ __forceinline__ void block_fast_pick(Pick best, Pick* out) {
    constexpr int warps = threads / 32;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    __shared__ Pick partial[warps];
    best = warp_fast_pick(best);
    if (lane == 0) partial[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = warp_fast_pick(lane < warps ? partial[lane] : Pick{-INFINITY, 0, 0});
        if (lane == 0) *out = best;
    }
}

template<bool draft_fold>
__global__ void fast_pick_tiles(const float* logits, int stride, const Bf* base, const Bf* bias, Pick* scratch) {
    constexpr int threads = 256;
    const int begin = blockIdx.x * fast_pick_tile_tokens;
    const int row = blockIdx.y;
    logits += size_t(row) * stride;
    Pick best{-INFINITY, 0, 0};
    for (int i = begin + threadIdx.x; i < begin + fast_pick_tile_tokens && i < vocab; i += threads) {
        float score = logits[i];
        if constexpr (draft_fold) {
            const float adjusted = value(bf(value(base[i]) + value(bf(score + value(bias[i])))));
            score = value(bf(30.0f * tanhf(adjusted / 30.0f)));
        }
        best.invalid |= !isfinite(score);
        if (score > best.score) {
            best.score = score;
            best.token = i;
        }
    }
    block_fast_pick<threads>(best, scratch + row * fast_pick_tile_count + blockIdx.x);
}

__global__ void fast_pick_merge(const Pick* scratch, Pick* output) {
    constexpr int threads = 128;
    static_assert(fast_pick_tile_count <= threads);
    const int row = blockIdx.x;
    const int tile = threadIdx.x;
    const Pick best = tile < fast_pick_tile_count ? scratch[row * fast_pick_tile_count + tile] : Pick{-INFINITY, 0, 0};
    block_fast_pick<threads>(best, output + row);
}

} // namespace tf_inkling_mini
