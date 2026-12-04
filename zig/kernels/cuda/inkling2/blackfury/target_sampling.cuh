// Request-keyed categorical sampling of the target's valid, softcapped FP32 logits.
// Position is the absolute predicted token index, independent of speculative width.
#pragma once
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
namespace tf_inkling_mini {
struct SamplingRule {
    uint64_t seed = 0;
    double temperature = 0;
    uint32_t top_k = 0;
    double top_p = 1, min_p = 0;
};
struct SampleWinner { double score; int token, invalid; };
struct BestSample {
    __device__ SampleWinner operator()(SampleWinner a, SampleWinner b) const {
        const int invalid = a.invalid | b.invalid;
        if (b.score > a.score || (b.score == a.score && b.token < a.token)) a = b;
        a.invalid = invalid;
        return a;
    }
};
constexpr int sample_tile = 1024;
constexpr int sample_tiles = (vocab + sample_tile - 1) / sample_tile;
__device__ __forceinline__ uint64_t sample_mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__device__ __forceinline__ float capped_logit(float x) { return 30.f * tanhf(x / 30.f); }

template<bool filtered>
__global__ void sample_target_tiles(const float* logits, int stride, const int* sorted_ids,
        const double* mass, int count, SamplingRule rule, int position, SampleWinner* out) {
    using Reduce = cub::BlockReduce<SampleWinner,256>;
    __shared__ typename Reduce::TempStorage tmp;
    SampleWinner best{-INFINITY, INT_MAX, 0};
    const uint64_t base = sample_mix(sample_mix(rule.seed + 0x9e3779b97f4a7c15ULL)
                                   ^ (uint64_t(position + blockIdx.y) * 0xd1b54a32d192ed03ULL));
    const float* row = logits + size_t(blockIdx.y) * stride;
    for (int j = threadIdx.x; j < sample_tile; j += blockDim.x) {
        const int i = blockIdx.x * sample_tile + j;
        if (i >= count) break;
        int token = i;
        float l;
        if constexpr (filtered) {
            token = sorted_ids[i];
            l = row[i];
            if (i && ((rule.top_p < 1 && mass[i-1] >= rule.top_p * mass[count-1]) ||
                      (rule.min_p > 0 && double(l) - row[0] < rule.temperature * log(rule.min_p)))) continue;
        } else {
            const float raw = row[i];
            best.invalid |= !isfinite(raw);
            l = capped_logit(raw);
        }
        // Uniform strictly inside (0,1). The exponential race is categorical softmax.
        const double u = (double(sample_mix(base ^ uint64_t(token)) >> 12) + 0.5) * 0x1p-52;
        const double score = double(l) - rule.temperature * log(-log(u));
        best = BestSample{}(best, SampleWinner{score,token,0});
    }
    const auto v = Reduce(tmp).Reduce(best, BestSample{});
    if (!threadIdx.x) out[blockIdx.y*gridDim.x + blockIdx.x] = v;
}
__global__ void finish_sample(const SampleWinner* parts, int n, Pick* out) {
    using Reduce = cub::BlockReduce<SampleWinner,256>;
    __shared__ typename Reduce::TempStorage tmp;
    const auto v = Reduce(tmp).Reduce(threadIdx.x < n ? parts[blockIdx.x*n+threadIdx.x]
        : SampleWinner{-INFINITY,INT_MAX,0}, BestSample{});
    if (!threadIdx.x) {
        // Preserve the raw-target finiteness check from the readout, including filtered rows.
        out[blockIdx.x] = {float(v.score),v.token,v.invalid | out[blockIdx.x].invalid};
    }
}
__global__ void prepare_sample_sort(const float* raw, float* capped, int* ids, int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) { capped[i]=capped_logit(raw[i]); ids[i]=i; }
}
__global__ void prepare_sample_mass(const float* sorted, double* mass, int n, double t) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) mass[i]=exp((double(sorted[i])-sorted[0])/t);
}
} // namespace tf_inkling_mini
