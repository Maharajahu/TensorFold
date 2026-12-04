#pragma once

namespace inkling_kv {

// Store the raw BF16 widening of each E4M3 code. Attention still applies the
// original per-row scales at the original QK and probability boundaries.
__global__ void mirror_codes(Fp8 cache, uint16_t* keys, uint16_t* values, int rows,
                             int heads, int ring, const int* positions) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows * heads * 16) return;
    const int vector = i % 16, head = (i / 16) % heads, token = i / (16 * heads);
    const size_t begin = (size_t(head) * ring + positions[token] % ring) * 128 + vector * 8;
    *reinterpret_cast<uint4*>(keys + begin) = load8(cache.k, begin);
    *reinterpret_cast<uint4*>(values + begin) = load8(cache.v, begin);
}

// Prefix of each head is contiguous. K and V use independent CTAs.
__global__ void mirror_prefix(Fp8 cache, uint16_t* keys, uint16_t* values, int used, int ring) {
    const int vector = blockIdx.x * blockDim.x + threadIdx.x;
    if (vector >= used * 16) return;
    const size_t at = size_t(blockIdx.y) * ring * 128 + vector * 8;
    const bool key = blockIdx.z == 0;
    *reinterpret_cast<uint4*>((key ? keys : values) + at) = load8(key ? cache.k : cache.v, at);
}

} // namespace inkling_kv
