// Inkling's activation formats are specified in the checkpoint's hf_quant_config.json.
// Store exact code * block scale products in BF16 for the native vector and WMMA paths.
// The separate NVFP4 row scale is applied after the BF16 accumulator boundary.
__device__ __forceinline__ float2 rounded_fp4_pair(float x, float y, float scale, float inverse) {
    const float2 codes = static_cast<float2>(__nv_fp4x2_e2m1(make_float2(x * inverse, y * inverse)));
    return make_float2(codes.x * scale, codes.y * scale);
}

__device__ __forceinline__ float block_error(float2 q, float2 x, float outer) {
    float sum = fabsf(__fsub_rn(__fmul_rn(q.x, outer), x.x)) + fabsf(__fsub_rn(__fmul_rn(q.y, outer), x.y));
    for (int step = 1; step < 8; step *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, step);
    return sum;
}

template<bool fp4, int columns, bool have_local_max = false, bool emit_codes = false, bool write_bf16 = true, bool tiled_sf = false>
__device__ __forceinline__ void quantize_expert_row(const Bf* src, Bf* dst, float* maximum, float local_max = 0.0f,
                                                   u8* compact = nullptr, u8* scales = nullptr, int packed_row = 0) {
    constexpr int threads = 128;
    constexpr int stride = 2 * threads;
    const int t = threadIdx.x;
    float encoder = 1.0f, decoder = 1.0f, outer = 1.0f;
    if constexpr (fp4) {
        __shared__ float warp_max[threads / 32];
        __shared__ float row_max;
        float a = local_max;
        if constexpr (!have_local_max) {
            for (int c = 2 * t; c < columns; c += stride) {
                const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + c));
                a = fmaxf(a, fmaxf(fabsf(x.x), fabsf(x.y)));
            }
        }
        for (int d = 16; d; d /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, d));
        if ((t & 31) == 0) warp_max[t / 32] = a;
        __syncthreads();
        if (t == 0) {
            row_max = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
            *maximum = row_max;
        }
        __syncthreads();
        encoder = fminf(__fdiv_rn(1536.0f, row_max), 0x1.fffffep127f);
        decoder = __frcp_rn(encoder);
        outer = __fmul_rn(row_max, 1.0f / 1536.0f);
    }
    // All supported widths have complete warps of pairs, including the final iteration.
    static_assert(columns % 64 == 0);
    for (int c = 2 * t; c < columns; c += stride) {
        const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + c));
        float a = fmaxf(fabsf(x.x), fabsf(x.y));
        for (int d = 1; d < (fp4 ? 8 : 16); d *= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, d));
        float2 q;
        if constexpr (fp4) {
            const float s6 = float(__nv_fp8_e4m3(fminf(a * (encoder * (1.0f / 6.0f)), 448.0f)));
            const float s4 = float(__nv_fp8_e4m3(fminf(a * (encoder * 0.25f), 448.0f)));
            const float2 q6 = rounded_fp4_pair(x.x, x.y, s6, fminf(__frcp_rn(s6 * decoder), 0x1.fffffep127f));
            const float2 q4 = rounded_fp4_pair(x.x, x.y, s4, fminf(__frcp_rn(s4 * decoder), 0x1.fffffep127f));
            const float e4 = block_error(q4, x, outer), e6 = block_error(q6, x, outer);
            q = e4 < e6 ? q4 : q6;
            if constexpr (emit_codes) {
                const float s = e4 < e6 ? s4 : s6;
                const float inv = fminf(__frcp_rn(s * decoder), 0x1.fffffep127f);
                compact[c/2] = __nv_fp4x2_e2m1(make_float2(x.x*inv,x.y*inv)).__x;
                if ((c & 15)==0){
                    int index=c/16;
                    if constexpr(tiled_sf) index=((((packed_row/128)*(columns/64)+index/4)*32+packed_row%32)*4+(packed_row%128)/32)*4+index%4;
                    scales[index]=__nv_fp8_e4m3(s).__x;
                }
            }
        } else {
            const float raw = a * (1.0f / 448.0f);
            const unsigned e = raw <= 0x1p-127f ? 0u : min((__float_as_uint(raw) + 0x7fffffu) >> 23, 254u);
            const float scale = e ? __uint_as_float(e << 23) : 0x1p-127f;
            const float inv = e ? __frcp_rn(scale) : 0x1p127f;
            const __nv_fp8_e4m3 lo(x.x*inv),hi(x.y*inv);
            q=make_float2(float(lo)*scale,float(hi)*scale);
            if constexpr(emit_codes){
                *reinterpret_cast<uint16_t*>(compact+c)=uint16_t(lo.__x)|(uint16_t(hi.__x)<<8);
                if((c&31)==0)scales[c/32]=u8(e);
            }
        }
        if constexpr(write_bf16) *reinterpret_cast<__nv_bfloat162*>(dst + c) = __floats2bfloat162_rn(q.x, q.y);
    }
}

template<bool fp4, int columns>
__global__ void quantize_expert_rows(const Bf* src, Bf* dst, float* maxima) {
    const int r = blockIdx.x;
    quantize_expert_row<fp4, columns>(src + size_t(r) * columns, dst + size_t(r) * columns,
                                     fp4 ? maxima + r : nullptr);
}

template<int k=width>
__global__ void quantize_w13_input(Bf* input, float* maxima, u8* codes, u8* scales) {
    const int row=blockIdx.x;
    Bf* x=input+size_t(row)*k;
    quantize_expert_row<true,k,false,true>(x,x,maxima+row,0.f,codes+size_t(row)*(k/2),scales+size_t(row)*(k/16));
}

template<int columns,bool reference>
__global__ void pack_mx8_input(Bf* input,u8* codes,u8* scales){
    const size_t offset=size_t(blockIdx.x)*columns;
    quantize_expert_row<false,columns,false,true,reference>(input+offset,input+offset,nullptr,0.f,codes+offset,scales+offset/32);
}
