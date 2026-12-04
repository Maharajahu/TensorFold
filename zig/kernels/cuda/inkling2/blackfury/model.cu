#include <map>
#include <unordered_map>
#include <array>
#include "day_history.hpp"
// The Zig host admits requests and maps weights; this module owns the GPU state and stream.
#include "ops.cuh"
#include "day_layout.cuh"
#include "day_router.cuh"
#include "target_sampling.cuh"
#include "race.cuh"
#ifdef small
#undef small
#endif
#include "control_fusion.cuh"
#if TF_OPT_MIX || TF_OPT_BANK
#include "mix_exact.cuh"
#endif
#if TF_OPT_BANK
#include "bank_exact.cuh"
#include "day_prepare.cuh"
#include "grouped.cuh"
#include "pair_bank.cuh"
#endif
#if TF_OPT_PICK
#include "fast_pick.cuh"
#endif
#ifdef TF_INKLING_VERIFY_TUNING
#include "expert_verify.cuh"
#include "day_prose_front.cuh"
#include "day_wide_groups.cuh"
#include "native_verify_fp4.cuh"
#include "expert_activation_verify.cuh"
#endif
#include "kv_cache.cuh"
#ifdef TF_OPT_KV_MIRROR
#include "mirror_codes.cuh"
#endif
#include "dspark.cuh"
#if TF_OPT_DSP_RNN
#include "dspark_rnn_exact.cuh"
#endif
#include "attention.cuh"
#include "day_ingress.cuh"
#include "day_rel_vec.cuh"
#include "night_kernels.cuh"
#include "night_warps.cuh"
#include "night_recent.cuh"
#include "day_wide_attention.cuh"
#include "night_merge.cuh"
#include "stripes-native.cuh"
#include "rel.cuh"
#include "thin.cuh"
#include "prompt_attention.cuh"
#include "edge.cuh"
template<int warps,bool phased,bool bias,int occ>
__global__ void __launch_bounds__(warps*32,occ) edge_prompt(TF_INK2_PROMPT_ARGS,inkling_kv::Fp8 cache){
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::edgeTile<warps,phased,bias>(q,kc,vc,tab,segs,part_o,part_ml,heads,kv_heads,ring,chunk,c0,chunks,scale,smem,cache);
}

#ifdef TF_INKLING_DFLASH2
#include "inkling_dflash2_kernels.cuh"
#endif
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef TF_INKLING_DETAIL_TRACE
#include <nvtx3/nvToolsExt.h>
#endif

// The slim Windows toolkit omits cuda_profiler_api.h but ships these runtime entry points.
extern "C" cudaError_t CUDARTAPI cudaProfilerStart();
extern "C" cudaError_t CUDARTAPI cudaProfilerStop();

namespace tf_inkling_mini {

static void cuda_check(cudaError_t result, const char* op) {
    if (result != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(result));
}
static void blas_check(cublasStatus_t result, const char* op) {
    if (result != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(op) + ": " + cublasGetStatusString(result));
}

#define CUDA(call) cuda_check((call), #call)
#define BLAS(call) blas_check((call), #call)

enum class Phase {
    setup, attention_input, qkvr, local_attention, global_attention,
    attention_output, router, experts, mlp_output, logits, count
};

struct TraceCapture {
    int prefill = -1, decode = -1;
    bool live = false;
#ifdef TF_INKLING_DETAIL_TRACE
    const char* arm_path = std::getenv("TF_INKLING_DETAIL_ARM");
    bool full = false, finished = false;
    void new_request(int count) {
        if (full) {
            stop();
            full = false;
            finished = true;
        }
        if (!finished && arm_path && count >= 1024) {
            if (FILE* armed = std::fopen(arm_path, "rb")) {
                std::fclose(armed);
                start(0, "full-request");
                full = true;
            }
        }
    }
#endif

    void start(int position, const char* phase) {
        if (live) throw std::logic_error("overlapping Inkling profile ranges");
        std::fprintf(stderr, "INKLING_TRACE %s %d\n", phase, position);
        std::fflush(stderr);
        CUDA(cudaProfilerStart());
        live = true;
    }
    void stop() {
        CUDA(cudaProfilerStop());
        live = false;
    }
};

#ifdef TF_INKLING_DETAIL_TRACE
struct DetailRange {
    bool active;
    DetailRange(bool enabled, const char* name, int position, int width) : active(enabled) {
        if (active) {
            char label[96];
            std::snprintf(label, sizeof(label), "ink/%s/%d/%d", name, position, width);
            nvtxRangePushA(label);
        }
    }
    ~DetailRange() { if (active) nvtxRangePop(); }
};
#define INK_RANGE(label, pos, n) DetailRange detail_range(trace.full, label, pos, n)
#else
#define INK_RANGE(label, pos, n) ((void)0)
#endif

// A one-token sample on the CUDA stream, after eight ordinary decode steps.
struct PhaseProbe {
    static constexpr int capacity = 2 + 9 * visit_count;
    cudaEvent_t events[capacity]{};
    Phase stages[capacity]{};
    int used = 0;
    bool active = false;

    ~PhaseProbe() {
        for (auto e : events) if (e) cudaEventDestroy(e);
    }
    void mark(cudaStream_t stream, Phase phase) {
        if (!active) return;
        if (used >= capacity) throw std::logic_error("Inkling phase probe capacity");
        if (!events[used]) CUDA(cudaEventCreate(&events[used]));
        stages[used] = phase;
        CUDA(cudaEventRecord(events[used++], stream));
    }
    void print(int position) const {
        constexpr const char* names[] = {"setup", "attention_input", "qkvr", "local_attention", "global_attention",
            "attention_output", "router", "experts", "mlp_output", "logits"};
        double ms[int(Phase::count)]{};
        for (int i = 1; i < used; ++i) {
            float elapsed;
            CUDA(cudaEventElapsedTime(&elapsed, events[i - 1], events[i]));
            ms[int(stages[i])] += elapsed;
        }
        std::fprintf(stderr, "INKLING_PHASE %d", position);
        for (int i = 0; i < int(Phase::count); ++i) std::fprintf(stderr, " %s=%.5f", names[i], ms[i]);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
};

struct Queue {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    void init(int device) {
        CUDA(cudaSetDevice(device));
        cudaDeviceProp info{};
        CUDA(cudaGetDeviceProperties(&info, device));
        if (info.major != 12 || info.minor != 0)
            throw std::runtime_error("this BLACKFURY Beta Inkling build requires SM120");
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        BLAS(cublasCreate(&blas));
        BLAS(cublasSetStream(blas, stream));
        CUDA(cudaFuncSetAttribute(tf_ink2_attn_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
        CUDA(cudaFuncSetAttribute(tf_ink2_attn_prompt_fp8, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
        CUDA(cudaFuncSetAttribute(prompt_diagonal<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,98304));
        CUDA(cudaFuncSetAttribute(tf_ink2_attn_prompt_interior, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    }
    ~Queue() {
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }
};

struct ControllerStreams {
    cudaStream_t lane[2]{};
    cudaEvent_t ready{}, finished[2]{};
    cublasHandle_t blas[2]{};
    void init() {
        CUDA(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        for(int i=0;i<2;++i) {
            CUDA(cudaStreamCreateWithFlags(&lane[i],cudaStreamNonBlocking));
            CUDA(cudaEventCreateWithFlags(&finished[i],cudaEventDisableTiming));
            BLAS(cublasCreate(&blas[i]));
            BLAS(cublasSetStream(blas[i],lane[i]));
        }
    }
    ~ControllerStreams() {
        for(int i=0;i<2;++i) {
            if(blas[i]) cublasDestroy(blas[i]);
            if(finished[i]) cudaEventDestroy(finished[i]);
            if(lane[i]) cudaStreamDestroy(lane[i]);
        }
        if(ready) cudaEventDestroy(ready);
    }
};

struct DeviceMemory {
    std::vector<void*> allocation;
    ~DeviceMemory() {
        for (auto i = allocation.rbegin(); i != allocation.rend(); ++i) cudaFree(*i);
    }
    template<class T> T* make(size_t count) {
        void* p = nullptr;
        CUDA(cudaMalloc(&p, sizeof(T) * count));
        try { allocation.push_back(p); } catch (...) { cudaFree(p); throw; }
        return static_cast<T*>(p);
    }
};

// The callback validates names, dimensions and dtype against the native safetensors parser.
enum class Dtype : int { bf16, f32, u8, e4m3, i32 };
using Loader = const void* (*)(void*, const char*, Dtype, const size_t*, int);
struct Checkpoint {
    DeviceMemory& device;
    void* context;
    Loader loader;
    const char* prefix = "model.llm.";

    const void* get(const std::string& name, Dtype dtype, std::initializer_list<size_t> shape) const {
        const std::string key = prefix + name;
        const void* p = loader(context, key.c_str(), dtype, shape.begin(), int(shape.size()));
        if (!p) throw std::runtime_error("missing tensor or invalid layout: " + key);
        return p;
    }
    template<class T> T* load(const std::string& name, Dtype dtype, std::initializer_list<size_t> shape) {
        const void* p = get(name, dtype, shape);
        size_t n = 1;
        for (size_t d : shape) n *= d;
        T* out = device.make<T>(n);
        CUDA(cudaMemcpy(out, p, n * sizeof(T), cudaMemcpyHostToDevice));
        return out;
    }
    Bf* bf16(const std::string& name, std::initializer_list<size_t> shape) {
        return load<Bf>(name, Dtype::bf16, shape);
    }
    void put_bf16(const std::string& name, std::initializer_list<size_t> shape, Bf* out) {
        size_t n = 1;
        for (size_t d : shape) n *= d;
        CUDA(cudaMemcpy(out, get(name, Dtype::bf16, shape), n * sizeof(Bf), cudaMemcpyHostToDevice));
    }
    float* f32(const std::string& name, std::initializer_list<size_t> shape) {
        return load<float>(name, Dtype::f32, shape);
    }
    Packed expert(const std::string& prefix, size_t k, bool fp4) {
        Packed w{};
        w.data = load<u8>(prefix + "_weight", fp4 ? Dtype::u8 : Dtype::e4m3,
            {experts, width, fp4 ? k / 2 : k});
        w.scale = load<u8>(prefix + "_weight_scale", fp4 ? Dtype::e4m3 : Dtype::u8,
            {experts, width, k / (fp4 ? 16 : 32)});
        if (fp4) {
            float amax[experts], den;
            std::memcpy(amax, get(prefix + "_weight_amax", Dtype::f32, {experts}), sizeof(amax));
            std::memcpy(&den, get(prefix + "_weight_outer_scale_denominator", Dtype::f32, {1}), sizeof(den));
            if (!std::isfinite(den) || den <= 0.0f) throw std::runtime_error("invalid NVFP4 denominator: " + prefix);
            for (float a : amax) {
                if (!std::isfinite(a) || a <= 0.0f) throw std::runtime_error("invalid NVFP4 amax: " + prefix);
            }
            float* outer = device.make<float>(experts);
            CUDA(cudaMemcpy(outer, amax, sizeof(amax), cudaMemcpyHostToDevice));
            w.amax = outer;
            w.inverse_denominator = 1.0f / (1536.0f * den);
        }
        return w;
    }
};

#include "bytehinge_embedding.cuh"
#include "bytehinge_loader.cuh"

struct Controller {
    Bf *down, *gain, *forget;
};
struct Layer {
    bool local, fp4;
    Bf *q, *k, *v, *relative, *gate, *sink, *output;
    Bf *q_scale, *rel_scale, *rel_proj;
    Bf *norm[3], *mlp_norm, *router;
    Bf *k_conv, *v_conv, *attn_conv, *mlp_conv, *k_dynamic, *v_dynamic;
    float *router_bias, *attn_query, *mlp_query;
    Controller control[4];
    Packed up, down;
};

__global__ void final_query_segment(ink2p::Seg* out,int start,int count){
    if(!threadIdx.x)*out={0,count,start,0,0};
}
__global__ void rel_segment_grid(ink2::Seg* out,int start,int n,int slice){
    for(int i=threadIdx.x;i*slice<n;i+=blockDim.x)out[i]={0,min(slice,n-i*slice),start+i*slice,0,0};
}
struct Visit {
    bool final_visit=false;
    int ring;
    Bf *k, *v, *conv;
    inkling_kv::Fp8 compressed;
    Bf *wide_k=nullptr,*wide_v=nullptr;
};
constexpr int kv_width = kv_heads * head_dim, q_width = heads * head_dim, rel_width = heads * 16;
constexpr int q_side = 2 * q_width + rel_width + heads, local_qkv = q_side + 2 * kv_width;
constexpr int max_context_tokens = 262144;
constexpr int global_chunk = 16384, global_sub = 1024, local_chunk = 256;
constexpr int conv_elements = 3 * (2 * kv_width + 2 * width);
constexpr int rows_per_decode_split = 64;
constexpr float attention_scale = 0.08838834764831845f;

static uint16_t* words(Bf* x) { return reinterpret_cast<uint16_t*>(x); }
static const uint16_t* words(const Bf* x) { return reinterpret_cast<const uint16_t*>(x); }

// Decode fuses Q, bias, gate and sink; shared-input sliding visits also fuse K and V.
__global__ void unpack_q_side(const Bf* x, int n, Bf* q, Bf* rel, Bf* gate, Bf* sink, Bf* k, Bf* v) {
    const int row = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const Bf item = x[row * n + c];
    if (c < q_width) q[row * q_width + c] = item;
    else if (c < q_width + rel_width) rel[row * rel_width + c - q_width] = item;
    else if (c < q_side - heads) gate[row * q_width + c - q_width - rel_width] = item;
    else if (c < q_side) sink[row * heads + c - (q_side - heads)] = item;
    else if (c < q_side + kv_width) k[row * kv_width + c - q_side] = item;
    else v[row * kv_width + c - q_side - kv_width] = item;
}

#include "dspark_model.cuh"
#ifdef TF_INKLING_DFLASH2
#include "inkling_dflash2.cuh"
#include "target_head_guard.cuh"
#endif

#ifdef TF_INKLING_DFLASH2
constexpr int verify_rows = 16;
#else
constexpr int verify_rows = draft_depth + 1;
#endif
constexpr int projection_rows = verify_rows;
constexpr int conv_cols = conv_elements / 3;

__global__ void keep_conv(Bf* all, const Bf* saved, int kept) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_cols) return;
    const int v = blockIdx.y;
    int site = 0, cols = kv_width;
    // K, V, attention output, MoE output all have three previous inputs.
    if (c >= 2 * kv_width) {
        site = c < 2 * kv_width + width ? 2 * kv_width : 2 * kv_width + width;
        cols = width;
    } else if (c >= kv_width) {
        site = kv_width;
    }
    c -= site;
    Bf* dst = all + v * conv_elements + 3 * site;
    const Bf* src = saved + (v * conv_cols + site) * verify_rows;
    for (int i = 0; i < 3; ++i) {
        const int row = kept - 3 + i;
        dst[i * cols + c] = row < 0 ? dst[(row + 3) * cols + c] : src[row * cols + c];
    }
}

struct DecodeGraphs {
    cudaGraphExec_t exec[max_context_tokens / global_chunk][verify_rows]{};
    bool warmed[verify_rows]{};
    ~DecodeGraphs() {
        for (auto& bucket : exec) for (auto graph : bucket) if (graph) cudaGraphExecDestroy(graph);
    }
};

#include "w13_fp4.cuh"
#include "day_gather.cuh"

#include "dense_plans.cuh"
struct Model {
#include "model_state.cuh"
#include "model_load.cuh"
#include "model_draft_control.cuh"
#include "model_attention.cuh"
#include "model_experts.cuh"
#include "model_forward_layers.cuh"
#include "model_decode.cuh"

};

static void error_text(char* out, size_t cap, const char* reason) {
    if (cap) std::snprintf(out, cap, "%s", reason);
}

} // namespace tf_inkling_mini
extern "C" __declspec(dllexport) int bf_inkling_wide_capacity(){return tf_inkling_mini::verify_rows;}

using tf_inkling_mini::Loader;
using tf_inkling_mini::Model;

extern "C" __declspec(dllexport) Model* tf_inkling_mini_open_v2(int device, int length, int kv8, int chunk, void* context, Loader load,
        const int* visits, char* error, size_t cap) {
    try {
        auto model = std::make_unique<Model>();
        model->init(device, length, kv8 != 0, chunk, context, load, visits);
        return model.release();
    } catch (const std::exception& e) {
        tf_inkling_mini::error_text(error, cap, e.what());
        return nullptr;
    }
}

#include "prompt_checkpoint_api.cuh"

extern "C" __declspec(dllexport) int tf_inkling_mini_forward(Model* model, int start, const uint32_t* tokens,
        int count, uint32_t* next, char* error, size_t cap) {
    try {
        model->forward(start, tokens, count, next);
        if (next && start + count == model->calibration_at) model->calibrate(start + count, *next);
        return 0;
    } catch (const std::exception& e) {
        tf_inkling_mini::error_text(error, cap, e.what());
        return 1;
    }
}

extern "C" __declspec(dllexport) void tf_inkling_mini_set_sampling(Model* model, uint64_t seed,
        double temperature, uint32_t top_k, double top_p, double min_p) {
    std::fprintf(stderr,"INKLING_REQUEST_SAMPLER temperature=%.3f top_k=%u top_p=%.3f min_p=%.3f\n",temperature,top_k,top_p,min_p);
    model->sampling = {seed, temperature, top_k, top_p, min_p};
}

extern "C" __declspec(dllexport) void tf_inkling_mini_close(Model* model) {
    cudaSetDevice(model->device);
    delete model;
}

extern "C" __declspec(dllexport) int tf_inkling_mini_load_draft(Model* model, void* context, Loader loader,
        char* error, size_t cap) {
    try {
        model->load_draft(context, loader);
        return 0;
    } catch (const std::exception& e) {
        tf_inkling_mini::error_text(error, cap, e.what());
        return 1;
    }
}

#ifdef TF_INKLING_DFLASH2
extern "C" __declspec(dllexport) int tf_inkling_mini_load_inkling_dflash2_v1(Model* model, void* donor,
        Loader loader, char* error, size_t cap) {
    using namespace tf_inkling_mini;
    try {
        cuda_check(cudaSetDevice(model->device), "cudaSetDevice");
        if (model->has_draft()) throw std::logic_error("an Inkling drafter is already loaded");
        if (!donor || !loader) throw std::invalid_argument("Inkling DFlash2 requires a BF16 checkpoint loader");
        model->dflash2 = std::make_unique<DFlash2>(*model, donor, loader);
        if(model->head_proof || model->head_enabled)model->head_guard.init(model->mem,*model->dflash2,model->unembed,model->stream());
        model->verify_conv = model->mem.make<Bf>(visit_count * conv_cols * verify_rows);
        model->calibration_at = -1;
        std::fprintf(stderr, "INKLING_DFLASH2_READY layers=5 hidden=2304 taps=5,23,41,48 window=2048 weights=bf16\n");
        return 0;
    } catch (const std::exception& e) {
        error_text(error, cap, e.what());
        return 1;
    }
}
#endif

static int propose_native(Model* model, int position, uint32_t pending,
        int depth, uint32_t* output, int* used, char* error, size_t cap) {
    try {
        tf_inkling_mini::cuda_check(cudaSetDevice(model->device), "cudaSetDevice");
        if (model->trace.decode >= 0 && position >= model->trace.decode && !model->trace.live)
            model->trace.start(position, "decode");
        const auto began = std::chrono::steady_clock::now();
        const int proposed = model->propose(position, pending, depth, output, used != nullptr);
        if (used) *used = proposed;
        if (model->timings) {
            const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            std::fprintf(stderr, "INKLING_DRAFT %d %d %.9f\n", position, proposed, elapsed);
            std::fflush(stderr);
        }
        return 0;
    } catch (const std::exception& e) {
        tf_inkling_mini::error_text(error, cap, e.what());
        return 1;
    }
}

extern "C" __declspec(dllexport) int tf_inkling_mini_propose(Model* model, int position, uint32_t pending,
        int depth, uint32_t* output, char* error, size_t cap) {
    return propose_native(model, position, pending, depth, output, nullptr, error, cap);
}

extern "C" __declspec(dllexport) int tf_inkling_mini_propose_variable(Model* model, int position, uint32_t pending,
        int depth, uint32_t* output, int* used, char* error, size_t cap) {
    return propose_native(model, position, pending, depth, output, used, error, cap);
}

extern "C" __declspec(dllexport) int tf_inkling_mini_verify(Model* model, int start, const uint32_t* tokens,
        int count, uint32_t* sampled, char* error, size_t cap) {
    try {
        model->day_test_wide(start,tokens);
        model->forward(start, tokens, count, sampled, true);
        return 0;
    } catch (const std::exception& e) {
        tf_inkling_mini::error_text(error, cap, e.what());
        return 1;
    }
}

extern "C" __declspec(dllexport) int tf_inkling_mini_keep(Model* model, int count, char* error, size_t cap) {
    try {
        model->keep(count);
        return 0;
    } catch (const std::exception& e) {
        tf_inkling_mini::error_text(error, cap, e.what());
        return 1;
    }
}
