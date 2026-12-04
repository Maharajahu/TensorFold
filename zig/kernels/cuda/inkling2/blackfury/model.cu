#include <map>
#include <unordered_map>
#include <array>
#include "day_history.hpp"
// Native BLACKFURY Beta Inkling 2 Mini execution. The Zig lane host owns tokenization,
// admission, checkpoint mapping, and requests. This module owns one CUDA stream and GPU state.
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

// Decode reads the Q, relative bias, gate and sink weights as one projection.
// Sliding visits with a shared input include K and V in the same projection.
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
    PromptProjectionPlans prompt_plans;
#ifdef TF_INKLING_PARITY_LOGITS
    int teacher_prefix = 0;
    std::vector<uint32_t> teacher_ids;
    void load_teacher() {
        teacher_ids.clear();
        const char* path = std::getenv("TF_INKLING_TEACHER_PLAN");
        if (!path) return;
        FILE* f = std::fopen(path, "rb");
        if (!f) return;
        uint32_t header[2]{};
        bool ok = std::fread(header, sizeof(uint32_t), 2, f) == 2 && header[0] > 0 &&
                  header[0] <= uint32_t(length) && header[1] > 0 && header[1] <= uint32_t(length) - header[0];
        if (ok) {
            teacher_prefix = int(header[0]);
            teacher_ids.resize(header[1]);
            ok = std::fread(teacher_ids.data(), sizeof(uint32_t), header[1], f) == header[1];
            for (uint32_t id : teacher_ids) ok = ok && id < vocab;
        }
        std::fclose(f);
        if (!ok) throw std::runtime_error("invalid teacher-forcing plan");
    }
    void trace_teacher(int position, Pick& result) {
        if (position < 0 || position >= int(teacher_ids.size())) return;
        const char* path = std::getenv("TF_INKLING_PARITY_LOGITS");
        if (!path) throw std::runtime_error("missing parity logits path");
        std::vector<float> scores(vocab);
        CUDA(cudaMemcpy(scores.data(), logits, vocab * sizeof(float), cudaMemcpyDeviceToHost));
        FILE* f = std::fopen(path, position == 0 ? "wb" : "ab");
        if (!f) throw std::runtime_error("could not open parity logits file");
        const uint32_t header[2] = {uint32_t(position), uint32_t(result.token)};
        const bool ok = std::fwrite(header, sizeof(uint32_t), 2, f) == 2 &&
                        std::fwrite(scores.data(), sizeof(float), scores.size(), f) == scores.size();
        const int closed = std::fclose(f);
        if (!ok || closed) throw std::runtime_error("could not write parity logits");
        // The diagnostic client supplies the next input. The recorded pick is the model's real argmax.
        result.token = teacher_ids[position];
    }
#endif
    int device, length, batch, rows = 0;
    bool kv8 = false;
    bool timings = false;
    bool trim_final_input=std::getenv("BF_LAST_Q_INPUT") && std::atoi(std::getenv("BF_LAST_Q_INPUT"))==1;
    bool last_queries=false,last_check=false,last_reference=false,last_compact=false;
    ink2p::Seg* final_segment=nullptr;
    float* last_snapshot=nullptr;
    Bf* saved_conv=nullptr;
    bool profile = false;
    int dense_shapes=std::getenv("TF_INKLING_DENSE_SHAPES") ? std::atoi(std::getenv("TF_INKLING_DENSE_SHAPES")) : 0;
    bool dense_proof=dense_shapes && std::getenv("TF_INKLING_DENSE_SHAPES_PROOF");
    Bf* dense_copy=nullptr;unsigned* dense_stats=nullptr;
    bool fold_verify=std::getenv("TF_INKLING_VERIFY_FOLD")!=nullptr;
    bool fold_proof=fold_verify && std::getenv("TF_INKLING_VERIFY_FOLD_PROOF");
    float* fold_reference=nullptr; Bf* fold_saved=nullptr; unsigned* fold_stats=nullptr;
    bool graph_decode = false;
    bool fixed_projection = false, fixed_projection_now = false;
    bool fuse_projection = false, fuse_projection_now = false;
    bool prefill_control_fuse = false, prefill_control_check = false;
    float* prefill_control_test = nullptr;
    unsigned* prefill_control_result = nullptr;
    bool packed_prefill = false;
    unsigned route_cache_mask = 0, route_cache_seen = 0;
    w13::Gemm native_up, native_down;
    bool stage_times=false, comparison_checked=false, link_ffn=false, live_grid=false;
    int tiles_big=0, tiles_small=0;
    const bool front_fused=std::getenv("BF_PROSE_FRONT_FUSED") && std::atoi(std::getenv("BF_PROSE_FRONT_FUSED"))==1;
    const bool front_trace=std::getenv("BF_FRONT_TRACE")!=nullptr;
    unsigned front_logged=0;
    const bool day_decode_router=std::getenv("BF_DAY_ROUTER") && std::atoi(std::getenv("BF_DAY_ROUTER"))==1;
    const bool day_gather=std::getenv("BF_DAY_GATHER") && std::atoi(std::getenv("BF_DAY_GATHER"))==1;
    const bool day_scale=std::getenv("BF_DAY_SCALE") && std::atoi(std::getenv("BF_DAY_SCALE"))==1;
    bool scales_folded=false;
    bool scale_reported[2]{};
    void prepare_scale_layout(bool fold){
        if(!day_scale)return;
        const bool eligible=fold && (route_cache_mask&3)==3 && packed_prefill && live_grid && link_ffn &&
              native_up.handle && native_down.handle && native_up.threshold==1 && native_down.threshold==1 &&
              !check_native_up && !native_up.measure && !native_down.measure && !native_up.check_group && !native_down.check_group &&
              !stage_times && !dense_proof;
        if(eligible==scales_folded)return;
        size_t changed=0;
        for(int i=0;i<20;++i){
            if(!(native_mask&(1u<<i)))continue;
            // Both arrays are private cudaMalloc copies owned by this model. The checkpoint stays immutable.
            auto up=const_cast<u8*>(layers[i].up.scale),dn=const_cast<u8*>(layers[i].down.scale);
            constexpr int tiles=experts*width/128;
            if(eligible){
                day_layout::permute<width,true,256><<<tiles,256,0,stream()>>>(up);
                day_layout::permute<mid,true,256><<<tiles,256,0,stream()>>>(dn);
            }else{
                day_layout::permute<width,false,256><<<tiles,256,0,stream()>>>(up);
                day_layout::permute<mid,false,256><<<tiles,256,0,stream()>>>(dn);
            }
            changed+=size_t(experts)*width*((width+mid)/16);
        }
        CUDA(cudaGetLastError());scales_folded=eligible;
        if(!scale_reported[eligible]){
            scale_reported[eligible]=true;
            std::fprintf(stderr,"BF_SCALE_LAYOUT folded=%d bytes=%zu rows=%d\n",int(eligible),changed,rows);
        }
    }
    bool fuse_residual=false;
    int multi_rows=0;
    bool check_multi=false;
    bool gate_epilogue=std::getenv("TF_INKLING_GATE_EPILOGUE")!=nullptr;
    bool gate_proof=gate_epilogue && std::getenv("TF_INKLING_GATE_EPILOGUE_PROOF");
    Bf* raw_gate_ref=nullptr; float* max_gate_ref=nullptr; unsigned* gate_stats=nullptr;
    float* multi_ref=nullptr;
    unsigned* multi_diff=nullptr;
    bool check_residual=false, inspect_residual=false, injected_residual=false;
    float* residual_reference=nullptr;
    unsigned* residual_differences=nullptr;
    bool compact_combine=false, combine_ready=false, combine_check=false;
    int *combine_index=nullptr;
    float *combine_scales=nullptr;
    Bf *combine_reference=nullptr;
    unsigned *combine_diff=nullptr;
    unsigned native_seen=0, native_mask=0;
    bool check_native_up=false;
    Bf* native_reference=nullptr;
    float* native_max_copy=nullptr;
    unsigned* native_diff=nullptr;
    bool paired_experts = false;
    bool native_verify = false, native_verify_diag = false;
    u8 *verify_fp4_codes = nullptr, *verify_fp4_scales = nullptr;
    Bf* verify_native_acts = nullptr;
    float* verify_native_down = nullptr;
    unsigned* verify_fp4_stats = nullptr;
    bool fused_expert_activation = false;
    const char* verifier_name = "baseline";
#ifdef TF_INKLING_VERIFY_TUNING
    unsigned long long* verify_expert_groups = nullptr;
#endif
    int calibration_at = -1;
    int decode_steps = 0;
    Queue queue;
    ControllerStreams controller_streams;
    DeviceMemory mem;
    PhaseProbe probe;
    TraceCapture trace;
    DecodeGraphs graphs, bounded_graphs;
    bool tuned_edges=std::getenv("BF_PREFILL_EDGE") && std::atoi(std::getenv("BF_PREFILL_EDGE"))==1;
    bool audit_edges=std::getenv("BF_EDGE_EXACT_CHECK")!=nullptr;
    bool tune_race=std::getenv("BF_TARGET_RACE") && std::atoi(std::getenv("BF_TARGET_RACE"))==1;
    bool race_logged=false;
    unsigned edge_logged=0;
    std::unique_ptr<Dspark> dspark;
#ifdef TF_INKLING_DFLASH2
    std::unique_ptr<DFlash2> dflash2;
    bool head_proof=std::getenv("TF_INKLING_HEAD_SCREEN_PROOF")!=nullptr;
    target_head_guard::Buffers head_guard;
    bool head_enabled=std::getenv("TF_INKLING_HEAD_SCREEN")!=nullptr;
    bool head_force_dense=std::getenv("TF_INKLING_HEAD_FORCE_DENSE")!=nullptr;
    SamplingRule sampling;
    SampleWinner* sample_parts = nullptr;
    float *sort_in = nullptr, *sort_out = nullptr;
    int *sort_ids = nullptr, *sorted_ids = nullptr;
    double* sample_mass = nullptr;
    uint8_t* sample_work = nullptr;
    size_t sort_bytes = 0, scan_bytes = 0;

    bool use_bounded_race() const {
        return tune_race && !head_proof && sampling.temperature>0 && sampling.temperature<=1000 &&
               (!sampling.top_k || sampling.top_k>=vocab) && sampling.top_p>=1 && sampling.min_p<=0;
    }
    DecodeGraphs& target_graphs() { return use_bounded_race()?bounded_graphs:graphs; }
    void sample_target(int first_position, int picks) {
        static_assert(sample_tiles <= 256);
        if (!sample_parts) sample_parts = mem.make<SampleWinner>(verify_rows * sample_tiles);
        if (use_bounded_race()){
            constexpr int tiles=(vocab+2047)/2048;
            static_assert(tiles<=sample_tiles);
            bounded_race<128,16,true><<<dim3(tiles,picks),128,0,stream()>>>(logits,padded_vocab,vocab,sampling,first_position,sample_parts);
            finish_race<256><<<picks,256,0,stream()>>>(sample_parts,tiles,chosen);
            if(!race_logged){race_logged=true;std::fprintf(stderr,"BF_TARGET_RACE unfiltered=1 tiles=%d\n",tiles);}
            return;
        }
        const int n = sampling.top_k ? int(std::min<unsigned>(vocab,sampling.top_k)) : vocab;
        if (n == vocab && sampling.top_p >= 1 && sampling.min_p <= 0) {
            sample_target_tiles<false><<<dim3(sample_tiles,picks),256,0,stream()>>>(
                logits,padded_vocab,nullptr,nullptr,n,sampling,first_position,sample_parts);
            finish_sample<<<picks,256,0,stream()>>>(sample_parts,sample_tiles,chosen);
            return;
        }
        if (!sample_work) {
            sort_in=mem.make<float>(vocab); sort_out=mem.make<float>(vocab);
            sort_ids=mem.make<int>(vocab); sorted_ids=mem.make<int>(vocab);
            sample_mass=mem.make<double>(vocab);
            CUDA(cub::DeviceRadixSort::SortPairsDescending(nullptr,sort_bytes,sort_in,sort_out,sort_ids,sorted_ids,vocab,0,32,stream()));
            CUDA(cub::DeviceScan::InclusiveSum(nullptr,scan_bytes,sample_mass,sample_mass,vocab,stream()));
            sample_work=mem.make<uint8_t>(std::max(sort_bytes,scan_bytes));
        }
        const int tiles=(n+sample_tile-1)/sample_tile;
        for(int row=0;row<picks;++row) {
            prepare_sample_sort<<<(vocab+255)/256,256,0,stream()>>>(logits+size_t(row)*padded_vocab,sort_in,sort_ids,vocab);
            CUDA(cub::DeviceRadixSort::SortPairsDescending(sample_work,sort_bytes,sort_in,sort_out,sort_ids,sorted_ids,vocab,0,32,stream()));
            if (sampling.top_p < 1) {
                prepare_sample_mass<<<(n+255)/256,256,0,stream()>>>(sort_out,sample_mass,n,sampling.temperature);
                CUDA(cub::DeviceScan::InclusiveSum(sample_work,scan_bytes,sample_mass,sample_mass,n,stream()));
            }
            sample_target_tiles<true><<<tiles,256,0,stream()>>>(sort_out,vocab,sorted_ids,sample_mass,n,sampling,first_position+row,sample_parts);
            finish_sample<<<1,256,0,stream()>>>(sample_parts,tiles,chosen+row);
        }
    }
    bool live_head() const { return false; } // Sampling requires dense target logits in every replay.
#endif
    bool has_draft() const {
#ifdef TF_INKLING_DFLASH2
        if (dflash2) return true;
#endif
        return dspark != nullptr;
    }
    Bf* verify_conv = nullptr;
    bool verifying = false;
    int staged = 0, staged_start = 0;
    uint32_t staged_ids[verify_rows]{};
    bool use_lookup = false;
    bool assist_enabled = std::getenv("BF_D2_SUFFIX_ASSIST") != nullptr;
    bool input_index_complete=false;
    static constexpr int suffix_size=16, suffix_depth=7;
    struct SuffixHistory { std::array<int,4> ends{}; unsigned count=0; };
    std::unordered_map<uint64_t,SuffixHistory> suffixes;
    int next_suffix=suffix_size-1, assisted=0, considered=0, changed=0;
    int assist_accept=0, assist_verified=0, assist_depth=0, assist_pos=-1;
    uint64_t suffix_hash(const uint32_t* tokens,uint32_t last) const {
        uint64_t key=1469598103934665603ull;
        for(int i=0;i<suffix_size-1;++i) key=(key^tokens[i])*1099511628211ull;
        return (key^last)*1099511628211ull;
    }
    void index_suffixes(){
        const int end=int(committed_ids.size());
        while(next_suffix+suffix_depth<end){
            int i=next_suffix++;
            auto& h=suffixes[suffix_hash(committed_ids.data()+i+1-suffix_size,committed_ids[i])];
            h.ends[h.count++%h.ends.size()]=i;
        }
    }
    int assist(int pos,uint32_t pending,int depth,int used,uint32_t* output){
        ++considered;input_index_complete=true;
        if(depth>suffix_depth || pos<suffix_size-1 || size_t(pos)!=committed_ids.size())return used;
        const auto* prefix=committed_ids.data()+pos+1-suffix_size;
        auto it=suffixes.find(suffix_hash(prefix,pending));
        if(it==suffixes.end())return used;
        const uint32_t* proposed=nullptr;
        const auto& h=it->second;
        for(unsigned i=0;i<std::min<unsigned>(h.count,h.ends.size());++i){
            int e=h.ends[i];
            const auto* start=committed_ids.data()+e+1-suffix_size;
            if(committed_ids[e]!=pending || !std::equal(prefix,prefix+suffix_size-1,start))continue;
            const auto* next=committed_ids.data()+e+1;
            if(proposed && !std::equal(next,next+depth,proposed))return used;
            proposed=next;
        }
        if(!proposed || output[0]!=proposed[0])return used;
        ++assisted;
        if(used==depth && std::equal(proposed,proposed+depth,output))return used;
        ++changed;assist_pos=pos;assist_depth=depth;
        std::copy_n(proposed,depth,output);
#ifdef TF_INKLING_DFLASH2
        dflash2->last_position=-1;
#endif
        return depth;
    }
    std::vector<uint32_t> committed_ids;
    inkling_history::Index continuation;
    const bool wide_chain=std::getenv("BF_WIDE_CHAIN") && std::string(std::getenv("BF_WIDE_CHAIN"))=="1";
    int wide_attempt=0,wide_proposed=0,wide_accepted=0;
    int wide_last_position=-1;

    int lookup_requests = 0, lookup_hits = 0;
    void record_ids(int start, const uint32_t* ids, int count) {
#ifdef TF_INKLING_DFLASH2
        if(dflash2) dflash2->note_prompt(ids,count);
#endif
        if (!use_lookup && !assist_enabled && !wide_chain) return;
        if (start == 0) {
            if (lookup_requests) std::fprintf(stderr, "INKLING_LOOKUP hits=%d rounds=%d\n", lookup_hits, lookup_requests);
            lookup_hits = lookup_requests = 0;
            committed_ids.clear();
            if(wide_chain){continuation.reset();wide_attempt=wide_proposed=wide_accepted=0;wide_last_position=-1;}
            if(assist_enabled){input_index_complete=false;suffixes.clear();next_suffix=suffix_size-1;assisted=considered=changed=assist_accept=assist_verified=0;assist_pos=-1;}
        }
        if (size_t(start) != committed_ids.size()) throw std::logic_error("Inkling lookup commit position mismatch");
        committed_ids.insert(committed_ids.end(), ids, ids + count);
        if(assist_enabled && !input_index_complete)index_suffixes();
        if(wide_chain)continuation.update(committed_ids);
    }
    bool lookup(int position, uint32_t pending, int depth, uint32_t* out) {
        if (!use_lookup) return false;
        ++lookup_requests;
        if (size_t(position) != committed_ids.size()) throw std::logic_error("Inkling lookup proposal position mismatch");
        const int lo = std::max(0, position - 4096);
        int best = 0, next = -1;
        // The seed includes the new pending token. Require five matching tokens and
        // a complete continuation that was already confirmed by the target.
        for (int i = position - depth - 1; i >= lo + 4; --i) {
            if (committed_ids[i] != pending) continue;
            int n = 1;
            while (n < 16 && i - n >= lo && committed_ids[i - n] == committed_ids[position - n]) ++n;
            if (n >= 5 && n > best) { best = n; next = i + 1; }
            if (best == 16) break;
        }
        if (next < 0) return false;
        std::copy_n(committed_ids.data() + next, depth, out);
        ++lookup_hits;
        return true;
    }
    Layer layers[layer_count]{};
    Visit visits[visit_count]{};
    ByteHingeEmbedding packed_embedding;
    Bf *embed_weight = nullptr, *embed_norm, *norm, *unembed;
    float *q_messages, *kv_messages, *out_query;
#if TF_OPT_BANK
    float* bank_cache;
    Bf* bank_normalized;
    bool prefill_coeff=std::getenv("TF_INKLING_PROMPT_BANK_COEFF")!=nullptr;
    bool coeff_check=std::getenv("TF_INKLING_PROMPT_BANK_CHECK")!=nullptr;
    float* coeff_cache=nullptr;
    unsigned coeff_seen[2]{};
#endif
    int visit_layer[visit_count];
    int visit_pass[visit_count];
    uint32_t* input_ids;
    Pick* chosen;
#if TF_OPT_PICK
    Pick* pick_scratch;
#endif
    int *positions, *seg_id, *ids, *counts, *destinations, *n_tasks;
    int2 *tiles, *tasks;
    ink2::Seg* seg;
#ifdef TF_OPT_KV_MIRROR
    Bf* mirror_k = nullptr;
    Bf* mirror_v = nullptr;
#endif
    float *cur, *block_states[8], *prelude, *previous_tail[2], *mix_input, *message, *gain, *forget;
    Bf *src[3], *pairs, *gate_hidden, *q_raw, *k_raw, *v_raw, *rel_raw, *q, *rel, *tab;
    Bf *k_after, *v_after, *dyn, *gate, *sink, *attn, *attn_raw, *mlp, *mlp_raw, *acts;
    Bf* joined_q_side;
    float* joined_controller;
    bool compact_local=false,direct_local=false,direct_check=false,memory_sample=false;
    bool sample_decode=false;unsigned* direct_errors=nullptr;
    inkling_kv::Fp8 shared_local_cache{};
    int shared_local_ring=0;
    int mx_mask=0;
    bool mx_check=false,mx_seen[layer_count][2][3]={};
    u8 *mx_codes=nullptr,*mx_scales=nullptr;
    unsigned* mx_stats=nullptr;
    bool tune_local_pair=false;
    unsigned pair_seen=0;
    int sliding_wide=0;bool sliding_check=false;unsigned sliding_seen=0;
    bool triplet_layout=std::getenv("TF_INKLING_CTRL_TRIPLET_LAYOUT")!=nullptr;
    int triplet_mask=std::getenv("TF_INKLING_CTRL_TRIPLET")?std::atoi(std::getenv("TF_INKLING_CTRL_TRIPLET")):0;
    bool triplet_proof=std::getenv("TF_INKLING_CTRL_TRIPLET_PROOF")!=nullptr;
    Bf* triplet_hidden=nullptr;Bf* triplet_hidden_ref=nullptr;float* triplet_out_ref=nullptr;
    unsigned* triplet_stats=nullptr;
    bool stripes4=false, cg_marked=false, stripes_marked=false; bool ctrl_grouped=false; Bf* cg_pairs=nullptr; float *cg_joined=nullptr,*cg_message=nullptr;
#if TF_OPT_BANK
    bool pair_mix=false, pair_bank_marked=false, pair_scalar_marked=false, pair_norm_marked=false;
    Bf* slot_pairs=nullptr;
#endif
    float *part, *route_logits, *route_weights, *down, *vector_up, *logits;
    float *input_amax, *hidden_amax;
    float2* part_ml;
    Bf* conv_storage;

    template<class T> T* buf(int cols) { return mem.make<T>(size_t(batch) * cols); }
    cudaStream_t stream() const { return queue.stream; }

    void embed_rows(const uint32_t* ids, float* output, int rows, bool draft) {
        if (packed_embedding.heap) {
            bytehinge::normalized_lookup<<<rows, 256, 0, stream()>>>(packed_embedding.heap,
                packed_embedding.directory, ids, embed_norm, output);
            bool& traced = draft ? packed_embedding.draft_traced : packed_embedding.target_traced;
            if (!traced) {
                const char* consumer = draft ? "dspark" : "target";
#ifdef TF_INKLING_DFLASH2
                if (draft && dflash2) consumer = "dflash2";
#endif
                std::fprintf(stderr, "INKLING_BYTEHINGE_LOOKUP consumer=%s rows=%d\n", consumer, rows);
                traced = true;
            }
        } else {
            embed<<<rows, 256, 0, stream()>>>(embed_weight, embed_norm, ids, output);
        }
    }

    void init(int gpu, int context, bool compact_kv, int chunk, void* loader_context, Loader loader, const int* schedule) {
        if (context <= 0 || context > max_context_tokens) throw std::runtime_error("unsupported Inkling context");
        if (chunk < 64 || chunk > max_batch || chunk % 64) throw std::runtime_error("unsupported Inkling prefill chunk");
        batch = chunk;
        kv8 = compact_kv;
        device = gpu;
        length = context;
        tune_local_pair=std::getenv("BF_D2_LOCAL_PAIR") && std::atoi(std::getenv("BF_D2_LOCAL_PAIR"))==1;
        last_queries=std::getenv("TF_INKLING_FINAL_QUERIES")!=nullptr;
        last_compact=last_queries && std::getenv("TF_INKLING_FINAL_FFN");
        last_check=last_queries && std::getenv("TF_INKLING_FINAL_QUERY_CHECK");
        timings = std::getenv("TF_INKLING_TIMINGS") != nullptr;
        profile = std::getenv("TF_INKLING_PROFILE") != nullptr;
        graph_decode = std::getenv("TF_INKLING_GRAPH") != nullptr;
        fixed_projection = std::getenv("TF_INKLING_FIXED_PROJECTION") != nullptr;
        fuse_projection = std::getenv("TF_INKLING_FUSED_PROJECTION") != nullptr;
        packed_prefill = std::getenv("TF_INKLING_PACKED_PREFILL") != nullptr;
        if (const char* text = std::getenv("TF_INKLING_PREFILL_CACHE_ROUTES")) {
            char* end = nullptr;
            const long mask = std::strtol(text, &end, 10);
            if (end == text || *end || mask < 0 || mask > 15)
                throw std::invalid_argument("TF_INKLING_PREFILL_CACHE_ROUTES expects a mask 0..15");
            route_cache_mask = static_cast<unsigned>(mask);
        }
        if (const char* mode = std::getenv("TF_INKLING_PREFILL_CONTROL_FUSE")) {
            prefill_control_fuse = std::strcmp(mode, "1") == 0;
            prefill_control_check = std::strcmp(mode, "check") == 0;
        }
#ifdef TF_INKLING_VERIFY_TUNING
        if (const char* mode = std::getenv("TF_INKLING_NATIVE_VERIFY_FP4")) {
            native_verify_diag = std::strcmp(mode, "diag") == 0;
            native_verify = native_verify_diag || std::strcmp(mode, "on") == 0;
            if (!native_verify) throw std::invalid_argument("unsupported TF_INKLING_NATIVE_VERIFY_FP4 mode");
        }
        if (const char* mode = std::getenv("TF_INKLING_VERIFY_EXPERTS")) {
            paired_experts = std::strcmp(mode, "paired") == 0 || std::strcmp(mode, "paired-fused") == 0;
            fused_expert_activation = std::strcmp(mode, "fused") == 0 || std::strcmp(mode, "paired-fused") == 0;
            if (!paired_experts && !fused_expert_activation && std::strcmp(mode, "baseline") != 0)
                throw std::invalid_argument("unsupported TF_INKLING_VERIFY_EXPERTS mode");
            verifier_name = mode;
        }
#endif
        if (const char* at = std::getenv("TF_INKLING_TRACE_PREFILL")) trace.prefill = std::stoi(at);
        if (const char* at = std::getenv("TF_INKLING_TRACE_DECODE")) trace.decode = std::stoi(at);
        if (const char* at = std::getenv("TF_INKLING_CALIBRATE_AT")) calibration_at = std::stoi(at);
        if(const char* m=std::getenv("TF_INKLING_SLIDING_RING")){
            sliding_wide=std::stoi(m);
            if(sliding_wide<1 || sliding_wide>2)throw std::invalid_argument("invalid sliding ring mode");
            sliding_check=std::getenv("TF_INKLING_SLIDING_RING_CHECK")!=nullptr;
        }
        queue.init(device);
        if(const char* grid=std::getenv("TF_INKLING_LIVE_GRID")) live_grid=std::strcmp(grid,"1")==0;
        if(const char* v=std::getenv("TF_INKLING_COMPACT_COMBINE")) compact_combine=std::strcmp(v,"1")==0;
        combine_check=std::getenv("TF_INKLING_COMBINE_CHECK")!=nullptr;
        if(compact_combine && live_grid){
            combine_index=mem.make<int>(size_t(batch)*top);
            combine_scales=mem.make<float>(size_t(batch)*top);
            if(combine_check){
                combine_reference=mem.make<Bf>(size_t(batch)*width);
                combine_diff=mem.make<unsigned>(1);
            }
        }
        if(const char* opt=std::getenv("TF_INKLING_VERIFY_MULTI_ROWS")){
            multi_rows=std::stoi(opt);
            if(multi_rows!=2 && multi_rows!=4) throw std::invalid_argument("multi rows must be 2 or 4");
            check_multi=std::getenv("TF_INKLING_VERIFY_MULTI_CHECK")!=nullptr;
            if(check_multi){multi_ref=mem.make<float>(size_t(verify_rows)*top*width);multi_diff=mem.make<unsigned>(1);}
        }
        if(gate_proof){
            raw_gate_ref=mem.make<Bf>(size_t(verify_rows)*top*mid);
            max_gate_ref=mem.make<float>(verify_rows*top);gate_stats=mem.make<unsigned>(7);
        }
        fuse_residual=std::getenv("TF_INKLING_RESIDUAL_CONV")!=nullptr;
        check_residual=fuse_residual && std::getenv("TF_INKLING_RESIDUAL_CHECK");
        if(check_residual){
            residual_reference=mem.make<float>(size_t(batch)*width);
            residual_differences=mem.make<unsigned>(1);
        }
        stage_times=std::getenv("TF_INKLING_STAGE_TIMES")!=nullptr;
        if(const char* value=std::getenv("TF_INKLING_NATIVE_W13")) {
            const int cutoff=std::stoi(value);
            if (cutoff<1 || cutoff>max_batch) throw std::runtime_error("invalid native W13 threshold");
            native_up.init(cutoff);
            if(const char* mode=std::getenv("TF_INKLING_NATIVE_DOWN")){
                if(std::strcmp(mode,"1")==0) native_down.init(cutoff,mid);
                if(const char* link=std::getenv("TF_INKLING_LINK_FFN")) link_ffn=std::strcmp(link,"1")==0;
            }
            native_mask=(1u<<20)-1;
            if(const char* mask=std::getenv("TF_INKLING_NATIVE_W13_MASK")) native_mask=std::stoul(mask,nullptr,0);
            check_native_up=std::getenv("TF_INKLING_NATIVE_W13_CHECK")!=nullptr;
            if(check_native_up){
                native_reference=mem.make<Bf>(size_t(batch)*top*(native_down.handle ? width : mid));
                native_diff=mem.make<unsigned>(1);
                if(link_ffn) native_max_copy=mem.make<float>(size_t(batch)*top);
            }
        }
        Checkpoint cp{mem, loader_context, loader};
        if (!packed_embedding.load(cp, stream()))
            embed_weight = cp.bf16("embed.weight", {padded_vocab, width});
        embed_norm = cp.bf16("embed_norm.weight", {width});
        norm = cp.bf16("norm.weight", {width});
        unembed = cp.bf16("unembed.weight", {padded_vocab, width});
        q_messages = cp.f32("middle_cycle_cross_pass_queries", {24, width});
        kv_messages = cp.f32("middle_cycle_cross_pass_kv_queries", {24, width});
        out_query = cp.f32("attn_res.output_query", {width});
        for (int i = 0; i < layer_count; ++i) {
            Layer& l = layers[i];
            l.local = i % 6 != 5;
            l.fp4 = i < 20;
            const std::string p = "layers." + std::to_string(i) + ".";
            const std::string a = p + "attn.";
            l.q = mem.make<Bf>(local_qkv * width);
            l.relative = l.q + q_width * width;
            l.gate = l.relative + rel_width * width;
            l.sink = l.gate + q_width * width;
            l.k = l.q + q_side * width;
            l.v = l.k + kv_width * width;
            cp.put_bf16(a + "wq_du.weight", {q_width, width}, l.q);
            cp.put_bf16(a + "wk_dv.weight", {kv_width, width}, l.k);
            cp.put_bf16(a + "wv_dv.weight", {kv_width, width}, l.v);
            cp.put_bf16(a + "wr_du.weight", {rel_width, width}, l.relative);
            cp.put_bf16(a + "gate_attn.weight", {q_width, width}, l.gate);
            cp.put_bf16(a + "attn_sink_proj.weight", {heads, width}, l.sink);
            l.output = cp.bf16(a + "wo_ud.weight", {width, q_width});
            l.q_scale = cp.bf16(a + "q_l2_clip.scale", {heads, head_dim});
            l.rel_scale = cp.bf16(a + "rel_l2_clip.scale", {heads, 16});
            l.rel_proj = cp.bf16(a + "rel_logits_proj.proj", {16, 1024});
            if (l.local) {
                l.norm[0] = l.norm[1] = l.norm[2] = cp.bf16(p + "attn_norm.weight", {width});
                l.k_conv = cp.bf16(a + "k_sconv.weight", {kv_width, 1, 4});
                l.v_conv = cp.bf16(a + "v_sconv.weight", {kv_width, 1, 4});
            } else {
                const char* names[] = {"q", "k", "v"};
                for (int j = 0; j < 3; ++j)
                    l.norm[j] = cp.bf16(p + names[j] + "_input_norm.weight", {width});
                l.k_conv = cp.bf16(a + "k_sconv.static_w", {4, kv_width});
                l.v_conv = cp.bf16(a + "v_sconv.static_w", {4, kv_width});
                l.k_dynamic = cp.bf16(a + "k_sconv.weight_proj", {kv_heads * 4, width});
                l.v_dynamic = cp.bf16(a + "v_sconv.weight_proj", {kv_heads * 4, width});
            }
            l.attn_conv = cp.bf16(p + "attn_sconv.weight", {width, 1, 4});
            l.mlp_conv = cp.bf16(p + "mlp_sconv.weight", {width, 1, 4});
            l.mlp_norm = cp.bf16(p + "mlp_norm.weight", {width});
            l.router = cp.bf16(p + "mlp.gate.weight", {experts, width});
            l.router_bias = cp.f32(p + "mlp.gate.bias", {experts});
            const std::string attn_query = "attn_res.attn_queries." + std::to_string(i - 1);
            if (i > 0) l.attn_query = l.local ? cp.f32(attn_query, {width}) : cp.f32(attn_query, {3, width});
            l.mlp_query = cp.f32("attn_res.mlp_queries." + std::to_string(i), {width});
            l.up = cp.expert(p + "mlp.experts.w13", width, l.fp4);
            l.down = cp.expert(p + "mlp.experts.w2", mid, l.fp4);
            if (i >= core_start && i < core_end) {
                const char* names[] = {"attn", "k", "v", "mlp"};
                constexpr size_t elements=size_t(2)*width*rank;
                Bf* triplet_down=triplet_layout?mem.make<Bf>(4*elements):nullptr;
                Bf* triplet_gain=triplet_layout?mem.make<Bf>(4*elements):nullptr;
                for (int j = 0; j < 4; ++j) {
                    const std::string base = p + "controllers." + names[j] + ".";
                    Bf* pair=triplet_layout?triplet_gain+j*elements:mem.make<Bf>(elements);
                    Bf* down_weight=triplet_layout?triplet_down+j*elements:cp.bf16(base+"down_weight",{rank,2*width});
                    if(triplet_layout)cp.put_bf16(base+"down_weight",{rank,2*width},down_weight);
                    l.control[j]={down_weight,pair,pair+width*rank};
                    cp.put_bf16(base + "gain_weight", {width, rank}, l.control[j].gain);
                    cp.put_bf16(base + "forget_weight", {width, rank}, l.control[j].forget);
                }
            }
        }
        conv_storage = mem.make<Bf>(visit_count * conv_elements);
        const int local_ring = (window + batch - 1 + 63) / 64 * 64;
        compact_local=kv8 && std::getenv("TF_INKLING_COMPACT_LOCAL") && local_ring>inkling_kv::short_ring;
        direct_local=std::getenv("TF_INKLING_DIRECT_LOCAL")!=nullptr;
        direct_check=std::getenv("TF_INKLING_DIRECT_CHECK") || (direct_local && std::getenv("TF_INKLING_LOCAL_PROMPT_CHECK"));
        memory_sample=std::getenv("TF_INKLING_MEMORY_SAMPLE")!=nullptr;
        if(direct_local && (!compact_local || !sliding_wide || !std::getenv("TF_INKLING_LOCAL_PROMPT_MIRROR")))
            throw std::invalid_argument("direct local attention requires compact KV and both mirrors");
        if(direct_check)direct_errors=mem.make<unsigned>(1);
        if(compact_local){
            shared_local_ring=local_ring;
            shared_local_cache=inkling_kv::allocate(mem,size_t(local_ring)*kv_heads);
        }
        int local_visits=0;
        const int global_ring = (context + 63) / 64 * 64;
#ifdef TF_OPT_KV_MIRROR
        if (kv8 && batch > rows_per_decode_split) {
            const size_t elements = size_t(global_ring) * kv_width;
            mirror_k = mem.make<Bf>(2 * elements);
            mirror_v = mirror_k + elements;
        }
#endif
        for (int i = 0; i < visit_count; ++i) {
            const int physical = schedule[i * 2];
            const int pass = schedule[i * 2 + 1];
            if (physical < 0 || physical >= layer_count || pass < -1 || pass > 2)
                throw std::runtime_error("invalid Inkling visit schedule");
            visit_layer[i] = physical;
            visit_pass[i] = pass;
            Visit& z = visits[i];
            z.final_visit=i==visit_count-1;
            z.ring = layers[physical].local ? (compact_local ? inkling_kv::short_ring : local_ring) : global_ring;
            if(layers[physical].local)++local_visits;
            if(kv8 && sliding_wide && layers[physical].local){
                z.wide_k=mem.make<Bf>(size_t(2)*inkling_kv::short_ring*kv_width);
                z.wide_v=z.wide_k+size_t(inkling_kv::short_ring)*kv_width;
            }
            if (kv8) z.compressed = inkling_kv::allocate(mem, size_t(z.ring) * kv_heads);
            else {
                z.k = mem.make<Bf>(size_t(z.ring) * kv_width);
                z.v = mem.make<Bf>(size_t(z.ring) * kv_width);
            }
            z.conv = conv_storage + i * conv_elements;
        }
        if(std::getenv("TF_INKLING_MEMORY_SAMPLE")){
            size_t free=0,total=0;CUDA(cudaMemGetInfo(&free,&total));
            std::fprintf(stderr,"INKLING_LOCAL_STORAGE compact=%d visits=%d persistent_rows=%d scratch_rows=%d free_bytes=%zu total_bytes=%zu\n",
                int(compact_local),local_visits,compact_local?inkling_kv::short_ring:local_ring,shared_local_ring,free,total);
        }
        const int global_parts = (context + global_chunk - 1) / global_chunk;
        const int slots = heads * global_parts * (batch > rows_per_decode_split * (global_chunk / global_sub)
            ? batch : rows_per_decode_split * (global_chunk / global_sub));
        const int local_slots = heads * batch * 5;
        const int scratch_slots = slots > local_slots ? slots : local_slots;
        // Attention partials are consumed before expert down on the same stream.
        part = mem.make<float>(std::max(size_t(scratch_slots) * head_dim, size_t(batch) * top * width));
        part_ml = mem.make<float2>(scratch_slots);
        if(dense_proof || prompt_plans.audit){
            dense_copy=mem.make<Bf>(size_t(16384)*3072);
            dense_stats=mem.make<unsigned>(4);
        }
        if(fold_proof){
            fold_reference=mem.make<float>(verify_rows*width);fold_saved=mem.make<Bf>(verify_rows*width);fold_stats=mem.make<unsigned>(4);
        }
        if(const char* value=std::getenv("TF_INKLING_MX_EXPERTS")){
            mx_mask=std::atoi(value);
            if(mx_mask<1||mx_mask>3)throw std::invalid_argument("invalid MX expert mask");
            const size_t n=size_t(batch)*((mx_mask&2)?top*mid:width);
            mx_check=std::getenv("TF_INKLING_MX_EXPERT_CHECK")!=nullptr;
            if(mx_check){
                // The full reference and candidate DOWN tensors jointly occupy the entire scratch during comparison.
                mx_codes=mem.make<u8>(n);mx_scales=mem.make<u8>(n/32);
                mx_stats=mem.make<unsigned>(4);
            }else{
                // This stream finishes attention before experts. DOWN uses the first BF16 half of the FP32 arena.
                const size_t half=size_t(batch)*top*width*sizeof(Bf);
                if(n+n/32>half)throw std::logic_error("MX code workspace does not fit beside DOWN");
                mx_codes=reinterpret_cast<u8*>(part)+half;
                mx_scales=mx_codes+n;
            }
        }
        input_ids = mem.make<uint32_t>(batch);
        positions = mem.make<int>(batch);
        seg_id = mem.make<int>(batch);
        const int attention_tiles = (batch * (heads / kv_heads) + 63) / 64;
        tiles = mem.make<int2>(attention_tiles);
        std::vector<int2> tile_map(attention_tiles);
        for (int i = 0; i < attention_tiles; ++i) tile_map[i] = make_int2(0, i * 64);
        CUDA(cudaMemcpy(tiles, tile_map.data(), tile_map.size() * sizeof(int2), cudaMemcpyHostToDevice));
        if(last_queries) final_segment=mem.make<ink2p::Seg>(1);
        if(last_check){last_snapshot=mem.make<float>(size_t(batch)*width);saved_conv=mem.make<Bf>(conv_elements);}
        seg = mem.make<ink2::Seg>(1);
        chosen = mem.make<Pick>(verify_rows);
#if TF_OPT_BANK
        constexpr size_t bank_values = size_t((core_end - core_start) * 4) * verify_rows * width;
        bank_cache = mem.make<float>(bank_values);
        bank_normalized = mem.make<Bf>(bank_values);
        if(prefill_coeff)coeff_cache=mem.make<float>(size_t(4*(core_end-core_start))*batch*max_blocks);
#endif
#if TF_OPT_PICK
        pick_scratch = mem.make<Pick>(verify_rows * fast_pick_tile_count);
#endif
        cur = buf<float>(width);
        for (auto& p : block_states) p = buf<float>(width);
        prelude = buf<float>(width);
        for (auto& p : previous_tail) p = buf<float>(width);
        mix_input = buf<float>(width);
        message = buf<float>(width);
        gain = buf<float>(width);
        forget = buf<float>(width);
        if (prefill_control_check) {
            prefill_control_test = buf<float>(width);
            prefill_control_result = mem.make<unsigned>(4);
        }
        for (auto& p : src) p = buf<Bf>(width);
        pairs = buf<Bf>(2 * width);
#if TF_OPT_BANK
        {const char* sw=std::getenv("TF_INKLING_DECODE_CTRL_GROUP");ctrl_grouped=sw && std::strcmp(sw,"1")==0;}
        {const char* sw=std::getenv("TF_INKLING_DECODE_SLIDING_STRIPES4");stripes4=sw && std::strcmp(sw,"1")==0;}
        if(triplet_mask && (triplet_mask<0 || triplet_mask>4 || (triplet_mask!=4 && !triplet_layout)))
            throw std::runtime_error("triplet controller requires contiguous weights");
        if(triplet_mask){
            if(triplet_mask==4) controller_streams.init();
            triplet_hidden=mem.make<Bf>(3*projection_rows*rank);
            if(triplet_proof){
                triplet_hidden_ref=mem.make<Bf>(3*projection_rows*rank);triplet_out_ref=mem.make<float>(3*projection_rows*2*width);
                triplet_stats=mem.make<unsigned>(4);
            }
        }
        if(ctrl_grouped){
            cg_pairs=mem.make<Bf>(3*projection_rows*2*width);
            cg_joined=mem.make<float>(3*projection_rows*2*width);
            cg_message=mem.make<float>(3*projection_rows*width);
        }
        { const char* sw=std::getenv("TF_INKLING_DECODE_PAIR_MIX");
          pair_mix=ctrl_grouped && kv8 && length==131072 && sw && std::strcmp(sw,"1")==0; }
        if(pair_mix){
            static_assert(projection_rows==dp_pair_rows);
            constexpr size_t count=size_t(core_end-core_start)*4*projection_rows*2*width;
            slot_pairs=mem.make<Bf>(count);
            CUDA(cudaMemsetAsync(slot_pairs,0,count*sizeof(Bf),stream()));
        }
#endif
        gate_hidden = buf<Bf>(rank);
        q_raw = buf<Bf>(q_width);
        k_raw = buf<Bf>(kv_width);
        v_raw = buf<Bf>(kv_width);
        rel_raw = buf<Bf>(rel_width);
        q = buf<Bf>(q_width);
        rel = buf<Bf>(rel_width);
        tab = buf<Bf>(heads * 1024);
        k_after = buf<Bf>(kv_width);
        v_after = buf<Bf>(kv_width);
        dyn = buf<Bf>(kv_heads * 4);
        gate = buf<Bf>(q_width);
        sink = buf<Bf>(heads);
        attn = buf<Bf>(q_width);
        attn_raw = buf<Bf>(width);
        mlp = buf<Bf>(width);
        mlp_raw = buf<Bf>(width);
        // The relative attention table is dead before the expert activation is written.
        static_assert(heads * 1024 >= top * mid);
        acts = tab;
        route_logits = buf<float>(experts);
        route_weights = buf<float>(top);
        input_amax = buf<float>(1);
        hidden_amax = buf<float>(top);
        down = part;
        vector_up = mem.make<float>(verify_rows * top * width);
        logits = mem.make<float>(projection_rows * padded_vocab);
        joined_q_side = mem.make<Bf>(projection_rows * local_qkv);
        joined_controller = mem.make<float>(projection_rows * 2 * width);
        ids = buf<int>(top);
#ifdef TF_INKLING_VERIFY_TUNING
        if (paired_experts) verify_expert_groups = mem.make<unsigned long long>(verify_rows * top);
        if (native_verify) {
            verify_fp4_codes = mem.make<u8>(verify_rows * top * mid / 2);
            verify_fp4_scales = mem.make<u8>(verify_rows * top * mid / 16);
        }
        if (native_verify_diag) {
            verify_native_acts = mem.make<Bf>(verify_rows * top * mid);
            verify_native_down = mem.make<float>(verify_rows * top * width);
            verify_fp4_stats = mem.make<unsigned>(6);
        }
#endif
        counts = mem.make<int>(experts);
        destinations = buf<int>(experts);
        tasks = mem.make<int2>((batch * top + 15) / 16 + experts);
        n_tasks = mem.make<int>(1);
        CUDA(cudaMemsetAsync(seg_id, 0, batch * sizeof(int), stream()));
        CUDA(cudaStreamSynchronize(stream()));
    }

    void load_draft(void* context_file, Loader loader) {
        CUDA(cudaSetDevice(device));
        if (has_draft()) throw std::logic_error("an Inkling drafter is already loaded");
        if (const char* mode = std::getenv("TF_INKLING_LOOKUP")) {
            if (std::strcmp(mode,"on") && std::strcmp(mode,"off")) throw std::invalid_argument("TF_INKLING_LOOKUP accepts on or off");
            use_lookup = !std::strcmp(mode,"on");
            if (use_lookup) committed_ids.reserve(length);
        }
        dspark = std::make_unique<Dspark>();
        dspark->load(*this, context_file, loader);
        verify_conv = mem.make<Bf>(visit_count * conv_cols * verify_rows);
        std::fprintf(stderr, "INKLING_DSPARK_READY target_kv=%s draft_kv=%s verify_experts=%s\n",
                     kv8 ? "fp8" : "bf16", dspark->kv8 ? "fp8" : "bf16", verifier_name);
    }

    int propose(int position, uint32_t pending, int depth, uint32_t* output, bool adaptive = false) {
        INK_RANGE("propose", position, depth);
        if (position < 1 || depth < 1 || depth >= (wide_chain?verify_rows:draft_block) || !output)
            throw std::logic_error("invalid Inkling draft request");
#ifdef TF_INKLING_DFLASH2
        if (dflash2) {
            if (position != dflash2->end) throw std::logic_error("DFlash2 and Inkling positions diverged");
            if(assist_enabled && dflash2->dual_policy)input_index_complete=true;
            const int base=std::min(depth,draft_block-1);
            const int used=dflash2->propose(*this,pending,base,output,adaptive);
            if (used < 1 || used > base || (!adaptive && used != base))
                throw std::runtime_error("incomplete external DFlash2 proposal");
            int proposed=assist_enabled && adaptive && (!dflash2->dual_policy || dflash2->copy_regime) ? assist(position,pending,base,used,output) : used;
            if(wide_chain && depth==15 && proposed==7 && adaptive){
                ++wide_attempt;
                int extended=continuation.extend(committed_ids,pending,output,proposed,depth);
                if(extended>proposed){++wide_proposed;wide_last_position=position;}
                proposed=extended;
            }
            return proposed;
        }
#endif
        if (!dspark || depth > draft_depth) throw std::logic_error("invalid DSpark proposal window");
        const int allowed = adaptive && dspark->confidence_threshold > 0.0f ? std::min(depth, 5) : depth;
        if (lookup(position, pending, allowed, output)) {
            if (adaptive && dspark->confidence_trace)
                std::fprintf(stderr, "INKLING_CONFIDENCE position=%d requested=%d actual=%d source=lookup\n",
                             position, depth, allowed);
            return allowed;
        }
        const float prior = dspark->previous_margin;
        const int actual = adaptive ? dspark->confidence_depth(allowed) : depth;
        dspark->propose(*this, position, pending, actual, output);
        if (adaptive && dspark->confidence_trace)
            std::fprintf(stderr, "INKLING_CONFIDENCE position=%d requested=%d actual=%d prior=%g margin=%g\n",
                         position, depth, actual, double(prior), double(dspark->previous_margin));
        return actual;
    }

    void commit_draft(int start, int count, uint32_t last) {
        INK_RANGE("commit_draft", start, count);
#ifdef TF_INKLING_DFLASH2
        if (dflash2) {
            if (start != dflash2->end) throw std::logic_error("DFlash2 commit position mismatch");
            if(assist_enabled && start==assist_pos){assist_accept+=std::min(count-1,assist_depth);assist_verified+=assist_depth;assist_pos=-1;}
            if(wide_chain && start==wide_last_position){
                wide_accepted+=std::max(0,count-8);wide_last_position=-1;
            }
            if(wide_chain && (start+count>=length-16 || (wide_attempt && wide_attempt%64==0)))
                std::fprintf(stderr,"BF_WIDE_CHAIN pos=%d attempts=%d extended=%d accepted_extra=%d\n",start,wide_attempt,wide_proposed,wide_accepted);
            dflash2->commit(count);
            if(assist_enabled && considered && (considered%64==0 || start+count>=131065))
                std::fprintf(stderr,"BF_ASSIST rounds=%d eligible=%d changed=%d accepted=%d verified=%d\n",considered,assisted,changed,assist_accept,assist_verified);
        }
#endif
        if (dspark) dspark->commit(*this, start, count, last);
    }

    template<class T> void gemm(const Bf* w, const Bf* x, T* y, int n, int k, int m) {
        const float one = 1.0f, zero = 0.0f;
        constexpr cudaDataType storage = sizeof(T) == sizeof(Bf) ? CUDA_R_16BF : CUDA_R_32F;
        // Plain decode and verify submit the same GEMM shape. Every active
        // row uses the same reduction kernel even if the verify width changes.
        if(m>2048 && !fixed_projection_now) {
            auto standard=[&](){
                for(int start=0;start<m;start+=2048)
                    gemm(w,x+size_t(start)*k,y+size_t(start)*n,n,k,std::min(m-start,2048));
            };
            if constexpr(sizeof(T)==sizeof(Bf)){
                int selected=0;
                if(m==16384){
                    if(n==2304 && k==3072)selected=1;
                    else if(n==1024 && k==2304)selected=2;
                    else if(n==64 && k==4608)selected=4;
                    else if(n==3072 && k==2304)selected=8;
                }
                const uintptr_t xb=reinterpret_cast<uintptr_t>(x),yb=reinterpret_cast<uintptr_t>(y);
                const bool disjoint=xb>=yb+size_t(m)*n*sizeof(T) || yb>=xb+size_t(m)*k*sizeof(Bf);
                if((dense_shapes&selected) && disjoint){
                    Bf* out=dense_proof?dense_copy:reinterpret_cast<Bf*>(y);
                    if(dense_proof)CUDA(cudaMemsetAsync(out,0xa5,size_t(m)*n*sizeof(Bf),stream()));
                    if(selected<=2){
                        BLAS(cublasGemmEx(queue.blas,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&one,w,CUDA_R_16BF,k,x,CUDA_R_16BF,k,&zero,out,storage,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
                    }else{
                        BLAS(cublasGemmStridedBatchedEx(queue.blas,CUBLAS_OP_T,CUBLAS_OP_N,n,2048,k,&one,w,CUDA_R_16BF,k,0,x,CUDA_R_16BF,k,2048LL*k,&zero,out,storage,n,2048LL*n,m/2048,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
                    }
                    if(dense_proof){
                        standard();const int count=m*n;
                        CUDA(cudaMemsetAsync(dense_stats,0,4*sizeof(unsigned),stream()));
                        native_verify_fp4::compare<<<(count+255)/256,256,0,stream()>>>(reinterpret_cast<Bf*>(y),out,count,dense_stats);
                        native_verify_fp4::compare<<<1,32,0,stream()>>>(out,out,32,dense_stats+2,true);
                        unsigned info[4];CUDA(cudaMemcpyAsync(info,dense_stats,sizeof(info),cudaMemcpyDeviceToHost,stream()));
                        CUDA(cudaStreamSynchronize(stream()));
                        if(info[1]!=unsigned(count)||info[2]!=1)throw std::runtime_error("dense selection comparator failed");
                        std::fprintf(stderr,"INKLING_DENSE_SHAPE route=%d n=%d k=%d rows=%d elements=%d diff=%u negative=%u\n",selected,n,k,m,count,info[0],info[2]);
                    }
                    return;
                }
            }
            standard();
            return;
        }
        if(fixed_projection_now && m>8){
            if(wide_fused && m==16 && ((sizeof(T)==4 && k==2304 && (n==128 || n==201024)) ||
                                      (sizeof(T)==2 && ((k==2304 && n==32)||(k==4608 && n==64))))){
                BLAS(cublasGemmEx(queue.blas,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&one,w,CUDA_R_16BF,k,x,CUDA_R_16BF,k,
                    &zero,y,storage,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
                return;
            }

            if(m>16)throw std::logic_error("wide target projection exceeds its storage");
            gemm(w,x,y,n,k,8);gemm(w,x+8*k,y+8*n,n,k,m-8);return;
        }
        const int issued = fixed_projection_now ? 8 : m;
        BLAS(cublasGemmEx(queue.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, issued, k, &one,
            w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &zero, y, storage, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    void copy(float* to, const float* from) {
        CUDA(cudaMemcpyAsync(to, from, size_t(rows) * width * sizeof(float), cudaMemcpyDeviceToDevice, stream()));
    }
    void finish_residual(const Bf* x, const Bf* weight, Bf* state) {
        constexpr int blocks=(width+127)/128;
        if(inspect_residual){
            // Reading the prior state here must precede the production commit.
            convolve<<<dim3(blocks,rows),128,0,stream()>>>(x,weight,nullptr,state,mlp,rows,width);
            residual<<<(rows*width+255)/256,256,0,stream()>>>(cur,mlp,residual_reference,rows*width);
        }
        if(verifying){
            Bf* save=verify_conv+((state-conv_storage)/3)*verify_rows;
            convolve_residual<1,true><<<dim3(blocks,rows),128,0,stream()>>>(x,weight,state,save,cur,rows);
        } else {
            convolve_residual<4,false><<<dim3(blocks,(rows+3)/4),128,0,stream()>>>(x,weight,state,nullptr,cur,rows);
            conv_commit<<<blocks,128,0,stream()>>>(x,state,rows,width);
        }
        if(inspect_residual)
            compare_residual_bits<<<(rows*width+255)/256,256,0,stream()>>>(cur,residual_reference,rows*width,residual_differences);
    }
    void join_residual(const float* prior, const Bf* delta, float* out) {
        residual<<<(rows * width + 255) / 256, 256, 0, stream()>>>(prior, delta, out, rows * width);
    }
    void convolve_rows(const Bf* x, const Bf* weight, const Bf* dynamic, Bf* state, Bf* out, int cols) {
        const int blocks = (cols + 127) / 128;
        if (verifying) {
            Bf* saved = verify_conv + ((state - conv_storage) / 3) * verify_rows;
            convolve_save<<<dim3(blocks, rows), 128, 0, stream()>>>(x, weight, dynamic, state, out, rows, cols, saved);
        } else {
            convolve<<<dim3(blocks, rows), 128, 0, stream()>>>(x, weight, dynamic, state, out, rows, cols);
            conv_commit<<<blocks, 128, 0, stream()>>>(x, state, rows, cols);
        }
    }
#if TF_OPT_BANK
    bool pair_mix_now() const {
        // Width-one graph can be ordinary serial decode; don't alter that route.
        return pair_mix && verifying && fixed_projection_now && fuse_projection_now && rows>=2 && rows<=verify_rows;
    }
    Bf* bank_pair_slot(int physical,int kind) const {
        const int slot=4*(physical-core_start)+kind;
        return slot_pairs+size_t(slot)*projection_rows*2*width;
    }
    const Bf* fuse_scalar_pair(Streams in,const float* query,int physical,int kind) {
        Bf* p=bank_pair_slot(physical,kind);
        mix_pairs_exact<1><<<rows,512,0,stream()>>>(in,query,mix_input,p);
        if(!pair_scalar_marked){pair_scalar_marked=true;std::fprintf(stderr,"INKLING_DECODE_DISPATCH component=pair_bank_scalar rows=%d physical=%d kind=%d verifying=1\n",rows,physical,kind);}
        return p;
    }
#endif
    void control(const Controller& c, Streams bank, int physical, int kind, const float* x, float* y, const Bf* ready=nullptr) {
        const float* controller_message = message;
        const Bf* pair_input=pairs;
#if TF_OPT_BANK
        if (fixed_projection_now) {
            const int offset = (4 * (physical - core_start) + kind) * verify_rows * width;
            controller_message = bank_cache + offset;
            if(ready) pair_input=ready;
            else prepare_controller_pair<<<rows, 256, 0, stream()>>>(x, bank_normalized + offset, pairs);
        } else
#endif
        {
            const bool enabled=prefill_coeff && !verifying && rows>=2048;
            const int bound=rows==16384?0:1;
            const unsigned bit=1u<<(kind+(physical==core_end-1?4:0));
            const bool proof=enabled && coeff_check && (physical==core_start || physical==core_end-1) && !(coeff_seen[bound]&bit);
            if(!enabled || proof){
                mix_rows(bank,message_query(physical,kind),message);
                rms<<<rows,256,0,stream()>>>(x,nullptr,pairs,2*width);
                rms<<<rows,256,0,stream()>>>(message,nullptr,pairs+width,2*width);
            }
            if(enabled){
                const size_t mb=size_t(rows)*width*sizeof(float),pb=size_t(rows)*2*width*sizeof(Bf);
                std::vector<unsigned char> ref;
                auto read_pair=[&](std::vector<unsigned char>& bytes){
                    bytes.resize(mb+pb);
                    CUDA(cudaMemcpyAsync(bytes.data(),message,mb,cudaMemcpyDeviceToHost,stream()));
                    CUDA(cudaMemcpyAsync(bytes.data()+mb,pairs,pb,cudaMemcpyDeviceToHost,stream()));
                    CUDA(cudaStreamSynchronize(stream()));
                };
                if(proof)read_pair(ref);
                const float* weights=coeff_cache+size_t(4*(physical-core_start)+kind)*batch*max_blocks;
                prefill_controller_pairs<<<rows,256,0,stream()>>>(bank,weights,x,message,pairs);
                if(proof){
                    std::vector<unsigned char> actual;read_pair(actual);
                    if(actual!=ref){
                        size_t i=std::mismatch(actual.begin(),actual.end(),ref.begin()).first-actual.begin();
                        std::fprintf(stderr,"INKLING_BANK_DIFF layer=%d kind=%d first=%zu old=%u new=%u\n",physical,kind,i,ref[i],actual[i]);
                        throw std::runtime_error("prefill controller boundary changed");
                    }
                    actual.back()^=1;if(actual==ref)throw std::logic_error("bank comparator missed injected bit");
                    std::fprintf(stderr,"INKLING_BANK_PROOF rows=%d layer=%d kind=%d bytes=%zu exact=1 negative=1\n",rows,physical,kind,ref.size());
                    coeff_seen[bound]|=bit;
                }
            }
        }
        gemm(c.down, pair_input, gate_hidden, rank, 2 * width, rows);
        if (fuse_projection_now) {
            gemm(c.gain, gate_hidden, joined_controller, 2 * width, rank, rows);
            apply_controller<true><<<(rows * width + 255) / 256, 256, 0, stream()>>>(
                x, controller_message, joined_controller, nullptr, y, rows * width);
        } else {
            const bool supported = !verifying && !fixed_projection_now &&
                (rows == 8192 || rows == 7680 || rows == 2048 || rows == 1536 ||
                 (rows > 8192 && rows % control_fusion::span == 0));
            if (supported && (prefill_control_fuse || prefill_control_check)) {
                using namespace control_fusion;
                auto* destination = prefill_control_check ? prefill_control_test : y;
                project_apply<<<dim3(width / span, rows / span), 128, 0, stream()>>>(
                    gate_hidden, c.gain, c.forget, x, controller_message, destination);
                if (prefill_control_fuse) return;
            }
            gemm(c.gain, gate_hidden, gain, width, rank, rows);
            gemm(c.forget, gate_hidden, forget, width, rank, rows);
            apply_controller<false><<<(rows * width + 255) / 256, 256, 0, stream()>>>(
                x, controller_message, gain, forget, y, rows * width);
            if (supported && prefill_control_check) {
                unsigned result[4] = {};
                CUDA(cudaMemsetAsync(prefill_control_result, 0, sizeof(result), stream()));
                control_fusion::compare<<<256, 256, 0, stream()>>>(
                    y, prefill_control_test, prefill_control_result, rows * width);
                CUDA(cudaMemcpyAsync(result, prefill_control_result, sizeof(result), cudaMemcpyDeviceToHost, stream()));
                CUDA(cudaStreamSynchronize(stream()));
                if (result[0]) {
                    char error[256];
                    std::snprintf(error, sizeof(error),
                        "prefill controller differs: rows=%d layer=%d kind=%d count=%u index=%u ref=%08x candidate=%08x",
                        rows, physical, kind, result[0], result[1], result[2], result[3]);
                    throw std::runtime_error(error);
                }
            }
        }
    }

    const bool day_prompt_audit=std::getenv("BF_PREFILL_AUDIT")!=nullptr;
    const int ctrl_slice=std::getenv("BF_CTRL_SLICE")?std::atoi(std::getenv("BF_CTRL_SLICE")):0;
    unsigned* prompt_diff=nullptr;
    unsigned prompt_compare(const Bf* ref,const Bf* value,size_t n,bool flip){
        if(!prompt_diff)prompt_diff=mem.make<unsigned>(1);
        CUDA(cudaMemsetAsync(prompt_diff,0,4,stream()));
        w13::compare<<<1024,256,0,stream()>>>(words(ref),words(value),n,prompt_diff,flip);
        unsigned errors=0;
        CUDA(cudaMemcpyAsync(&errors,prompt_diff,4,cudaMemcpyDeviceToHost,stream()));
        CUDA(cudaStreamSynchronize(stream()));
        return errors;
    }
    bool grouped_prefill(const Layer& l,Streams bank,int physical,int start,const float* common){
        if(ctrl_slice<=0 || !l.local || !l.attn_query || !bank.count || verifying || fixed_projection_now ||
           !prefill_coeff || !prefill_control_fuse || coeff_check || prefill_control_check || (rows!=16384 && rows!=14336) ||
           physical<core_start || physical>=core_end)return false;
        if(bank.count>max_blocks)throw std::logic_error("too many controller sources");
        static_assert(top>=6,"three pairs and three messages must fit in the idle FFN arena");
        const int n=rows;
        const float* coeff=coeff_cache+size_t(4*(physical-core_start))*batch*max_blocks;
        auto choose=[&](int s,int prep){
            if(s<32||s%32)throw std::invalid_argument("controller slice must be a multiple of 32");
            for(int begin=0;begin<n;begin+=s){
                const int m=std::min(s,n-begin);const size_t off=size_t(begin)*width,h=size_t(m)*width;
                Streams in=bank;for(int j=0;j<in.count;++j)in.rows[j]+=off;
                float* msg=part;Bf* pair=reinterpret_cast<Bf*>(part+3*h);
                if(prep==1)day_control::prepare_three<0><<<m,256,0,stream()>>>(in,coeff+begin*max_blocks,batch,common+off,msg,pair,m);
                else day_control::prepare_three<1><<<m,256,0,stream()>>>(in,coeff+begin*max_blocks,batch,common+off,msg,pair,m);
                for(int k=0;k<3;++k){
                    auto& c=l.control[k];float* y=msg+size_t(k)*h;
                    gemm(c.down,pair+2*size_t(k)*h,gate_hidden,rank,2*width,m);
                    control_fusion::project_apply<<<dim3(width/32,m/32),128,0,stream()>>>(gate_hidden,c.gain,c.forget,common+off,y,y);
                    rms<<<m,256,0,stream()>>>(y,l.norm[k],src[k]+off,width);
                }
            }
        };

        if(!day_prompt_audit){choose(ctrl_slice,2);return true;}
        for(int k=0;k<3;++k){
            control(l.control[k],bank,physical,k,common,message);
            rms<<<n,256,0,stream()>>>(message,l.norm[k],src[k],width);
        }
        Bf* ref[3]={q_raw,gate,attn};
        const size_t words_total=size_t(n)*width;
        for(int k=0;k<3;++k)CUDA(cudaMemcpyAsync(ref[k],src[k],words_total*2,cudaMemcpyDeviceToDevice,stream()));
        choose(ctrl_slice,2);
        unsigned errors=0,injected=0;
        for(int k=0;k<3;++k){
            errors+=prompt_compare(ref[k],src[k],words_total,false);
            if(k==0)injected=prompt_compare(src[k],src[k],words_total,true);
        }
        std::fprintf(stderr,"BF_PROMPT_STACK_CTRL start=%d n=%d layer=%d bank=%d slice=%d bytes=%zu bad=%u negative=%u\n",
            start,n,physical,bank.count,ctrl_slice,words_total*6,errors,injected);
        if(errors || injected!=1){
            // Feed the real incumbent output forward, even on a rejected trial.
            for(int k=0;k<3;++k)CUDA(cudaMemcpyAsync(src[k],ref[k],words_total*2,cudaMemcpyDeviceToDevice,stream()));
        }
        return true;
    }

    const float* message_query(int physical, int input) const {
        const int row = 2 * (physical - core_start);
        if (input == 0) return q_messages + row * width;
        if (input == 3) return q_messages + (row + 1) * width;
        return kv_messages + (row + input - 1) * width;
    }

    void mix_rows(Streams inputs, const float* query, float* out) {
#if TF_OPT_MIX
        if (fixed_projection_now) {
            mix_exact<TF_OPT_MIX><<<rows, 256 * TF_OPT_MIX, 0, stream()>>>(inputs, query, out);
            return;
        }
#endif
        mix<<<rows, 256, 0, stream()>>>(inputs, query, out);
    }

    void run_interior_candidate(int n, int interior, int chunk, int stride, const Bf* prompt_k,
                                const Bf* prompt_v, const Visit& z, bool overlap) {
        dim3 grid(n * 2, kv_heads, interior);
        const auto* segments = reinterpret_cast<const ink2p::Seg*>(seg);
        if (overlap) {
            tf_ink2_attn_prompt_interior_overlap<<<grid, 128, 32768, stream()>>>(
                words(q), words(prompt_k), words(prompt_v), words(tab), segments,
                part, part_ml, heads, kv_heads, z.ring, chunk, 0, stride, attention_scale, z.compressed);
        } else {
            tf_ink2_attn_prompt_interior_4w<<<grid, 128, 32768, stream()>>>(
                words(q), words(prompt_k), words(prompt_v), words(tab), segments,
                part, part_ml, heads, kv_heads, z.ring, chunk, 0, stride, attention_scale, z.compressed);
        }
    }

    bool compare_final_phases=false;
    std::map<std::string,std::vector<unsigned char>> reference_phase;
    void sample_final(const char* label,const void* ptr,size_t pitch){
        if(!compare_final_phases)return;
        // Include the entire retained D2 tail, including the final GEMM tile and its boundary.
        const int n=std::min(rows,inkling_d2::ring_rows);
        std::vector<unsigned char> data(size_t(n)*pitch);
        CUDA(cudaMemcpyAsync(data.data(),static_cast<const unsigned char*>(ptr)+size_t(rows-n)*pitch,data.size(),cudaMemcpyDeviceToHost,stream()));
        CUDA(cudaStreamSynchronize(stream()));
        if(last_reference){reference_phase[label]=std::move(data);return;}
        const auto& expected=reference_phase.at(label);
        const auto d=std::mismatch(expected.begin(),expected.end(),data.begin());
        if(d.first!=expected.end()){
            const size_t byte=size_t(d.first-expected.begin());
            std::fprintf(stderr,"INKLING_FINAL_PHASE phase=%s row_from_end=%zu byte_in_row=%zu old=%d new=%d\n",
                        label,size_t(n)-byte/pitch,byte%pitch,int(*d.first),int(*d.second));
            throw std::runtime_error("first final-visit phase difference");
        }
    }
    int final_skip(const Visit& z) const {
#ifdef TF_INKLING_DFLASH2
        // Three old inputs are needed by each of the two final finite convolutions.
        // Keep a tile-aligned halo before every tap row. All K/V positions are still produced.
        if(last_queries && !last_reference && z.final_visit && dflash2 && !dspark && !verifying && kv8 && mirror_k){
            static const int reserve=std::getenv("TF_INKLING_FINAL_KEEP")?std::stoi(std::getenv("TF_INKLING_FINAL_KEEP")):inkling_d2::ring_rows+6;
            if(reserve<inkling_d2::ring_rows+6 || reserve>16384)throw std::invalid_argument("unsupported retained final window");
            if(rows>reserve)return ((rows-reserve)/128)*128;
        }
#endif
        return 0;
    }
    void attend_final_suffix(const Visit& z,int start,int skip,int chunk,int stride,const Bf* k,const Bf* v){
        const int kept=rows-skip;
        const auto* queries=words(q+size_t(skip)*q_width);
        const auto* biases=words(tab+size_t(skip)*heads*ink2p::kExtent);
        final_query_segment<<<1,1,0,stream()>>>(final_segment,start+skip,kept);
        const int pairs=kept*(heads/kv_heads);
        int interior=0;
        if(pairs%ink2p::kPairs==0 && start+skip>=ink2p::kExtent)
            interior=std::min((start+skip-ink2p::kExtent+1)/chunk,z.ring/chunk);
        if(interior){
            tf_ink2_attn_prompt_interior_overlap<<<dim3(pairs/64,kv_heads,interior),128,32768,stream()>>>(queries,words(k),words(v),biases,final_segment,
                part,part_ml,heads,kv_heads,z.ring,chunk,0,stride,attention_scale,z.compressed);
        }
        tf_ink2_attn_prompt_fp8<<<dim3((pairs+127)/128,kv_heads,stride-interior),256,98304,stream()>>>(queries,words(k),words(v),biases,final_segment,
            part+size_t(interior)*head_dim,part_ml+interior,heads,kv_heads,z.ring,chunk,interior,stride,attention_scale,z.compressed);
        // The clipped projection can start before the first live query to preserve GEMM
        // segment boundaries. Initialize any such discarded halo even on a fresh workspace.
        const int projected_begin=last_compact?(skip/2048)*2048:0;
        if(projected_begin<skip)CUDA(cudaMemsetAsync(attn+size_t(projected_begin)*q_width,0,
            size_t(skip-projected_begin)*q_width*sizeof(Bf),stream()));
        tf_ink2_merge<<<kept*heads,head_dim,0,stream()>>>(part,part_ml,words(sink+size_t(skip)*heads),words(gate+size_t(skip)*q_width),positions+skip,
            words(attn+size_t(skip)*q_width),heads,0,chunk,0,stride,1);
    }
    void attention(const Layer& l, Visit& z, int start) {
        if (kv8) attention_kv<true>(l, z, start);
        else attention_kv<false>(l, z, start);
    }

    const bool day_kv_ingress=std::getenv("BF_DAY_INGRESS") && std::atoi(std::getenv("BF_DAY_INGRESS"))==1;
    const bool day_rel_vec=std::getenv("BF_DAY_REL_VEC") && std::atoi(std::getenv("BF_DAY_REL_VEC"))==1;
    const int rel_local_slice=std::getenv("BF_REL_LOCAL_SLICE")?std::atoi(std::getenv("BF_REL_LOCAL_SLICE")):0;
    ink2::Seg* rel_slice_segments=nullptr;
    bool run_rel_local(const Layer& l,Visit& z,const Visit& saved,int start){
        if(!rel_local_slice)return false;
        if((rows!=16384 && rows!=14336) || !l.local || z.ring!=shared_local_ring || !mirror_k || !mirror_v ||
           !std::getenv("TF_INKLING_REL_TILE") || !std::getenv("TF_INKLING_LOCAL_PROMPT_MIRROR") ||
           std::atoi(std::getenv("TF_INKLING_LOCAL_PROMPT_MIRROR"))!=1 || !std::getenv("TF_INKLING_LOCAL_SCORE") ||
           std::atoi(std::getenv("TF_INKLING_LOCAL_SCORE"))!=3)return false;
        const int n=rows,visit=int(&saved-visits);
        constexpr int stride=(window-1)/local_chunk+2;
        constexpr int tiles_z=(63/(heads/kv_heads)+window)/local_chunk+2;
        if(!rel_slice_segments)rel_slice_segments=mem.make<ink2::Seg>((batch+63)/64);
        auto segments=[&](int s){
            rel_segment_grid<<<1,256,0,stream()>>>(rel_slice_segments,start,n,s);
        };
        auto calc=[&](int s){
            // All offsets are multiples of 64 rows and have the same 3-head warp grouping.
            if(s<0 || (s && s%64))throw std::logic_error("invalid local attention slice");
            int step=s?s:n;
            if(s)segments(step);
            for(int r=0;r<n;r+=step){
                const int m=std::min(n-r,step);size_t off=size_t(r)*heads;
                if(day_rel_vec && s==1024 && m==1024)
                    day_relative::table<4,1024,256,2,false><<<dim3(m*heads/4,1),256,0,stream()>>>(words(rel)+off*16,words(l.rel_proj),words(tab),m*heads);
                else
                tf_ink2_rel_table_tiled<<<m*heads/4,256,0,stream()>>>(words(rel)+off*16,words(l.rel_proj),words(tab),m*heads);
                auto sg=s?rel_slice_segments+r/step:seg;
                const dim3 grid((m*(heads/kv_heads)+63)/64,kv_heads,tiles_z);
                tf_ink2_prompt_local_mirror<1,3><<<grid,128,0,stream()>>>(words(q)+off*head_dim,words(mirror_k),words(mirror_v),
                    words(tab),sg,tiles,part,part_ml,heads,kv_heads,z.ring,window,local_chunk,stride,attention_scale,z.compressed);
                tf_ink2_merge<<<m*heads,head_dim,0,stream()>>>(part,part_ml,words(sink)+off,words(gate)+off*head_dim,
                    positions+r,words(attn)+off*head_dim,heads,window,local_chunk,0,stride,1);
            }
        };

        if(day_prompt_audit)CUDA(cudaMemcpyAsync(q_raw,attn,size_t(n)*q_width*2,cudaMemcpyDeviceToDevice,stream()));
        calc(rel_local_slice);
        if(day_prompt_audit){
            const size_t count=size_t(n)*q_width;
            unsigned errors=prompt_compare(q_raw,attn,count,false);
            unsigned neg=prompt_compare(q_raw,q_raw,count,true);
            std::fprintf(stderr,"BF_PROMPT_STACK_LOCAL start=%d n=%d visit=%d slice=%d bytes=%zu bad=%u negative=%u\n",
                start,n,visit,rel_local_slice,count*2,errors,neg);
            if(errors||neg!=1)CUDA(cudaMemcpyAsync(attn,q_raw,count*2,cudaMemcpyDeviceToDevice,stream()));
        }
        return true;
    }

    template<bool fp8>
    void attention_kv(const Layer& l, Visit& saved, int start) {
        // A local visit retains only its recent context between calls. Large prompt
        // blocks share one full-size working ring on the model execution stream.
        Visit z=saved;
        const bool large_local=fp8 && compact_local && l.local && rows>inkling_kv::short_ring-window;
        const bool direct=large_local && direct_local && !verifying && rows>=2048 && mirror_k;
        const bool compare=direct && direct_check && &saved==visits+1 && (start==0 || start==32768 || start==98304);
        if(large_local){
            z.ring=shared_local_ring;
            z.compressed=shared_local_cache;
            const int keep=std::min(start,window-1);
            if(keep && direct)inkling_kv::restore_wide<<<dim3((keep*16+255)/256,kv_heads,2),256,0,stream()>>>(
                saved.compressed,z.compressed,words(saved.wide_k),words(saved.wide_v),words(mirror_k),words(mirror_v),z.ring,start-keep,keep);
            if(keep && (!direct || compare))inkling_kv::copy_window<<<dim3((keep*8+255)/256,kv_heads,2),256,0,stream()>>>(
                saved.compressed,saved.ring,z.compressed,z.ring,start-keep,keep);
        }
        static const bool rel_tile = std::getenv("TF_INKLING_REL_TILE") != nullptr;
        static const bool rel_check = std::getenv("TF_INKLING_REL_TILE_CHECK") != nullptr;
        const int trim_query=(trim_final_input && !fuse_projection_now && !fixed_projection_now &&
                              !dense_proof && rel_tile && !rel_check)?final_skip(z):0;
        const int first_projection=(trim_query/2048)*2048;
        const auto attention_projection=[&](const Bf* weights,const Bf* x,Bf* y,int channels,int m){
            const bool eligible=prompt_plans.enabled && !verifying && !fixed_projection_now && !dense_proof &&
                (dense_shapes&15)==15 && (channels==q_width || channels==kv_width) && (m==16384 || m==14336) &&
                (reinterpret_cast<uintptr_t>(x)>=reinterpret_cast<uintptr_t>(y)+size_t(m)*channels*sizeof(Bf) ||
                 reinterpret_cast<uintptr_t>(y)>=reinterpret_cast<uintptr_t>(x)+size_t(m)*width*sizeof(Bf));
            Bf* target=prompt_plans.audit?dense_copy:y;
            if(eligible && prompt_plans.issue(weights,x,target,m,channels,stream())){
                if(prompt_plans.audit){
                    gemm(weights,x,y,channels,width,m);
                    CUDA(cudaMemsetAsync(dense_stats,0,4*sizeof(unsigned),stream()));
                    native_verify_fp4::compare<<<(m*channels+255)/256,256,0,stream()>>>(y,target,m*channels,dense_stats);
                    native_verify_fp4::compare<<<1,32,0,stream()>>>(target,target,32,dense_stats+2,true);
                    unsigned r[4];CUDA(cudaMemcpyAsync(r,dense_stats,sizeof(r),cudaMemcpyDeviceToHost,stream()));CUDA(cudaStreamSynchronize(stream()));
                    if(r[0] || r[1]!=unsigned(m*channels) || r[2]!=1)throw std::runtime_error("prefill plan produced a different projection");
                    std::fprintf(stderr,"BF_PROMPT_LT_PROOF start=%d layer=%td rows=%d n=%d elements=%u\n",start,&l-layers,m,channels,r[1]);
                }
                return;
            }
            gemm(weights,x,y,channels,width,m);
        };
        const auto query_side=[&](const Bf* weights,Bf* out,int channels){
            attention_projection(weights,src[0]+size_t(first_projection)*width,out+size_t(first_projection)*channels,
                                 channels,rows-first_projection);
        };
        const Bf* kn = src[1];
        const Bf* vn = src[2];
        if (fuse_projection_now) {
            const bool shared = kn == src[0] && vn == src[0];
            const int n = shared ? local_qkv : q_side;
            gemm(l.q, src[0], joined_q_side, n, width, rows);
            unpack_q_side<<<dim3((n + 127) / 128, rows), 128, 0, stream()>>>(
                joined_q_side, n, q_raw, rel_raw, gate, sink, k_raw, v_raw);
            if (!shared) {
                gemm(l.k, kn, k_raw, kv_width, width, rows);
                gemm(l.v, vn, v_raw, kv_width, width, rows);
            }
        } else {
            query_side(l.q,q_raw,q_width);
            attention_projection(l.k,kn,k_raw,kv_width,rows);
            attention_projection(l.v,vn,v_raw,kv_width,rows);
            query_side(l.relative,rel_raw,rel_width);
            query_side(l.gate,gate,q_width);
            query_side(l.sink,sink,heads);
        }
        if (l.k_dynamic) gemm(l.k_dynamic, kn, dyn, kv_heads * 4, width, rows);
        convolve_rows(k_raw, l.k_conv, l.k_dynamic ? dyn : nullptr, z.conv, k_after, kv_width);
        if (l.v_dynamic) gemm(l.v_dynamic, vn, dyn, kv_heads * 4, width, rows);
        convolve_rows(v_raw, l.v_conv, l.v_dynamic ? dyn : nullptr, z.conv + 3 * kv_width, v_after, kv_width);
        probe.mark(stream(), Phase::qkvr);
        const bool fused_ingress=day_kv_ingress && fp8 && !compare && !verifying && !trim_query &&
            (rows==16384 || rows==14336) && (direct || !z.wide_k) && heads==24 && kv_heads==8 && head_dim==128;
        if(fused_ingress){
            day_ingress::Sources input{words(q_raw),words(k_after),words(v_after),words(rel_raw),words(l.q_scale),words(l.rel_scale),positions};
            day_ingress::Buffers output{words(q),words(rel),words(saved.wide_k),words(saved.wide_v),
                words(mirror_k),words(mirror_v),saved.compressed,z.compressed};
            constexpr int warps=4;
            day_ingress::prepare<warps,true,true><<<(rows*(heads+kv_heads*2)+warps-1)/warps,32*warps,0,stream()>>>(
                input,output,rows,heads,kv_heads,z.ring,direct?2:0,!l.local,0);
        }else{
        if(trim_query){
        tf_ink2_prep_tail<<<dim3(rows, heads + 2 * kv_heads), 32, 0, stream()>>>(
            words(q_raw), words(k_after), words(v_after), words(rel_raw), words(l.q_scale), words(l.rel_scale),
            positions, seg_id, seg, words(q), words(rel), words(fp8 ? k_raw : z.k), words(fp8 ? v_raw : z.v),
            heads, kv_heads, z.ring, !l.local, 22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, fp8,trim_query);
        }else{
        tf_ink2_prep<<<dim3(rows, heads + 2 * kv_heads), 32, 0, stream()>>>(
            words(q_raw), words(k_after), words(v_after), words(rel_raw), words(l.q_scale), words(l.rel_scale),
            positions, seg_id, seg, words(q), words(rel), words(fp8 ? k_raw : z.k), words(fp8 ? v_raw : z.v),
            heads, kv_heads, z.ring, !l.local, 22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, fp8);
        }
        if constexpr(fp8){
            if(direct)inkling_kv::store_wide<<<dim3(rows,kv_heads,2),head_dim,0,stream()>>>(words(k_raw),words(v_raw),
                saved.compressed,z.compressed,words(saved.wide_k),words(saved.wide_v),words(mirror_k),words(mirror_v),z.ring,start);
            else if(z.wide_k)inkling_kv::store<false,true><<<dim3(rows,kv_heads,2),head_dim,0,stream()>>>(
                words(k_raw),words(v_raw),z.compressed,kv_heads,z.ring,0,positions,0,words(z.wide_k),words(z.wide_v));
            else inkling_kv::store<false><<<dim3(rows,kv_heads,2),head_dim,0,stream()>>>(
                words(k_raw),words(v_raw),z.compressed,kv_heads,z.ring,0,positions);
        }
        }
        if(compare){
            inkling_kv::store<false><<<dim3(rows,kv_heads,2),head_dim,0,stream()>>>(words(k_raw),words(v_raw),z.compressed,kv_heads,z.ring,0,positions);
            const int length=rows+std::min(start,window-1),begin=start+rows-length;
            for(bool inject:{false,true}){
                CUDA(cudaMemsetAsync(direct_errors,0,sizeof(unsigned),stream()));
                inkling_kv::verify_wide<<<dim3((length*16+255)/256,kv_heads,2),256,0,stream()>>>(saved.compressed,z.compressed,
                    words(mirror_k),words(mirror_v),z.ring,begin,length,start+rows,direct_errors,inject);
                unsigned bad=0;CUDA(cudaMemcpyAsync(&bad,direct_errors,sizeof(bad),cudaMemcpyDeviceToHost,stream()));
                CUDA(cudaStreamSynchronize(stream()));
                if(bad!=unsigned(inject))throw std::runtime_error("direct local data or control differs");
            }
            std::fprintf(stderr,"INKLING_DIRECT_CHECK start=%d held_rows=%d exact=1 negative=1\n",start,length);
        }
        if(large_local && !direct){
            const int keep=std::min(rows,saved.ring);
            inkling_kv::copy_window<<<dim3((keep*8+255)/256,kv_heads,2),256,0,stream()>>>(
                z.compressed,z.ring,saved.compressed,saved.ring,start+rows-keep,keep);
        }
        if constexpr(fp8)if(!day_prompt_audit && direct && !trim_query && run_rel_local(l,z,saved,start))goto attention_merged;
        {
        const int query_heads = rows * heads;
        const bool fast_local=tune_local_pair && verifying && fixed_projection_now && fp8 && sliding_wide==2 && compact_local && (rows==4 || rows==5 || rows==6 || rows==7 || rows==8);
        if(fast_local){
            switch(rows){
               case 4:relative_rows<1,64,4,1><<<dim3((query_heads+4-1)/4,1024/64),64,0,stream()>>>(words(rel),words(l.rel_proj),words(tab),query_heads);break;
               case 5:relative_rows<1,256,4,1><<<dim3((query_heads+4-1)/4,1024/256),256,0,stream()>>>(words(rel),words(l.rel_proj),words(tab),query_heads);break;
               case 6:relative_rows<1,256,4,1><<<dim3((query_heads+4-1)/4,1024/256),256,0,stream()>>>(words(rel),words(l.rel_proj),words(tab),query_heads);break;
               case 7:relative_rows<1,256,4,1><<<dim3((query_heads+4-1)/4,1024/256),256,0,stream()>>>(words(rel),words(l.rel_proj),words(tab),query_heads);break;
               case 8:relative_rows<2,128,4,1><<<dim3((query_heads+4-1)/4,1024/128),64,0,stream()>>>(words(rel),words(l.rel_proj),words(tab),query_heads);break;
               default:throw std::logic_error("unknown relative width");
            }
        }else if (rel_tile && !verifying && rows>=64) {
            static_assert(heads % 4 == 0);
            const int h0=trim_query*heads, active_heads=query_heads-h0;
            tf_ink2_rel_table_tiled<<<active_heads / 4, 256, 0, stream()>>>(
                words(rel+size_t(h0)*ink2::kRel),words(l.rel_proj),words(tab+size_t(h0)*ink2::kExtent),active_heads);
            if(trim_query && !last_check && start==0)std::fprintf(stderr,"BF_TAIL_SIDE rows=%d projected=%d query=%d\n",rows,rows-first_projection,rows-trim_query);
            if (rel_check && (start == 32768 || start == 98304)) {
                constexpr int sample_heads = 256;
                const int sample = std::min(sample_heads, query_heads);
                const size_t bytes = size_t(sample) * ink2::kExtent * sizeof(Bf);
                std::vector<unsigned char> actual(bytes), expected(bytes);
                CUDA(cudaMemcpyAsync(actual.data(), tab, bytes, cudaMemcpyDeviceToHost, stream()));
                tf_ink2_rel_table<<<sample, 256, 0, stream()>>>(words(rel), words(l.rel_proj), words(tab));
                CUDA(cudaMemcpyAsync(expected.data(), tab, bytes, cudaMemcpyDeviceToHost, stream()));
                CUDA(cudaStreamSynchronize(stream()));
                if (actual != expected) throw std::runtime_error("relative projection table differs");
                expected.back() ^= 1;
                if (actual == expected) throw std::runtime_error("relative projection negative control failed");
                std::fprintf(stderr, "INKLING_REL_TILE_DIFF start=%d layer=%td bytes=%zu exact=1 negative_control=1\n",
                    start, &l - layers, bytes);
            }
        } else {
            tf_ink2_rel_table<<<query_heads, 256, 0, stream()>>>(words(rel), words(l.rel_proj), words(tab));
        }
        const int last = start + rows - 1;
        const int ntiles = (rows * (heads / kv_heads) + 63) / 64;
        int chunk, stride, subs = 1;
        if (l.local) {
            chunk = local_chunk;
            stride = (window - 1) / chunk + 2;
            constexpr int sliding_tiles = (63 / (heads / kv_heads) + window) / local_chunk + 2;
            if(fp8 && stripes4 && verifying && fixed_projection_now && rows>=2 && rows<=8 && ntiles==1 && heads==24 && kv_heads==8 && head_dim==128 && window==1024 && chunk==256 && (z.ring==9216 || z.ring==17408 || z.ring==inkling_kv::short_ring)){
                const dim3 grid(4*ntiles,kv_heads,sliding_tiles);
                auto launch=[&](int mode){
                    static const int scoring=std::getenv("TF_INKLING_LOCAL_SCORE")?std::atoi(std::getenv("TF_INKLING_LOCAL_SCORE")):0;
                    auto launch_wide=[&](auto kernel){
                        kernel<<<grid,128,0,stream()>>>(words(q),words(z.wide_k),words(z.wide_v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,0,stride,attention_scale,0,z.compressed);
                    };
                    if(mode==2){
                        if(scoring==1)launch_wide(tf_sliding_stripes<4,true,2,1>);
                        else if(scoring==2)launch_wide(tf_sliding_stripes<4,true,2,2>);
                        else if(scoring==3)launch_wide(tf_sliding_stripes<4,true,2,3>);
                        else launch_wide(tf_sliding_stripes<4,true,2>);
                    }
                    else if(mode==1)tf_sliding_stripes<4,true,1><<<grid,128,0,stream()>>>(words(q),words(z.wide_k),words(z.wide_v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,0,stride,attention_scale,0,z.compressed);
                    else tf_sliding_stripes<4,true><<<grid,128,0,stream()>>>(words(q),words(z.k),words(z.v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,0,stride,attention_scale,0,z.compressed);
                };
                bool inspect=sliding_check && !(sliding_seen&(1u<<rows));
                if(inspect){cudaStreamCaptureStatus state;CUDA(cudaStreamIsCapturing(stream(),&state));inspect=state==cudaStreamCaptureStatusNone;}
                auto merged=[&](){
                    tf_ink2_merge<<<rows*heads,head_dim,0,stream()>>>(part,part_ml,words(sink),words(gate),positions,words(attn),heads,window,chunk,0,stride,subs);
                    std::vector<unsigned char> bytes(size_t(rows)*q_width*sizeof(Bf));
                    CUDA(cudaMemcpyAsync(bytes.data(),attn,bytes.size(),cudaMemcpyDeviceToHost,stream()));
                    CUDA(cudaStreamSynchronize(stream()));return bytes;
                };
                std::vector<unsigned char> expected;
                if(inspect){
                    launch(0);expected=merged();
                    CUDA(cudaMemsetAsync(part,0xff,size_t(rows)*heads*stride*head_dim*sizeof(float),stream()));
                    CUDA(cudaMemsetAsync(part_ml,0xff,size_t(rows)*heads*stride*sizeof(float2),stream()));
                }
                if(fast_local && z.ring==inkling_kv::short_ring){
                    switch(rows){
                    case 4:thin_stripes<4,4,1,1,3><<<dim3(4*((rows*3+63)/64),kv_heads,sliding_tiles),128,0,stream()>>>(words(q),words(z.wide_k),words(z.wide_v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,0,stride,attention_scale,0,z.compressed);break;
                    case 5:thin_stripes<4,4,1,1,3><<<dim3(4*((rows*3+63)/64),kv_heads,sliding_tiles),128,0,stream()>>>(words(q),words(z.wide_k),words(z.wide_v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,0,stride,attention_scale,0,z.compressed);break;
                    case 6:thin_stripes<4,3,1,1,3><<<dim3(4*((rows*3+47)/48),kv_heads,sliding_tiles),96,0,stream()>>>(words(q),words(z.wide_k),words(z.wide_v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,0,stride,attention_scale,0,z.compressed);break;
                    case 7:thin_stripes<4,2,1,1,3><<<dim3(4*((rows*3+31)/32),kv_heads,sliding_tiles),64,0,stream()>>>(words(q),words(z.wide_k),words(z.wide_v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,0,stride,attention_scale,0,z.compressed);break;
                    case 8:thin_stripes<4,4,1,1,3><<<dim3(4*((rows*3+63)/64),kv_heads,sliding_tiles),128,0,stream()>>>(words(q),words(z.wide_k),words(z.wide_v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,0,stride,attention_scale,0,z.compressed);break;
                    default:throw std::logic_error("unknown sliding width");
                    }
                    if(!(pair_seen & (1u<<rows))){
                        pair_seen|=1u<<rows;
                        std::fprintf(stderr,"BF_LOCAL_PAIR active rows=%d visits=%td\n",rows,&saved-visits);
                    }
                }else launch(sliding_wide);
                if(inspect){
                    auto result=merged();if(result!=expected)throw std::runtime_error("sliding ring changed attention");
                    expected.front()^=1;if(result==expected)throw std::logic_error("sliding negative control failed");
                    sliding_seen|=1u<<rows;
                    std::fprintf(stderr,"INKLING_SLIDING_RING_CHECK pos=%d rows=%d bytes=%zu exact=1 control=1\n",start,rows,result.size());
                }
                if(!stripes_marked){stripes_marked=true; std::fprintf(stderr,"INKLING_DECODE_DISPATCH component=sliding_pv4 rows=%d chunks=%d ctas=%d verifying=1 fp8=1\n",rows,sliding_tiles,4*ntiles*kv_heads*sliding_tiles);}
            }else if(fp8 && !verifying && rows>=2048 && mirror_k && std::getenv("TF_INKLING_LOCAL_PROMPT_MIRROR")){
                static const int mode=std::atoi(std::getenv("TF_INKLING_LOCAL_PROMPT_MIRROR"));
                static const bool check=std::getenv("TF_INKLING_LOCAL_PROMPT_CHECK")!=nullptr;
                const bool inspect=check && &saved==visits+1 && (start==0 || start==32768 || start==98304);
                const dim3 grid(ntiles,kv_heads,sliding_tiles);
                const int used=std::min(z.ring,last+1);
                if(!direct)inkling_kv::mirror_prefix<<<dim3((used*16+255)/256,kv_heads,2),256,0,stream()>>>(z.compressed,words(mirror_k),words(mirror_v),used,z.ring);
                auto merged=[&](){
                    tf_ink2_merge<<<rows*heads,head_dim,0,stream()>>>(part,part_ml,words(sink),words(gate),positions,words(attn),heads,window,chunk,0,stride,subs);
                    std::vector<unsigned char> bytes(size_t(rows)*q_width*sizeof(Bf));
                    CUDA(cudaMemcpyAsync(bytes.data(),attn,bytes.size(),cudaMemcpyDeviceToHost,stream()));CUDA(cudaStreamSynchronize(stream()));return bytes;
                };
                std::vector<unsigned char> expected;
                if(inspect){
                    tf_ink2_attn<fp8><<<grid,128,0,stream()>>>(words(q),words(z.k),words(z.v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,0,stride,attention_scale,0,z.compressed);
                    expected=merged();
                    CUDA(cudaMemsetAsync(part,0xff,size_t(rows)*heads*stride*head_dim*sizeof(float),stream()));
                    CUDA(cudaMemsetAsync(part_ml,0xff,size_t(rows)*heads*stride*sizeof(float2),stream()));
                }
                auto call=[&](auto kernel){
                    kernel<<<grid,128,0,stream()>>>(words(q),words(mirror_k),words(mirror_v),words(tab),seg,tiles,part,part_ml,heads,kv_heads,z.ring,window,chunk,stride,attention_scale,z.compressed);
                };
                static const int scoring=std::getenv("TF_INKLING_LOCAL_SCORE")?std::atoi(std::getenv("TF_INKLING_LOCAL_SCORE")):0;
                if(mode==1){
                    if(scoring==1)call(tf_ink2_prompt_local_mirror<1,1>);
                    else if(scoring==2)call(tf_ink2_prompt_local_mirror<1,2>);
                    else if(scoring==3)call(tf_ink2_prompt_local_mirror<1,3>);
                    else call(tf_ink2_prompt_local_mirror<1>);
                }
                else if(mode==2)call(tf_ink2_prompt_local_mirror<2>);
                else throw std::invalid_argument("unknown local prefill mirror mode");
                if(inspect){
                    auto actual=merged();if(actual!=expected)throw std::runtime_error("local prompt attention differs");
                    expected.back()^=1;if(actual==expected)throw std::logic_error("local prefill negative control failed");
                    std::fprintf(stderr,"INKLING_LOCAL_PROMPT_MIRROR mode=%d start=%d bytes=%zu exact=1 negative=1\n",mode,start,actual.size());
                }
            }else
            tf_ink2_attn<fp8><<<dim3(ntiles, kv_heads, sliding_tiles), 128, 0, stream()>>>(
                words(q), words(z.k), words(z.v), words(tab), seg, tiles, part, part_ml, heads, kv_heads,
                z.ring, window, chunk, 0, stride, attention_scale, 0, z.compressed);
        } else if (rows <= rows_per_decode_split) {
            chunk = global_chunk;
            subs = chunk / global_sub;
            stride = (last / chunk + 1) * subs;
#ifdef TF_OPT_ATTN_DECODE
            if constexpr (fp8) {
                static const bool compact = std::getenv("BF_COMPACT_ATTN_KEYS") != nullptr;
                static const bool recent_first = std::getenv("BF_ATTN_RECENT_FIRST") != nullptr;
                const auto grid = dim3(ntiles, kv_heads, stride);
                auto run = [&](auto kernel) {
                    kernel<<<grid, 128, 0, stream()>>>(words(q), words(z.k), words(z.v), words(tab), seg, tiles,
                        part, part_ml, heads, kv_heads, z.ring, 0, chunk, 0, stride, attention_scale, 1, z.compressed);
                };
                // Grid bucket and row count are both part of the CUDA Graph cache key.
                if(verifying && rows>8 && rows<=16 && heads==24 && kv_heads==8 && z.ring==131072 &&
                   stride==128 && ntiles==1 && chunk==16384){
                    large_scheduled<2,1,false,128,3><<<grid,128,0,stream()>>>(words(q),nullptr,nullptr,words(tab),seg,tiles,
                        part,part_ml,heads,kv_heads,z.ring,0,chunk,352,stride,attention_scale,1,z.compressed);
                    chunk_merge<2><<<rows*heads,512,0,stream()>>>(part,part_ml,words(sink),words(gate),positions,words(attn),heads);
                    goto attention_merged;
                }
                if (compact && verifying && ntiles == 1 && (last / chunk) == 7 && rows >= 2) {
                    if (recent_first && stride == 128 && z.ring == 131072 && rows <= 8) {

                        static const bool width_policy = std::getenv("BF_D2_WIDTH_ATTENTION") != nullptr;
                        if (width_policy && heads == 24 && kv_heads == 8 && chunk == 16384) {
                            auto selected = [&](auto kernel, int threads, int schedule) {
                                kernel<<<grid, threads, 0, stream()>>>(words(q), nullptr, nullptr, words(tab), seg, tiles,
                                    part, part_ml, heads, kv_heads, z.ring, 0, chunk, schedule, stride, attention_scale, 1, z.compressed);
                            };
                            switch (rows) {
                                case 2: selected(warp_scheduled<64,0,3>, 64, 96); break;
                                case 3: selected(scheduled<1,2>, 128, 96); break;
                                case 4: selected(recent_scheduled<2,1,false,64,3>, 64, 96); break;
                                case 5: selected(recent_scheduled<2,2,false,128,3>, 128, 96); break;
                                case 6: selected(recent_scheduled<2,1,false,64,3>, 64, 480); break;
                                case 7: selected(recent_scheduled<2,2,false,128,3>, 128, 480); break;
                                case 8: selected(recent_scheduled<2,1,false,64,3>, 64, 96); break;
                            }
                            chunk_merge<2><<<rows * heads, 512, 0, stream()>>>(part, part_ml, words(sink), words(gate), positions, words(attn), heads);
                            if(std::getenv("BF_D2_WIDTH_DIAGNOSTIC"))std::fprintf(stderr,"D2_WIDTH_CAPTURE rows=%d visit=%td\n",rows,&l-layers);
                            goto attention_merged;
                        }
                        if (rows * (heads / kv_heads) > 16) run(tf_ink2_compact_keys<3, true>);
                        else run(tf_ink2_compact_keys<1, true>);
                    } else if (rows * (heads / kv_heads) > 16) run(tf_ink2_compact_keys<3>);
                    else run(tf_ink2_compact_keys<1>);
                } else run(tf_ink2_attn_decode);
            } else
#endif
            tf_ink2_attn<fp8><<<dim3(ntiles, kv_heads, stride), 128, 0, stream()>>>(
                words(q), words(z.k), words(z.v), words(tab), seg, tiles, part, part_ml, heads, kv_heads,
                z.ring, 0, chunk, 0, stride, attention_scale, 1, z.compressed);
        } else {
            chunk = global_chunk;
            stride = last / chunk + 1;
            const int n = (rows * (heads / kv_heads) + 127) / 128;
            if constexpr (fp8) {
                Bf* prompt_k = z.k;
                Bf* prompt_v = z.v;
                int interior = 0;
#ifdef TF_OPT_KV_MIRROR
                const int used = last + 1;
                inkling_kv::mirror_prefix<<<dim3((used * 16 + 255) / 256, kv_heads, 2), 256, 0, stream()>>>(
                    z.compressed, words(mirror_k), words(mirror_v), used, z.ring);
                prompt_k = mirror_k;
                prompt_v = mirror_v;
                // All query lanes exist and every key in this prefix is beyond
                // the learned relative-bias table for even the first query.
                if ((rows * (heads / kv_heads)) % ink2p::kPairs == 0 && start >= ink2p::kExtent)
                    interior = std::min((start - ink2p::kExtent + 1) / chunk, z.ring / chunk);
                static const bool compact_attention = std::getenv("TF_INKLING_PROMPT_INTERIOR_4W") != nullptr;
                static const bool overlap = std::getenv("TF_INKLING_PROMPT_INTERIOR_OVERLAP") != nullptr;
                static const bool check = std::getenv("TF_INKLING_PROMPT_INTERIOR_CHECK") != nullptr;
                if(int skip=final_skip(z)){
                    attend_final_suffix(z,start,skip,chunk,stride,prompt_k,prompt_v);
                    goto attention_merged;
                }
                if (interior > 0) {
                    auto incumbent = [&] {
                        tf_ink2_attn_prompt_interior<<<dim3(n, kv_heads, interior), 256, 98304, stream()>>>(
                            words(q), words(prompt_k), words(prompt_v), words(tab), reinterpret_cast<const ink2p::Seg*>(seg),
                            part, part_ml, heads, kv_heads, z.ring, chunk, 0, stride, attention_scale, z.compressed);
                    };
                    if (check && (compact_attention || overlap) && (start == 32768 || start == 98304)) {
                        constexpr size_t query_rows = 64;
                        const size_t height = query_rows * heads;
                        const size_t pitch_o = interior * head_dim * sizeof(float);
                        const size_t pitch_ml = interior * sizeof(float2);
                        const size_t sample_bytes = height * (pitch_o + pitch_ml);
                        auto read_sample = [&] {
                            std::vector<unsigned char> result(2 * sample_bytes);
                            for (size_t i = 0; i < 2; ++i) {
                                const size_t offset = (i ? rows - query_rows : 0) * heads * stride;
                                auto* host = result.data() + i * sample_bytes;
                                CUDA(cudaMemcpy2DAsync(host, pitch_o, part + offset * head_dim,
                                    stride * head_dim * sizeof(float), pitch_o, height, cudaMemcpyDeviceToHost, stream()));
                                CUDA(cudaMemcpy2DAsync(host + height * pitch_o, pitch_ml, part_ml + offset,
                                    stride * sizeof(float2), pitch_ml, height, cudaMemcpyDeviceToHost, stream()));
                            }
                            CUDA(cudaStreamSynchronize(stream()));
                            return result;
                        };
                        incumbent();
                        auto expected = read_sample();
                        run_interior_candidate(n, interior, chunk, stride, prompt_k, prompt_v, z, overlap);
                        const auto actual = read_sample();
                        if (expected != actual) throw std::runtime_error("prefill attention partials differ");
                        expected.back() ^= 1;
                        if (expected == actual) throw std::runtime_error("prefill attention negative control failed");
                        std::fprintf(stderr, "INKLING_PREFILL_INTERIOR_DIFF variant=%s start=%d layer=%td bytes=%zu exact=1 negative_control=1\n",
                            overlap ? "overlap" : "4w", start, &l - layers, actual.size());
                    } else if (compact_attention || overlap) {
                        run_interior_candidate(n, interior, chunk, stride, prompt_k, prompt_v, z, overlap);
                    } else {
                        incumbent();
                    }
                }
#endif
                static const bool diagonal=std::getenv("TF_INKLING_PREFILL_DIAGONAL")!=nullptr;
                static const bool diag_check=std::getenv("TF_INKLING_DIAGONAL_CHECK")!=nullptr;
                auto general=[&](){
                    tf_ink2_attn_prompt_fp8<<<dim3(n, kv_heads, stride - interior), 256, 98304, stream()>>>(
                    words(q), words(prompt_k), words(prompt_v), words(tab), reinterpret_cast<const ink2p::Seg*>(seg),
                    part + size_t(interior) * head_dim, part_ml + interior, heads, kv_heads, z.ring, chunk, interior, stride, attention_scale, z.compressed);
                };
                const bool use_edges=tuned_edges && !diagonal && prompt_k==mirror_k && prompt_v==mirror_v &&
                    heads==24 && kv_heads==8 && z.ring==131072 && chunk==16384 && rows>=2048 &&
                    rows%128==0 && start%chunk==0 && stride-interior>=1 && stride-interior<=2;
                if(use_edges){
                    const int columns=stride-interior;
                    const size_t height=size_t(rows)*heads;
                    const auto edge_grid=dim3((rows*(heads/kv_heads)+63)/64,kv_heads,columns);
                    const auto launch_edge=[&]{
                        edge_prompt<4,true,true,1><<<edge_grid,128,32768,stream()>>>(words(q),words(prompt_k),words(prompt_v),words(tab),
                            reinterpret_cast<const ink2p::Seg*>(seg),part+size_t(interior)*head_dim,part_ml+interior,
                            heads,kv_heads,z.ring,chunk,interior,stride,attention_scale,z.compressed);
                    };
                    const unsigned mark=1u<<(start/chunk);
                    if(!(edge_logged&mark)){edge_logged|=mark;std::fprintf(stderr,"BF_EDGE_ACTIVE start=%d rows=%d cols=%d\n",start,rows,columns);}
                    if(audit_edges && (&l-layers)==5){
                        const size_t o=size_t(columns)*head_dim*sizeof(float),m=size_t(columns)*sizeof(float2);
                        auto inspect=[&](bool trial){
                            CUDA(cudaMemset2DAsync(part+size_t(interior)*head_dim,size_t(stride)*head_dim*sizeof(float),0x7b,o,height,stream()));
                            CUDA(cudaMemset2DAsync(part_ml+interior,size_t(stride)*sizeof(float2),0x7b,m,height,stream()));
                            if(trial)launch_edge();else general();
                            std::vector<unsigned char> bytes(height*(o+m));
                            CUDA(cudaMemcpy2DAsync(bytes.data(),o,part+size_t(interior)*head_dim,size_t(stride)*head_dim*sizeof(float),o,height,cudaMemcpyDeviceToHost,stream()));
                            CUDA(cudaMemcpy2DAsync(bytes.data()+height*o,m,part_ml+interior,size_t(stride)*sizeof(float2),m,height,cudaMemcpyDeviceToHost,stream()));
                            CUDA(cudaStreamSynchronize(stream()));
                            return bytes;
                        };
                        auto reference=inspect(false);
                        const auto candidate=inspect(true);
                        const auto it=std::mismatch(reference.begin(),reference.end(),candidate.begin()).first;
                        if(it!=reference.end()){
                            std::fprintf(stderr,"BF_EDGE_DIFF start=%d offset=%zu\n",start,size_t(it-reference.begin()));
                            throw std::runtime_error("prompt edge state differs");
                        }
                        reference[reference.size()/2]^=1;
                        if(candidate==reference)throw std::runtime_error("prompt edge negative control failed");
                        std::fprintf(stderr,"BF_EDGE_CHECK start=%d rows=%d bytes=%zu exact=1 negative=1\n",start,rows,candidate.size());
                    }else launch_edge();
                }else if(diagonal && prompt_k && prompt_v && rows>=2048){
                    const bool inspect=diag_check && (&l-layers)==5 && (start==0 || start==32768 || start==98304);
                    auto merged=[&](){
                        tf_ink2_merge<<<rows*heads,head_dim,0,stream()>>>(part,part_ml,words(sink),words(gate),positions,words(attn),heads,0,chunk,0,stride,subs);
                        std::vector<unsigned char> bytes(size_t(rows)*q_width*sizeof(Bf));
                        CUDA(cudaMemcpyAsync(bytes.data(),attn,bytes.size(),cudaMemcpyDeviceToHost,stream()));
                        CUDA(cudaStreamSynchronize(stream()));return bytes;
                    };
                    std::vector<unsigned char> expected;
                    if(inspect){
                        general();expected=merged();
                        // Poison only the trailing columns. A candidate that misses a live tile
                        // must not inherit the stock partial from the first pass.
                        const size_t h=size_t(rows)*heads, ncol=stride-interior;
                        CUDA(cudaMemset2DAsync(part+size_t(interior)*head_dim,size_t(stride)*head_dim*sizeof(float),
                            0xff,ncol*head_dim*sizeof(float),h,stream()));
                        CUDA(cudaMemset2DAsync(part_ml+interior,size_t(stride)*sizeof(float2),
                            0xff,ncol*sizeof(float2),h,stream()));
                    }
                    const dim3 edges(n,kv_heads,stride-interior),old_keys((rows*(heads/kv_heads)+63)/64,kv_heads,stride-interior);
                    auto* o=part+size_t(interior)*head_dim;auto* ml=part_ml+interior;
                    auto* segment=reinterpret_cast<const ink2p::Seg*>(seg);
                    prompt_diagonal<false><<<edges,256,98304,stream()>>>(words(q),words(prompt_k),words(prompt_v),words(tab),segment,
                        o,ml,heads,kv_heads,z.ring,chunk,interior,stride,attention_scale,z.compressed);
                    prompt_diagonal<true><<<old_keys,128,32768,stream()>>>(words(q),words(prompt_k),words(prompt_v),words(tab),segment,
                        o,ml,heads,kv_heads,z.ring,chunk,interior,stride,attention_scale,z.compressed);
                    if(inspect){
                        const auto candidate=merged();
                        const auto diff=std::mismatch(expected.begin(),expected.end(),candidate.begin());
                        if(diff.first!=expected.end()){std::fprintf(stderr,"INKLING_DIAGONAL_DIFF start=%d byte=%zu\n",start,size_t(diff.first-expected.begin()));throw std::runtime_error("diagonal attention differs");}
                        expected.back()^=1;if(expected==candidate)throw std::logic_error("diagonal control failed");
                        std::fprintf(stderr,"INKLING_DIAGONAL_CHECK start=%d layer=%td bytes=%zu exact=1 control=1\n",start,&l-layers,candidate.size());
                        goto attention_merged;
                    }
                }else general();
            } else tf_ink2_attn_prompt<<<dim3(n, kv_heads, stride), 256, 98304, stream()>>>(
                words(q), words(z.k), words(z.v), words(tab), reinterpret_cast<const ink2p::Seg*>(seg),
                part, part_ml, heads, kv_heads, z.ring, chunk, 0, stride, attention_scale);
        }
        tf_ink2_merge<<<rows * heads, head_dim, 0, stream()>>>(
            part, part_ml, words(sink), words(gate), positions, words(attn), heads,
            l.local ? window : 0, chunk, 0, stride, subs);
        }
        attention_merged:
        if constexpr(fp8)if(day_prompt_audit && direct && !trim_query)run_rel_local(l,z,saved,start);
        // gemm() dispatches the canonical prompt in segments of 2048, including a final
        // short segment. Preserve those exact boundaries after dropping dead query rows.
        const int trim=last_compact?(final_skip(z)/2048)*2048:0;
        if(trim){
            // The attention history was already committed for every position. The remaining output
            // projection and finite convolutions consume this suffix only.
            rows-=trim;attn+=size_t(trim)*q_width;cur+=size_t(trim)*width;
        }
        probe.mark(stream(), l.local ? Phase::local_attention : Phase::global_attention);
        sample_final("attention",attn,q_width*sizeof(Bf));
        gemm(l.output, attn, attn_raw, width, q_width, rows);
        sample_final("attention_projection",attn_raw,width*sizeof(Bf));
        if(fuse_residual && (&l-layers)%6!=0)
            finish_residual(attn_raw,l.attn_conv,z.conv+6*kv_width);
        else
            convolve_rows(attn_raw, l.attn_conv, nullptr, z.conv + 6 * kv_width, mlp, width);
        probe.mark(stream(), Phase::attention_output);
    }

    template<bool fp4, bool gate_up>
    void packed_projection(const Layer& l, dim3 grid) {
        constexpr unsigned bit = (fp4 ? 1u : 4u) * (gate_up ? 1u : 2u);
        const Packed w = gate_up ? l.up : l.down;
        const Bf* x = gate_up ? src[0] : acts;
        const float* maxima = gate_up ? input_amax : hidden_amax;
        if (route_cache_mask & bit) {
            expert_matrix<fp4, gate_up, true, true><<<grid, 128, 0, stream()>>>(
                w, x, counts, destinations, tasks, n_tasks, rows, maxima, route_weights, acts, down);
            if (!(route_cache_seen & bit)) {
                route_cache_seen |= bit;
                std::fprintf(stderr, "INKLING_PREFILL_CACHE_ROUTES bit=%u rows=%d\n", bit, rows);
            }
        } else {
            expert_matrix<fp4, gate_up, true><<<grid, 128, 0, stream()>>>(
                w, x, counts, destinations, tasks, n_tasks, rows, maxima, route_weights, acts, down);
        }
    }

    template<bool gate_up>
    void run_routed_projection(const Layer& l, dim3 grid,w13::Buffers& v,bool link) {
        static_assert(TF_OPT_PREFILL_BF16_DOWN, "routed W2 writes BF16");
        constexpr int k=gate_up ? width : mid, cols=gate_up ? mid : width;
        const int physical=int(&l-layers);
        auto& g=gate_up ? native_up : native_down;
        const Packed& w=gate_up ? l.up : l.down;
        const float* maxima=gate_up ? input_amax : hidden_amax;
        const Bf* x=gate_up ? src[0] : acts;
        Bf* out=gate_up ? acts : reinterpret_cast<Bf*>(down);
        const char* name=gate_up ? "W13" : "W2";
        // DOWN reuses the activation table for GEMM output after small experts read x.
        // The instrumented control must read the original x before that reuse.
        w13::plan<<<1,experts,0,stream()>>>(counts,g.threshold,v.big,v.small,v.totals);
        if constexpr(!gate_up){
            if(link){
                v.x=v.next_codes;
                v.sx=v.next_scales;
                if(check_native_up){
                    CUDA(cudaMemcpyAsync(native_max_copy,hidden_amax,size_t(rows)*top*sizeof(float),cudaMemcpyDeviceToDevice,stream()));
                    quantize_expert_rows<true,mid><<<rows*top,128,0,stream()>>>(acts,acts,hidden_amax);
                    CUDA(cudaMemsetAsync(native_diff,0,sizeof(unsigned),stream()));
                    w13::compare_routed_max<<<v.capacity,128,0,stream()>>>(native_max_copy,hidden_amax,v.big,v.totals,
                        destinations,counts,rows,native_diff);
                    unsigned different=0;
                    CUDA(cudaMemcpyAsync(&different,native_diff,sizeof(different),cudaMemcpyDeviceToHost,stream()));
                    CUDA(cudaStreamSynchronize(stream()));
                    if(different) throw std::runtime_error("linked FFN maximum differs from stock");
                }else if(!live_grid || tiles_small)
                    w13::quantize_small_down<<<(live_grid ? tiles_small : v.capacity)*w13::tile,128,0,stream()>>>(acts,hidden_amax,v.small,
                        v.totals,destinations,counts,rows);
            }
        }
        if(check_native_up){
            expert_matrix<true,gate_up,true,true><<<grid,128,0,stream()>>>(w,x,counts,destinations,
                tasks,n_tasks,rows,maxima,route_weights,native_reference,reinterpret_cast<float*>(native_reference));
        }
        if(scales_folded) v.sw=const_cast<u8*>(w.scale);
        else w13::swizzle_weights<k><<<experts*width*(k/64)/256,256,0,stream()>>>(w.scale,v.sw);
        if(day_gather && gate_up) day_pack::gather<64,4><<<(v.capacity*w13::tile+3)/4,256,0,stream()>>>(
            reinterpret_cast<const uint4*>(v.codes),v.source_sf,destinations,counts,rows,v.big,v.totals,reinterpret_cast<uint4*>(v.x),v.sx);
        else if(gate_up || !link) w13::gather<k><<<v.capacity*w13::tile,128,0,stream()>>>(reinterpret_cast<const uint4*>(v.codes),
            v.source_sf,destinations,counts,rows,v.big,v.totals,reinterpret_cast<uint4*>(v.x),v.sx);
        if(live_grid && gate_up){
            CUDA(cudaEventSynchronize(native_up.ready));
            tiles_big=0; tiles_small=0;
            for(int e=0;e<experts;++e){
                const int n=native_up.host_counts[e];
                if (n<0 || n>rows) throw std::runtime_error("invalid expert count");
                (n>=g.threshold ? tiles_big : tiles_small)+=(n+w13::tile-1)/w13::tile;
            }
            if(tiles_big+tiles_small>v.capacity) throw std::runtime_error("invalid route tile count");
        }
        if(scales_folded && tiles_small)throw std::logic_error("linear scale consumer in folded layout");
        if(!live_grid || tiles_small){
            const dim3 small_grid(grid.x,live_grid ? unsigned(tiles_small) : grid.y);
            expert_matrix<true,gate_up,true,true><<<small_grid,128,0,stream()>>>(w,x,counts,destinations,
                v.small,v.totals+1,rows,maxima,route_weights,acts,down);
        }
        g.multiply(w,v,stream(),counts,(gate_up && !live_grid) ? nullptr : native_up.host_counts,rows,physical);
        const int big_rows=(live_grid ? tiles_big : v.capacity)*w13::tile;
        if constexpr (!gate_up) {
            if(compact_combine && live_grid && !check_native_up){
                if(tiles_big) w13::index_down<<<tiles_big,128,0,stream()>>>(v.big, tiles_big, true,
                    destinations, counts, rows, maxima, w.amax, w.inverse_denominator, combine_index, combine_scales);
                if(tiles_small) w13::index_down<<<tiles_small,128,0,stream()>>>(v.small, tiles_small, false,
                    destinations, counts, rows, maxima, w.amax, w.inverse_denominator, combine_index, combine_scales);
                combine_ready=true;
            }
        }
        if(big_rows && gate_up && link){
            if(check_native_up) w13::link_down<true><<<big_rows,128,0,stream()>>>(v.y,v.big,v.totals,
                destinations,counts,rows,maxima,w.amax,w.inverse_denominator,route_weights,acts,hidden_amax,v.next_codes,v.next_scales);
            else w13::link_down<false><<<big_rows,128,0,stream()>>>(v.y,v.big,v.totals,
                destinations,counts,rows,maxima,w.amax,w.inverse_denominator,route_weights,acts,hidden_amax,v.next_codes,v.next_scales);
        }else if(big_rows && (gate_up || !combine_ready || combine_check)) w13::finish<gate_up><<<big_rows*((cols/4+127)/128),128,0,stream()>>>(v.y,v.big,
            v.totals,destinations,counts,rows,maxima,w.amax,w.inverse_denominator,route_weights,out);
        if(!(native_seen&(1u<<physical))){
            std::fprintf(stderr,"INKLING_%s_NATIVE layer=%d rows=%d threshold=%d linked=%d live_grid=%d\n",name,physical,rows,g.threshold,int(link),int(live_grid));
            if(!native_down.handle || !gate_up) native_seen|=1u<<physical;
        }
        if(check_native_up){
            const size_t elements=size_t(rows)*top*cols;
            // Inject one bit only inside the comparator to exercise the diagnostic itself.
            if(!comparison_checked){
                CUDA(cudaMemsetAsync(native_diff,0,sizeof(unsigned),stream()));
                w13::compare<<<1,32,0,stream()>>>(words(native_reference),words(native_reference),32,native_diff,true);
                unsigned injected=0;
                CUDA(cudaMemcpyAsync(&injected,native_diff,sizeof(injected),cudaMemcpyDeviceToHost,stream()));
                CUDA(cudaStreamSynchronize(stream()));
                if(injected!=1) throw std::runtime_error("routed FFN comparator missed injected difference");
                comparison_checked=true;
            }
            CUDA(cudaMemsetAsync(native_diff,0,sizeof(unsigned),stream()));
            w13::compare<<<(elements+255)/256,256,0,stream()>>>(words(native_reference),words(out),elements,native_diff);
            unsigned different=0;
            CUDA(cudaMemcpyAsync(&different,native_diff,sizeof(different),cudaMemcpyDeviceToHost,stream()));
            CUDA(cudaStreamSynchronize(stream()));
            std::fprintf(stderr,"INKLING_%s_PARITY layer=%d rows=%d diff=%u elements=%zu\n",name,physical,rows,different,elements);
            if(different) throw std::runtime_error("routed FFN bit mismatch");
        }
    }

    template<bool fp4, bool up>
    void verify_projection(Packed w,const Bf* input,const float* maxval,float* output){
        const dim3 original_grid(rows*top*8,width/32);
        if(!multi_rows || check_multi){
            expert_verify<fp4,up><<<original_grid,128,0,stream()>>>(w,input,ids,maxval,verify_expert_groups,
                check_multi ? multi_ref : output);
        }
        if(!multi_rows) return;
        const dim3 grid(rows*top*8,(width+32*multi_rows-1)/(32*multi_rows));
        if(multi_rows==2)expert_verify_multi<fp4,up,2><<<grid,128,0,stream()>>>(w,input,ids,maxval,verify_expert_groups,output);
        else expert_verify_multi<fp4,up,4><<<grid,128,0,stream()>>>(w,input,ids,maxval,verify_expert_groups,output);
        if(check_multi){
            int n=rows*top*width;
            compare_residual_bits<<<(n+255)/256,256,0,stream()>>>(multi_ref,output,n,multi_diff);
        }
    }
    template<bool up> void mx_projection(const Layer& l,dim3 grid){
        static_assert(TF_OPT_PREFILL_BF16_DOWN && mid*2==width);
        const int n=rows*top*(up?mid:width);
        const int physical=int(&l-layers);
        const int size_class=rows==batch?0:(rows>=8192?1:2);
        const bool proof=mx_check && !mx_seen[physical][up][size_class];
        Bf* output=up?acts:reinterpret_cast<Bf*>(down);
        // DOWN occupies the first half of the FP32 allocation when stored in BF16.
        Bf* candidate=proof?(reinterpret_cast<Bf*>(part)+(up?0:n)):output;
        if(proof){
            packed_projection<false,up>(l,grid);
            CUDA(cudaMemsetAsync(candidate,0xff,size_t(n)*sizeof(Bf),stream()));
        }
        native_verify_fp4::mx_expert_tiles<up,16><<<grid,128,0,stream()>>>(
            up?l.up:l.down,mx_codes,mx_scales,counts,destinations,tasks,n_tasks,route_weights,rows,candidate);
        if(proof){
            CUDA(cudaMemsetAsync(mx_stats,0,4*sizeof(unsigned),stream()));
            native_verify_fp4::compare<<<(n+255)/256,256,0,stream()>>>(output,candidate,n,mx_stats);
            native_verify_fp4::compare<<<1,32,0,stream()>>>(output,output,32,mx_stats+2,true);
            unsigned st[4];CUDA(cudaMemcpyAsync(st,mx_stats,sizeof(st),cudaMemcpyDeviceToHost,stream()));
            CUDA(cudaStreamSynchronize(stream()));
            std::fprintf(stderr,"INKLING_MX_EXPERT layer=%d up=%d rows=%d elements=%u mismatch=%u negative=%u\n",physical,int(up),rows,st[1],st[0],st[2]);
            if(st[0] || st[1]!=unsigned(n) || st[2]!=1)throw std::runtime_error("MX expert raw output mismatch");
            CUDA(cudaMemcpyAsync(output,candidate,size_t(n)*sizeof(Bf),cudaMemcpyDeviceToDevice,stream()));
            mx_seen[physical][up][size_class]=true;
        }
    }

    template<bool fp4> void experts_forward(const Layer& l,bool front_ready=false) {
        const int physical=int(&l-layers);
        const bool mx=!fp4 && !verifying && packed_prefill && rows>=2048;
        const bool mx_up=mx && (mx_mask&1),mx_down=mx && (mx_mask&2);
        const bool use_native=fp4 && rows>=8192 && !verifying && packed_prefill && (route_cache_mask&1)
            && (native_mask&(1u<<physical));
        const bool link=use_native && link_ffn && native_down.handle && (route_cache_mask&2)
            && w13::Buffers(part,rows).can_link && w13::Buffers(part,rows,tab).can_link;
        const bool measure=stage_times && packed_prefill && physical==0 && rows>=8192 && !verifying;
        cudaEvent_t start=nullptr,after_up=nullptr,end=nullptr;
        if(measure){
            CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&after_up)); CUDA(cudaEventCreate(&end));
            CUDA(cudaEventRecord(start,stream()));
        }
        const bool verify_fp4 = fp4 && verifying && native_verify;
        if (verify_fp4) {
            CUDA(cudaMemsetAsync(n_tasks, 0, sizeof(int), stream()));
            expert_tasks<<<1, experts, 0, stream()>>>(counts, tasks, n_tasks, 8);
            quantize_w13_input<<<rows, 128, 0, stream()>>>(src[0], input_amax, verify_fp4_codes, verify_fp4_scales);
            if (!native_verify_diag) {
                const dim3 tile_grid(width / 64, rows * top);
                native_verify_fp4::project<true><<<tile_grid, 128, 0, stream()>>>(l.up, verify_fp4_codes,
                    verify_fp4_scales, input_amax, tasks, n_tasks, counts, destinations, route_weights, rows, acts, nullptr);
                quantize_w13_input<mid><<<rows * top, 128, 0, stream()>>>(acts, hidden_amax, verify_fp4_codes, verify_fp4_scales);
                native_verify_fp4::project<false><<<tile_grid, 128, 0, stream()>>>(l.down, verify_fp4_codes,
                    verify_fp4_scales, hidden_amax, tasks, n_tasks, counts, destinations, route_weights, rows, nullptr, down);
                return;
            }
        } else if(use_native){
            w13::Buffers v(part,rows);
            native_up.read_counts(counts,stream());
            quantize_w13_input<<<rows,128,0,stream()>>>(src[0],input_amax,v.codes,v.source_sf);
        }else if(mx_up){
            if(mx_check)pack_mx8_input<width,true><<<rows,128,0,stream()>>>(src[0],mx_codes,mx_scales);
            else pack_mx8_input<width,false><<<rows,128,0,stream()>>>(src[0],mx_codes,mx_scales);
        }else if(!front_ready)quantize_expert_rows<fp4, width><<<rows, 128, 0, stream()>>>(src[0], src[0], input_amax);
        if (rows == 1 || verifying) {
            const dim3 grid((width + 3) / 4, rows * top);
#ifdef TF_INKLING_VERIFY_TUNING
            if (verifying && paired_experts) {
                if(rows>8)plan_wide_verify<<<1,128,0,stream()>>>(ids,rows*top,verify_expert_groups);
                else if(!front_ready)plan_verify_experts<<<1, 64, 0, stream()>>>(ids, rows * top, verify_expert_groups);
                if(gate_epilogue && multi_rows==2 && !verify_fp4 && !check_multi){
                    const dim3 tiled(rows*top*8,(width+63)/64);
                    expert_verify_gate<fp4><<<tiled,128,0,stream()>>>(l.up,src[0],ids,input_amax,verify_expert_groups,route_weights,acts);
                    if(gate_proof){
                        verify_projection<fp4,true>(l.up,src[0],input_amax,vector_up);
                        activate<<<dim3((mid+127)/128,rows*top),128,0,stream()>>>(vector_up,route_weights,raw_gate_ref);
                        const int n=rows*top*mid;
                        native_verify_fp4::compare<<<(n+255)/256,256,0,stream()>>>(raw_gate_ref,acts,n,gate_stats);
                        activate_quantize_verify<fp4><<<rows*top,128,0,stream()>>>(vector_up,route_weights,raw_gate_ref,max_gate_ref);
                    }
                }else verify_projection<fp4,true>(l.up,src[0],input_amax,vector_up);
            } else
#endif
            {
                expert_vector<fp4, true><<<grid, 128, 0, stream()>>>(l.up, src[0], ids, input_amax, vector_up);
            }
#ifdef TF_INKLING_VERIFY_TUNING
            if (verify_fp4) {
                const dim3 tile_grid(width / 64, rows * top);
                native_verify_fp4::project<true><<<tile_grid, 128, 0, stream()>>>(l.up, verify_fp4_codes,
                    verify_fp4_scales, input_amax, tasks, n_tasks, counts, destinations, route_weights, rows,
                    verify_native_acts, nullptr);
                activate<<<dim3((mid + 127) / 128, rows * top), 128, 0, stream()>>>(vector_up, route_weights, acts);
                const int elements = rows * top * mid;
                native_verify_fp4::compare<<<(elements + 255) / 256, 256, 0, stream()>>>(
                    acts, verify_native_acts, elements, verify_fp4_stats);
                quantize_w13_input<mid><<<rows * top, 128, 0, stream()>>>(acts, hidden_amax, verify_fp4_codes, verify_fp4_scales);
            } else if (verifying && gate_epilogue && paired_experts && multi_rows==2 && !check_multi) {
                quantize_expert_rows<fp4,mid><<<rows*top,128,0,stream()>>>(acts,acts,hidden_amax);
                if(gate_proof){
                    const int n=rows*top*mid;
                    native_verify_fp4::compare<<<(n+255)/256,256,0,stream()>>>(raw_gate_ref,acts,n,gate_stats+2);
                    if constexpr(fp4)
                        native_verify_fp4::compare<<<1,128,0,stream()>>>(max_gate_ref,hidden_amax,rows*top,gate_stats+4);
                    w13::compare<<<1,32,0,stream()>>>(words(acts),words(acts),32,gate_stats+6,true);
                }
            } else if (verifying && fused_expert_activation) {
                activate_quantize_verify<fp4><<<rows * top, 128, 0, stream()>>>(vector_up, route_weights, acts, hidden_amax);
            } else
#endif
            {
                activate<<<dim3((mid + 127) / 128, rows * top), 128, 0, stream()>>>(vector_up, route_weights, acts);
                quantize_expert_rows<fp4, mid><<<rows * top, 128, 0, stream()>>>(acts, acts, hidden_amax);
            }
#ifdef TF_INKLING_VERIFY_TUNING
            if (verifying && paired_experts) {
                verify_projection<fp4,false>(l.down,acts,hidden_amax,down);
            } else
#endif
            {
                expert_vector<fp4, false><<<grid, 128, 0, stream()>>>(l.down, acts, ids, hidden_amax, down);
            }
            if (verify_fp4) {
                const dim3 tile_grid(width / 64, rows * top);
                native_verify_fp4::project<false><<<tile_grid, 128, 0, stream()>>>(l.down, verify_fp4_codes,
                    verify_fp4_scales, hidden_amax, tasks, n_tasks, counts, destinations, route_weights, rows,
                    nullptr, verify_native_down);
                const int elements = rows * top * width;
                native_verify_fp4::compare<<<(elements + 255) / 256, 256, 0, stream()>>>(
                    down, verify_native_down, elements, verify_fp4_stats + 2);
                native_verify_fp4::compare<<<1, 32, 0, stream()>>>(down, down, 32, verify_fp4_stats + 4, true);
            }
        } else {
            CUDA(cudaMemsetAsync(n_tasks, 0, sizeof(int), stream()));
            const bool packed = packed_prefill && rows >= 64;
            const int tile = packed ? packed_expert_rows : 16;
            expert_tasks<<<1, experts, 0, stream()>>>(counts, tasks, n_tasks, tile);
            const dim3 grid(width / 64, (rows * top + tile - 1) / tile + experts);
            if (packed) {
                if(use_native){
                    w13::Buffers v(part,rows);
                    run_routed_projection<true>(l,grid,v,link);
                }else if(mx_up)mx_projection<true>(l,grid);
                else packed_projection<fp4,true>(l,grid);
                if(measure) CUDA(cudaEventRecord(after_up,stream()));
                if(use_native && native_down.handle && (route_cache_mask&2)){
                    w13::Buffers v(part,rows,tab);
                    if(!link) quantize_w13_input<mid><<<rows*top,128,0,stream()>>>(acts,hidden_amax,v.codes,v.source_sf);
                    run_routed_projection<false>(l,grid,v,link);
                }else if(mx_down){
                    if(mx_check)pack_mx8_input<mid,true><<<rows*top,128,0,stream()>>>(acts,mx_codes,mx_scales);
                    else pack_mx8_input<mid,false><<<rows*top,128,0,stream()>>>(acts,mx_codes,mx_scales);
                    mx_projection<false>(l,grid);
                }else{
                    quantize_expert_rows<fp4, mid><<<rows * top, 128, 0, stream()>>>(acts, acts, hidden_amax);
                    packed_projection<fp4, false>(l, grid);
                }
            } else {
                expert_matrix<fp4, true><<<grid, 128, 0, stream()>>>(
                    l.up, src[0], counts, destinations, tasks, n_tasks, rows, input_amax, route_weights, acts, down);
                quantize_expert_rows<fp4, mid><<<rows * top, 128, 0, stream()>>>(acts, acts, hidden_amax);
                expert_matrix<fp4, false><<<grid, 128, 0, stream()>>>(
                    l.down, acts, counts, destinations, tasks, n_tasks, rows, hidden_amax, route_weights, acts, down);
            }
        }
        if(measure){
            CUDA(cudaEventRecord(end,stream())); CUDA(cudaEventSynchronize(end));
            float up_ms=0.f, down_ms=0.f;
            CUDA(cudaEventElapsedTime(&up_ms,start,after_up)); CUDA(cudaEventElapsedTime(&down_ms,after_up,end));
            std::fprintf(stderr,"INKLING_FFN_STAGES rows=%d up_ms=%.6f down_ms=%.6f\n",rows,up_ms,down_ms);
            CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(after_up)); CUDA(cudaEventDestroy(end));
        }
    }

    void visit(int index, int start, Streams& blocks, Streams bank, int& next_block) {
        struct RestoreVisit{
            Model& m; int n; Bf* a; float* c;
            ~RestoreVisit(){m.rows=n;m.attn=a;m.cur=c;}
        } restore{*this,rows,attn,cur};
        const int physical = visit_layer[index];
        const Layer& l = layers[physical];
        Visit& z = visits[index];
        Streams in = blocks;
        in.rows[in.count++] = cur;
        bool use_pairs=false, fused_local_norm=false;
#if TF_OPT_BANK
        if(pair_mix_now()){
            // The bank is populated only on entry to the known [core_start,core_end) pass.
            if(bank.count && (physical<core_start || physical>=core_end || !l.attn_query))
                throw std::logic_error("invalid canonical Inkling bank visit");
            use_pairs=bank.count!=0;
            fused_local_norm=!bank.count && l.local && l.attn_query && physical%6!=0;
        }
        if(fused_local_norm){
            mix_rms_exact<1><<<rows,256,0,stream()>>>(in,l.attn_query,l.norm[0],src[0],width);
            if(!pair_norm_marked){pair_norm_marked=true;std::fprintf(stderr,"INKLING_DECODE_DISPATCH component=bankless_local_mix_rms rows=%d physical=%d verifying=1\n",rows,physical);}
        }
#endif
        if(l.local && l.attn_query && !use_pairs && !fused_local_norm)
            mix_rows(in, l.attn_query, mix_input);
#if TF_OPT_BANK
        if(ctrl_grouped && verifying && fixed_projection_now && fuse_projection_now && bank.count && l.local){
            const int offset=4*(physical-core_start)*verify_rows*width;
            const float* common=l.attn_query?mix_input:cur;
            const Bf* controller_pairs=cg_pairs;
            if(use_pairs){
                Bf* p=bank_pair_slot(physical,0);
                mix_pairs_exact<3><<<rows,512,0,stream()>>>(in,l.attn_query,mix_input,p);
                controller_pairs=p;
                if(!pair_bank_marked){pair_bank_marked=true;std::fprintf(stderr,"INKLING_DECODE_DISPATCH component=pair_bank_fused rows=%d physical=%d kinds=3 layout=canonical-p8 verifying=1\n",rows,physical);}
            }else cg_prepare<<<rows,256,0,stream()>>>(common,bank_normalized+offset,cg_pairs,verify_rows,projection_rows);
            if(triplet_mask){
                const float one=1,zero=0;
                auto batch_gemm=[&](const Bf* weight,const Bf* input,void* out,int n,int k,cudaDataType out_type){
                    int bytes=out_type==CUDA_R_16BF?2:4;
                    for(int first=0;first<rows;first+=8)
                        BLAS(cublasGemmStridedBatchedEx(queue.blas,CUBLAS_OP_T,CUBLAS_OP_N,n,8,k,&one,
                            weight,CUDA_R_16BF,k,static_cast<long long>(n)*k,input+first*k,CUDA_R_16BF,k,projection_rows*k,
                            &zero,static_cast<char*>(out)+size_t(first)*n*bytes,out_type,n,projection_rows*n,3,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
                };
                if(triplet_mask==4){
                    auto& cs=controller_streams;
                    CUDA(cudaEventRecord(cs.ready,stream()));
                    for(int i=0;i<2;++i)CUDA(cudaStreamWaitEvent(cs.lane[i],cs.ready,0));
                    for(int k=0;k<3;++k){
                        cublasHandle_t handle=k<2?cs.blas[k]:queue.blas;
                        auto project=[&](const Bf* w,const Bf* x,void* y,int n,int depth,cudaDataType format){
                            int bytes=format==CUDA_R_16BF?2:4;
                            for(int first=0;first<rows;first+=8)
                                BLAS(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,8,depth,&one,
                                    w,CUDA_R_16BF,depth,x+first*depth,CUDA_R_16BF,depth,&zero,
                                    static_cast<char*>(y)+size_t(first)*n*bytes,format,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
                        };
                        Bf* hidden=triplet_hidden+k*projection_rows*rank;
                        project(l.control[k].down,controller_pairs+k*projection_rows*2*width,hidden,rank,2*width,CUDA_R_16BF);
                        project(l.control[k].gain,hidden,cg_joined+k*projection_rows*2*width,2*width,rank,CUDA_R_32F);
                        if(k<2) CUDA(cudaEventRecord(cs.finished[k],cs.lane[k]));
                    }
                    for(int i=0;i<2;++i)CUDA(cudaStreamWaitEvent(stream(),cs.finished[i],0));
                }else{
                if(triplet_mask&1)batch_gemm(l.control[0].down,controller_pairs,triplet_hidden,rank,2*width,CUDA_R_16BF);
                else for(int k=0;k<3;++k)gemm(l.control[k].down,controller_pairs+k*projection_rows*2*width,triplet_hidden+k*projection_rows*rank,rank,2*width,rows);
                if(triplet_mask&2)batch_gemm(l.control[0].gain,triplet_hidden,cg_joined,2*width,rank,CUDA_R_32F);
                else for(int k=0;k<3;++k)gemm(l.control[k].gain,triplet_hidden+k*projection_rows*rank,cg_joined+k*projection_rows*2*width,2*width,rank,rows);
                }
                if(triplet_proof){
                    for(int k=0;k<3;++k){
                        Bf* h=triplet_hidden_ref+k*projection_rows*rank;
                        gemm(l.control[k].down,controller_pairs+k*projection_rows*2*width,h,rank,2*width,rows);
                        gemm(l.control[k].gain,h,triplet_out_ref+k*projection_rows*2*width,2*width,rank,rows);
                        auto cmp=[&](const void* x,const void* y,int count,unsigned* dest){
                            w13::compare<<<(count+255)/256,256,0,stream()>>>(static_cast<const uint16_t*>(x),static_cast<const uint16_t*>(y),count,dest);
                        };
                        cmp(h,triplet_hidden+k*projection_rows*rank,rows*rank,triplet_stats);
                        cmp(triplet_out_ref+k*projection_rows*2*width,cg_joined+k*projection_rows*2*width,rows*4*width,triplet_stats+1);
                    }
                    w13::compare<<<1,32,0,stream()>>>(words(triplet_hidden_ref),words(triplet_hidden_ref),32,triplet_stats+2,true);
                }
            }else{
            for(int k=0;k<3;k++){
                const Controller& c=l.control[k];
                gemm(c.down,controller_pairs+k*projection_rows*2*width,gate_hidden,rank,2*width,rows);
                gemm(c.gain,gate_hidden,cg_joined+k*projection_rows*2*width,2*width,rank,rows);
            }
            }
            cg_apply<<<dim3((rows*width+255)/256,3),256,0,stream()>>>(
                common,bank_cache+offset,cg_joined,cg_message,verify_rows,projection_rows,rows*width);
            const CgScale normset={{l.norm[0],l.norm[1],l.norm[2]}};
            const CgOut outset={{src[0],src[1],src[2]}};
            cg_rms<<<dim3(rows,3),256,0,stream()>>>(cg_message,normset,outset,projection_rows);
            if(!cg_marked){cg_marked=true; std::fprintf(stderr,"INKLING_DECODE_DISPATCH component=grouped_local_ctrl rows=%d physical=%d verifying=1 banked=1\n",rows,physical);}
        }else
#endif
        if(!grouped_prefill(l,bank,physical,start,mix_input) && !fused_local_norm)
        for (int kind = 0; kind < (l.local && bank.count == 0 ? 1 : 3); ++kind) {
            const float* from = cur;
            const Bf* ready=nullptr;
            if (l.attn_query) {
                if (!l.local) {
#if TF_OPT_BANK
                    if(use_pairs) ready=fuse_scalar_pair(in,l.attn_query+kind*width,physical,kind);
                    else
#endif
                    mix_rows(in,l.attn_query+kind*width,mix_input);
                }
                from = mix_input;
            }
            if (bank.count) {
                // Only the transformed message changes per controller. Preserve the common local depth mix.
                control(l.control[kind], bank, physical, kind, from, message, ready);
                from = message;
            }
            rms<<<rows, 256, 0, stream()>>>(from, l.norm[kind], src[kind], width);
        }
        probe.mark(stream(), Phase::attention_input);
        if (l.local && bank.count == 0) {
            // Pass the shared projection input explicitly to the attention method.
            Bf* keep_k = src[1];
            Bf* keep_v = src[2];
            src[1] = src[2] = src[0];
            attention(l, z, start);
            src[1] = keep_k;
            src[2] = keep_v;
        } else {
            attention(l, z, start);
        }
        if (physical % 6 == 0) {
            float* finished = block_states[next_block++];
            copy(finished, cur);
            blocks.rows[blocks.count++] = finished;
            join_residual(nullptr, mlp, cur);
        } else if(!fuse_residual) {
            join_residual(cur, mlp, cur);
        }
        sample_final("attention_residual",cur,width*sizeof(float));
        in = blocks;
        const int skipped=restore.n-rows;
        if(skipped){
            if(bank.count || physical%6==0 || index!=visit_count-1)
                throw std::logic_error("unexpected masked final FFN");
            for(int b=0;b<in.count;++b)in.rows[b]+=size_t(skipped)*width;
        }
        in.rows[in.count++] = cur;
#if TF_OPT_MIX
        if (fixed_projection_now && !bank.count) {
            mix_rms_exact<1><<<rows, 256, 0, stream()>>>(in, l.mlp_query, l.mlp_norm, src[0], width);
        } else
#endif
        {
            const Bf* ready=nullptr;
#if TF_OPT_BANK
            if(use_pairs) ready=fuse_scalar_pair(in,l.mlp_query,physical,3);
            else
#endif
            mix_rows(in, l.mlp_query, mix_input);
            if (bank.count) control(l.control[3], bank, physical, 3, mix_input, mix_input, ready);
            rms<<<rows, 256, 0, stream()>>>(mix_input, l.mlp_norm, src[0], width);
        }
        sample_final("mlp_input",src[0],width*sizeof(Bf));
        if(verifying && rows>8 && !(wide_ffn && paired_experts && !native_verify && multi_rows==2 && !check_multi)){
            // Each eight-row group has its own 64-bit routing mask. The original
            // full-window causal convolution still runs once after both groups.
            const int n=rows;Bf* source=src[0];
            for(int first=0;first<n;first+=8){
                rows=std::min(n-first,8);src[0]=source+size_t(first)*width;
                gemm(l.router,src[0],route_logits,experts,width,rows);
                const int grouped=native_verify && l.fp4 ? rows : 0;
                if(grouped)CUDA(cudaMemsetAsync(counts,0,experts*sizeof(int),stream()));
                route<<<rows,32,0,stream()>>>(route_logits,l.router_bias,ids,route_weights,counts,destinations,grouped);
                combine_ready=false;
                if(l.fp4)experts_forward<true>(l);else experts_forward<false>(l);
                if(combine_ready)throw std::logic_error("unexpected prompt combine in wide verification");
                combine<><<<dim3((width+127)/128,rows),128,0,stream()>>>(down,mlp_raw+size_t(first)*width);
            }
            rows=n;src[0]=source;
            if(fuse_residual)finish_residual(mlp_raw,l.mlp_conv,z.conv+6*kv_width+3*width);
            else{convolve_rows(mlp_raw,l.mlp_conv,nullptr,z.conv+6*kv_width+3*width,mlp,width);join_residual(cur,mlp,cur);}
            return;
        }
        gemm(l.router, src[0], route_logits, experts, width, rows);
        sample_final("router_logits",route_logits,experts*sizeof(float));
        const int grouped_rows = rows > 1 && (!verifying || (native_verify && l.fp4)) ? rows : 0;
        if (grouped_rows) CUDA(cudaMemsetAsync(counts, 0, experts * sizeof(int), stream()));
        const bool front_ready=front_fused && l.fp4 && verifying && !grouped_rows && rows>=2 && rows<=8
            && paired_experts && gate_epilogue && multi_rows==2 && !native_verify && !check_multi && !gate_proof && !compare_final_phases;
        if(front_ready){
            prose_front::front<true,true><<<rows+1,128,0,stream()>>>(route_logits,l.router_bias,src[0],src[0],input_amax,ids,route_weights,verify_expert_groups,rows);
            if(front_trace && !(front_logged&(1u<<rows))){
                front_logged|=1u<<rows;std::fprintf(stderr,"BF_PROSE_FUSED rows=%d layer=%d\n",rows,physical);
            }
        }else if(day_decode_router && verifying && !grouped_rows && rows>=2){
            day_routes::route<2,true,true,false><<<(rows+1)/2,64,0,stream()>>>(route_logits,l.router_bias,ids,route_weights,counts,destinations,rows,0);
        }else route<<<rows, 32, 0, stream()>>>(route_logits, l.router_bias, ids, route_weights, counts, destinations, grouped_rows);
        probe.mark(stream(), Phase::router);
        sample_final("expert_indices",ids,top*sizeof(int));
        combine_ready=false;
        if (l.fp4) experts_forward<true>(l,front_ready); else experts_forward<false>(l);
        probe.mark(stream(), Phase::experts);
        if(fold_verify && verifying && rows<=8 && fuse_residual && !combine_ready){
            static_assert(width%32==0);
            Bf* state=z.conv+6*kv_width+3*width;
            Bf* saved=verify_conv+((state-conv_storage)/3)*verify_rows;
            const int elements=rows*width;
            if(fold_proof){
                CUDA(cudaMemcpyAsync(fold_reference,cur,elements*sizeof(float),cudaMemcpyDeviceToDevice,stream()));
                combine<><<<dim3((width+127)/128,rows),128,0,stream()>>>(down,mlp_raw);
                convolve_residual<1,true><<<dim3((width+127)/128,rows),128,0,stream()>>>(mlp_raw,l.mlp_conv,state,fold_saved,fold_reference,rows);
            }
            verify_fold_residual<<<width/32,256,0,stream()>>>(down,l.mlp_conv,state,saved,cur,rows);
            if(fold_proof){
                native_verify_fp4::compare<<<(elements+255)/256,256,0,stream()>>>(fold_reference,cur,elements,fold_stats);
                w13::compare<<<(elements+255)/256,256,0,stream()>>>(words(fold_saved),words(saved),elements,fold_stats+2);
                w13::compare<<<1,32,0,stream()>>>(words(saved),words(saved),32,fold_stats+3,true);
            }
            probe.mark(stream(),Phase::mlp_output);
            return;
        }
        const dim3 combine_grid((width + 127) / 128, rows);
#if TF_OPT_PREFILL_BF16_DOWN
        if(combine_ready){
            w13::combine_down<<<dim3((width+1023)/1024,rows),128,0,stream()>>>(
                tab,reinterpret_cast<const Bf*>(down),combine_index,combine_scales,mlp_raw);
            if(combine_check){
                combine<true><<<combine_grid,128,0,stream()>>>(down, combine_reference);
                CUDA(cudaMemsetAsync(combine_diff,0,sizeof(unsigned),stream()));
                const size_t elements=size_t(rows)*width;
                w13::compare<<<(elements+255)/256,256,0,stream()>>>(words(mlp_raw),words(combine_reference),elements,combine_diff);
                unsigned diff=0;
                CUDA(cudaMemcpyAsync(&diff,combine_diff,sizeof(diff),cudaMemcpyDeviceToHost,stream()));
                CUDA(cudaStreamSynchronize(stream()));
                std::fprintf(stderr,"INKLING_COMBINE_PARITY layer=%d rows=%d diff=%u elements=%zu\n", physical,rows,diff,elements);
                if(diff) throw std::runtime_error("compact DOWN sum differs");
            }
        } else if (packed_prefill && rows >= 64 && !verifying)
            combine<true><<<combine_grid, 128, 0, stream()>>>(down, mlp_raw);
        else
#endif
            combine<><<<combine_grid, 128, 0, stream()>>>(down, mlp_raw);
        sample_final("mlp_output",mlp_raw,width*sizeof(Bf));
        if(fuse_residual) finish_residual(mlp_raw,l.mlp_conv,z.conv+6*kv_width+3*width);
        else {
            convolve_rows(mlp_raw, l.mlp_conv, nullptr, z.conv + 6 * kv_width + 3 * width, mlp, width);
            join_residual(cur, mlp, cur);
        }
        probe.mark(stream(), Phase::mlp_output);
    }

    void dense_readout(const Bf* head_input,int picks){
        gemm(unembed,head_input,logits,padded_vocab,width,picks);
        if(use_bounded_race()) return;
        // Logit softcapping is monotone. Greedy selection uses the original order.
#if TF_OPT_PICK
        fast_pick_tiles<false><<<dim3(fast_pick_tile_count, picks), 256, 0, stream()>>>(
            logits, padded_vocab, nullptr, nullptr, pick_scratch);
        fast_pick_merge<<<picks, 128, 0, stream()>>>(pick_scratch, chosen);
#else
        pick<<<picks, 256, 0, stream()>>>(logits, chosen, padded_vocab);
#endif
    }

    void forward_body(int start, bool readout) {
        embed_rows(input_ids, cur, rows, false);
        Streams blocks{}, bank{};
        int next_block = 0;
        for (int index = 0; index < visit_count; ++index) {
#ifdef TF_INKLING_DFLASH2
            if (dflash2) dflash2->stage(index, cur, rows);
#endif
            if (dspark && (index == 5 || index == 23 || index == 41)) {
                copy_tap<<<dim3((width + 127) / 128, rows), 128, 0, stream()>>>(
                    dspark->taps, cur, (index - 5) / 18);
            }
            const int physical = visit_layer[index];
            const int pass = visit_pass[index];
            if (physical == core_start && pass == 0) copy(prelude, cur);
            if (physical == core_start && pass > 0) {
                float* tail = previous_tail[pass - 1];
                copy(tail, cur);
                bank = {};
                for (int j = 2; j < blocks.count; ++j) bank.rows[bank.count++] = blocks.rows[j];
                bank.rows[bank.count++] = tail;
#if TF_OPT_BANK
                if(prefill_coeff && !verifying && rows>=2048)
                    prefill_bank_coefficients<<<dim3(rows,core_end-core_start),256,0,stream()>>>(bank,q_messages,kv_messages,coeff_cache,batch);
                else if(pair_mix_now())
                    prepare_bank_pairs_exact<<<dim3(rows,(core_end-core_start)*4),256,0,stream()>>>(
                        bank,q_messages,kv_messages,bank_cache,slot_pairs,verify_rows);
                else if (fixed_projection_now)
                    prepare_bank<<<dim3(rows, (core_end - core_start) * 4), 256, 0, stream()>>>(
                        bank, q_messages, kv_messages, bank_cache, bank_normalized, verify_rows);
#endif
                blocks.count = 1;
                copy(cur, prelude);
            }
            if (physical == core_end) bank = {};
            if(last_check && index==visit_count-1 && final_skip(visits[index])>0 && (start==0 || start==32768 || start==98304)){
                if(physical%6==0 || layers[physical].local)throw std::logic_error("unexpected final visit layout");
                const size_t all=size_t(rows)*width*sizeof(float), remain=size_t(inkling_d2::ring_rows)*width*sizeof(float);
                const size_t conv_bytes=conv_elements*sizeof(Bf);
                CUDA(cudaMemcpyAsync(last_snapshot,cur,all,cudaMemcpyDeviceToDevice,stream()));
                CUDA(cudaMemcpyAsync(saved_conv,visits[index].conv,conv_bytes,cudaMemcpyDeviceToDevice,stream()));
                auto read=[&](){
                    std::vector<unsigned char> result(remain+conv_bytes);
                    CUDA(cudaMemcpyAsync(result.data(),cur+size_t(rows-inkling_d2::ring_rows)*width,remain,cudaMemcpyDeviceToHost,stream()));
                    CUDA(cudaMemcpyAsync(result.data()+remain,visits[index].conv,conv_bytes,cudaMemcpyDeviceToHost,stream()));
                    CUDA(cudaStreamSynchronize(stream()));return result;
                };
                auto before_blocks=blocks;int before_next=next_block;
                compare_final_phases=true;last_reference=true;visit(index,start,blocks,bank,next_block);last_reference=false;
                auto reference=read();blocks=before_blocks;next_block=before_next;
                CUDA(cudaMemcpyAsync(cur,last_snapshot,all,cudaMemcpyDeviceToDevice,stream()));
                CUDA(cudaMemcpyAsync(visits[index].conv,saved_conv,conv_bytes,cudaMemcpyDeviceToDevice,stream()));
                visit(index,start,blocks,bank,next_block);
                compare_final_phases=false;reference_phase.clear();auto candidate=read();const auto diff=std::mismatch(reference.begin(),reference.end(),candidate.begin());
                if(diff.first!=reference.end()){
                    std::fprintf(stderr,"INKLING_FINAL_FIRST start=%d offset=%zu tap_bytes=%zu old=%u new=%u\n",start,size_t(diff.first-reference.begin()),remain,unsigned(*diff.first),unsigned(*diff.second));
                    throw std::runtime_error("last visit committed state differs");
                }
                reference.back()^=1;
                if(reference==candidate)throw std::runtime_error("final suffix check did not see the test change");
                std::fprintf(stderr,"INKLING_FINAL_WINDOW start=%d skipped=%d kept=%d bytes=%zu parity=1 control=1\n",start,final_skip(visits[index]),rows-final_skip(visits[index]),candidate.size());
            }else visit(index, start, blocks, bank, next_block);
            if(wide_offset>=0)CUDA(cudaMemcpyAsync(wide_states+(size_t(index)*16+wide_offset)*width,
                cur,size_t(rows)*width*sizeof(float),cudaMemcpyDeviceToDevice,stream()));
        }
        bool capture_draft_final = dspark != nullptr;
#ifdef TF_INKLING_DFLASH2
        capture_draft_final |= dflash2 != nullptr;
#endif
        if (readout || capture_draft_final) {
            blocks.rows[blocks.count++] = cur;
            int n_norm = (capture_draft_final || verifying) ? rows : 1;
#ifdef TF_INKLING_DFLASH2
            if (dflash2 && !verifying) n_norm = std::min(n_norm, inkling_d2::ring_rows);
#endif
            if (n_norm < rows) for (int i = 0; i < blocks.count; ++i) blocks.rows[i] += (rows - n_norm) * width;
#if TF_OPT_MIX
            if (fixed_projection_now)
                mix_rms_exact<1><<<n_norm, 256, 0, stream()>>>(blocks, out_query, norm, src[0], width);
            else
#endif
            {
                mix<<<n_norm, 256, 0, stream()>>>(blocks, out_query, mix_input);
                rms<<<n_norm, 256, 0, stream()>>>(mix_input, norm, src[0], width);
            }
            if (dspark) {
                copy_tap<<<dim3((width + 127) / 128, rows), 128, 0, stream()>>>(
                    dspark->taps, src[0], draft_taps - 1);
            }
#ifdef TF_INKLING_DFLASH2
            if (dflash2) dflash2->stageFinal(src[0], n_norm);
#endif
            if (readout) {
                const int picks = verifying ? rows : 1;
                const Bf* head_input=src[0]+size_t(n_norm-picks)*width;
#ifdef TF_INKLING_DFLASH2
                if(head_proof && verifying && dflash2)head_guard.select(*dflash2,unembed,head_input,picks,stream());
#endif
                bool served=false;
#ifdef TF_INKLING_DFLASH2
                if(live_head() && verifying){
                    head_guard.select(*dflash2,unembed,head_input,picks,stream());
                    target_head_guard::selected_picks<<<1,32,0,stream()>>>(head_guard.selected,head_guard.inputs,chosen,picks,head_force_dense);
                    served=true;
                }
#endif
                if(!served)dense_readout(head_input,picks);
#ifdef TF_INKLING_DFLASH2
                if(head_proof && verifying && dflash2)head_guard.audit(*dflash2,logits,chosen,picks,stream());
#endif
                probe.mark(stream(), Phase::logits);
            }
        }
        CUDA(cudaGetLastError());
    }

    void replay_decode(int start) {
        INK_RANGE("target_graph", start, rows);
        // The absolute position resides in the segment buffer. Only grid dimensions
        // for global attention depend on the position bucket at capture time.
        const int bucket = (start + rows - 1) / global_chunk;
        auto& exec = target_graphs().exec[bucket][rows - 1];
        if (!exec) {
            cudaGraph_t graph = nullptr;
            CUDA(cudaStreamBeginCapture(stream(), cudaStreamCaptureModeThreadLocal));
            try {
                forward_body(start, true);
            } catch (...) {
                cudaStreamEndCapture(stream(), &graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            CUDA(cudaStreamEndCapture(stream(), &graph));
            const auto status = cudaGraphInstantiate(&exec, graph);
            cudaGraphDestroy(graph);
            CUDA(status);
            if (timings) std::fprintf(stderr, "INKLING_GRAPH captured bucket=%d rows=%d\n", bucket, rows);
        }
        CUDA(cudaGraphLaunch(exec, stream()));
    }

#include "prompt_checkpoint.cuh"

    void forward(int start, const uint32_t* ids_host, int count, uint32_t* next, bool verify = false) {
#ifdef TF_INKLING_DETAIL_TRACE
        if (start == 0) trace.new_request(count);
#endif
        INK_RANGE(verify ? "verify" : (count > 1 ? "prefill" : "serial"), start, count);
        const auto began = timings ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (start < 0 || count <= 0 || count > batch || start > length - count)
            throw std::runtime_error("Inkling request exceeds its context or chunk size");
        for (int i = 0; i < count; ++i)
            if (ids_host[i] >= vocab) throw std::runtime_error("token ID outside Inkling vocabulary");
        CUDA(cudaSetDevice(device));
        if (start == 0) {
            staged = 0;
#ifdef TF_INKLING_DFLASH2
            if (dflash2) dflash2->reset();
#endif
        }
        if (staged != 0) throw std::logic_error("previous Inkling verification has not been committed");
        if (verify && (!has_draft() || count < 2 || count > verify_rows || !next || start == 0))
            throw std::logic_error("invalid Inkling verification window");
        verifying = verify;
        rows = count;
        prepare_scale_layout(!verify && count>=8192);
        if(memory_sample && verify && !sample_decode && start>128000+1100){
            size_t free=0,total=0;CUDA(cudaMemGetInfo(&free,&total));sample_decode=true;
            std::fprintf(stderr,"INKLING_DECODE_MEMORY pos=%d free_bytes=%zu total_bytes=%zu\n",start,free,total);
        }
        const bool decode = count == 1 && next && start > 0;
        const bool stable_shape = decode || verify;
        const bool trace_prefill = !stable_shape && count == batch && start == trace.prefill;
        if (trace_prefill) trace.start(start, "prefill");
        fixed_projection_now = stable_shape && fixed_projection;
        fuse_projection_now = stable_shape && fuse_projection;
        if (start == 0) decode_steps = 0;
        probe.active = profile && decode && ++decode_steps == 9;
        probe.used = 0;
        probe.mark(stream(), Phase::setup);
        if (start == 0) CUDA(cudaMemsetAsync(conv_storage, 0, visit_count * conv_elements * sizeof(Bf), stream()));
        int pos[max_batch];
        for (int i = 0; i < count; ++i) pos[i] = start + i;
        const ink2::Seg segment{0, count, start, 0, 0};
        CUDA(cudaMemcpyAsync(input_ids, ids_host, count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream()));
        CUDA(cudaMemcpyAsync(positions, pos, count * sizeof(int), cudaMemcpyHostToDevice, stream()));
        CUDA(cudaMemcpyAsync(seg, &segment, sizeof(segment), cudaMemcpyHostToDevice, stream()));
        if(fold_proof && verify) CUDA(cudaMemsetAsync(fold_stats,0,4*sizeof(unsigned),stream()));
        unsigned native_stats[6]{};
        if (verify && native_verify_diag) CUDA(cudaMemsetAsync(verify_fp4_stats, 0, sizeof(native_stats), stream()));
        if(gate_proof && verify) CUDA(cudaMemsetAsync(gate_stats,0,sizeof(unsigned)*7,stream()));
        if(check_multi && verify) CUDA(cudaMemsetAsync(multi_diff,0,sizeof(unsigned),stream()));
        inspect_residual=check_residual && (verify || start==98304);
        if(inspect_residual){
            CUDA(cudaMemsetAsync(residual_differences,0,sizeof(unsigned),stream()));
            if(!injected_residual){
                CUDA(cudaMemsetAsync(residual_reference,0,sizeof(float),stream()));
                compare_residual_bits<<<1,32,0,stream()>>>(residual_reference,residual_reference,1,residual_differences,true);
                unsigned n=0;
                CUDA(cudaMemcpyAsync(&n,residual_differences,sizeof(n),cudaMemcpyDeviceToHost,stream()));
                CUDA(cudaStreamSynchronize(stream()));
                if(n!=1) throw std::runtime_error("residual comparator missed injected bit");
                injected_residual=true;
                CUDA(cudaMemsetAsync(residual_differences,0,sizeof(unsigned),stream()));
            }
        }
        if(triplet_proof && triplet_mask && verify)CUDA(cudaMemsetAsync(triplet_stats,0,4*sizeof(unsigned),stream()));
        if (stable_shape && graph_decode && target_graphs().warmed[rows - 1] && !probe.active) {
            replay_decode(start);
        } else {
            forward_body(start, next != nullptr);
            if (stable_shape) target_graphs().warmed[rows - 1] = true;
        }
        fixed_projection_now = false;
        fuse_projection_now = false;
        Pick result[verify_rows]{};
        const int picks = verify ? rows : 1;
        if (next) {
            if(sampling.temperature>0) sample_target(verify ? start+1 : start+count,picks);
            CUDA(cudaMemcpyAsync(result, chosen, picks * sizeof(Pick), cudaMemcpyDeviceToHost, stream()));
        }
        if (verify && native_verify_diag)
            CUDA(cudaMemcpyAsync(native_stats, verify_fp4_stats, sizeof(native_stats), cudaMemcpyDeviceToHost, stream()));
        if (!verify) {
            commit_draft(start, count, ids_host[count - 1]);
            record_ids(start, ids_host, count);
        }
        CUDA(cudaStreamSynchronize(stream()));
#ifdef TF_INKLING_DFLASH2
        // Verifier consumes only IDs. Ambiguity in any row replays the original full batch and launch shape.
        if(verify && live_head() && std::any_of(result,result+picks,[](const Pick& p){return p.invalid==target_head_guard::needs_dense;})){
            fixed_projection_now=fixed_projection;
            dense_readout(src[0],picks);
            fixed_projection_now=false;
            CUDA(cudaMemcpyAsync(result,chosen,picks*sizeof(Pick),cudaMemcpyDeviceToHost,stream()));
            CUDA(cudaStreamSynchronize(stream()));
        }
#endif
        if(triplet_proof && triplet_mask && verify){
            unsigned h[4];CUDA(cudaMemcpy(h,triplet_stats,sizeof(h),cudaMemcpyDeviceToHost));
            std::fprintf(stderr,"INKLING_CTRL_TRIPLET pos=%d rows=%d hidden_diff=%u output_halfwords_diff=%u injected=%u\n",start,rows,h[0],h[1],h[2]);
            if(h[0] || h[1] || !h[2])throw std::runtime_error("batched controller projections changed raw bits");
        }
#ifdef TF_INKLING_PARITY_LOGITS
        if (start == 0) load_teacher();
        if (next && !verify) trace_teacher(start + count - teacher_prefix, result[0]);
#endif
        if (verify && native_verify_diag) {
            if (!native_stats[5] || native_stats[4] != native_stats[5] / 32)
                throw std::runtime_error("native FP4 comparator missed an injected bit");
            std::fprintf(stderr, "INKLING_NATIVE_VERIFY_FP4 pos=%d rows=%d act_diff=%u act_values=%u down_diff=%u down_values=%u injected=%u\n",
                         start, rows, native_stats[0], native_stats[1], native_stats[2], native_stats[3], native_stats[4]);
        }
#ifdef TF_INKLING_DFLASH2
        if(head_proof && verify && dflash2){
            unsigned h[5];CUDA(cudaMemcpy(h,head_guard.stats,sizeof(h),cudaMemcpyDeviceToHost));
            std::fprintf(stderr,"INKLING_TARGET_HEAD_PROOF pos=%d rows=%d logits=%u outside=%u ambiguous=%u wrong=%u negative=%u\n",start,rows,h[1],h[0],h[2],h[3],h[4]);
            if(h[0]||h[1]!=unsigned(rows)*vocab||h[3]||h[2]+h[4]!=unsigned(rows))throw std::runtime_error("Native target-head shadow or negative control failed");
        }
#endif
        if(inspect_residual){
            unsigned diff=0;
            CUDA(cudaMemcpy(&diff,residual_differences,sizeof(diff),cudaMemcpyDeviceToHost));
            std::fprintf(stderr,"INKLING_RESIDUAL_CHECK pos=%d rows=%d diff=%u negative=%d\n",start,rows,diff,int(injected_residual));
            if(diff) throw std::runtime_error("fused residual differs at FP32 boundary");
        }
        if(gate_proof && verify){
            unsigned v[7]; CUDA(cudaMemcpy(v,gate_stats,sizeof(v),cudaMemcpyDeviceToHost));
            if(v[0]||v[2]||v[4]||!v[5]||!v[6]||v[1]!=v[3]||v[1]!=unsigned(rows*top*mid)*v[6])
                throw std::runtime_error("routed gate native epilogue parity failed");
            std::fprintf(stderr,"INKLING_GATE_EPILOGUE pos=%d rows=%d raw=%u quant=%u maxima=%u diff=0 negative=%u\n",start,rows,v[1],v[3],v[5],v[6]);
        }
        if(check_multi && verify){
            unsigned d=0; CUDA(cudaMemcpy(&d,multi_diff,sizeof(d),cudaMemcpyDeviceToHost));
            std::fprintf(stderr,"INKLING_MULTIROW_PARITY rows=%d elements=%zu diff=%u\n", rows,size_t(rows)*top*width*visit_count*2,d);
            if(d) throw std::runtime_error("multirow dot differs from original");
        }
        if (trace_prefill) {
            trace.stop();
            trace.prefill = -1;
        } else if (trace.live && trace.decode >= 0 && start >= trace.decode + 32) {
            trace.stop();
            trace.decode = -1;
        }
        if (probe.active) probe.print(start);
        if (next) {
            for (int i = 0; i < picks; ++i) {
                if (result[i].invalid) throw std::runtime_error("non-finite Inkling logits");
                next[i] = result[i].token;
            }
        }
        if(fold_proof && verify){
            unsigned v[4]{};CUDA(cudaMemcpy(v,fold_stats,sizeof(v),cudaMemcpyDeviceToHost));
            const unsigned items=unsigned(rows*width*visit_count);
            if(v[0] || v[1]!=items || v[2] || v[3]!=visit_count)throw std::runtime_error("FFN residual/state verifier or negative control failed");
            std::fprintf(stderr,"INKLING_VERIFY_FOLD pos=%d rows=%d floats=%u bf16=%u diff=0 injected=%u\n",start,rows,items,items,v[3]);
        }
        if (verify) {
#ifdef TF_INKLING_VERIFY_TUNING
            if (dspark && timings) {
                int kept = 0;
                while (kept + 1 < count && ids_host[kept + 1] == result[kept].token) ++kept;
                std::fprintf(stderr, "INKLING_DSPARK_VERIFY %d %d %d\n", start, count - 1, kept);
            }
#endif
#ifdef TF_INKLING_DFLASH2
            if (dflash2 && (timings || dflash2->confidence)) {
                int accepted = 0;
                while (accepted < count - 1 && ids_host[accepted + 1] == result[accepted].token) ++accepted;
                if (dflash2->confidence) dflash2->observe(start,std::min(count-1,draft_block-1),std::min(accepted,draft_block-1));
                if (timings) std::fprintf(stderr, "INKLING_DFLASH2_VERIFY %d %d %d\n", start, count - 1, accepted);
            }
#endif
            std::memcpy(staged_ids, ids_host, count * sizeof(uint32_t));
            staged_start = start;
            staged = count;
        }
        if (timings) {
            const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            std::fprintf(stderr, "INKLING_TIMING %d %d %d %.9f\n", start, count, int(next != nullptr), elapsed);
            std::fflush(stderr);
        }
    }

    const bool wide_fused=std::getenv("BF_WIDE_DENSE") && std::atoi(std::getenv("BF_WIDE_DENSE"))==1;
    const bool wide_ffn=std::getenv("BF_WIDE_FFN") && std::string(std::getenv("BF_WIDE_FFN"))=="1";
    int wide_offset=-1;
    float* wide_states=nullptr;
    Bf* wide_conv=nullptr;
    bool wide_probed=false;
    void day_test_wide(int start,const uint32_t* actual){
        const char* file=std::getenv("BF_WIDE_TARGET_PATH");
        const char* min_pos=std::getenv("BF_WIDE_PROOF_POSITION");
        const int threshold=min_pos?std::atoi(min_pos):129024;
        if(!file || wide_probed || start<threshold || start+16>=length)return;
        wide_probed=true;
        uint32_t ids[17];FILE* f=std::fopen(file,"rb");
        if(!f || (min_pos && std::fseek(f,long(start-129024)*4,SEEK_SET)) || std::fread(ids,4,17,f)!=17 || std::fclose(f) || ids[0]!=actual[0])
            throw std::runtime_error("wrong native verifier trajectory");
        constexpr size_t state_bytes=size_t(visit_count)*conv_elements*sizeof(Bf);
        Bf* before=mem.make<Bf>(state_bytes/sizeof(Bf));
        wide_states=mem.make<float>(size_t(visit_count)*16*width);
        wide_conv=mem.make<Bf>(size_t(visit_count)*conv_cols*16);
        CUDA(cudaMemcpyAsync(before,conv_storage,state_bytes,cudaMemcpyDeviceToDevice,stream()));
        const bool graphs_before=graph_decode;
        auto restore=[&](){
            CUDA(cudaMemcpyAsync(conv_storage,before,state_bytes,cudaMemcpyDeviceToDevice,stream()));
            staged=0;verifying=false;wide_offset=-1;
        };
        auto keep=[&](int n){keep_conv<<<dim3((conv_cols+127)/128,visit_count),128,0,stream()>>>(conv_storage,verify_conv,n);staged=0;};
        auto snap_conv=[&](int offset,int n){
            for(int v=0;v<visit_count;++v){
                int site=0;
                for(int col:{kv_width,kv_width,width,width}){
                    size_t index=(size_t(v)*conv_cols+site)*16;
                    CUDA(cudaMemcpyAsync(wide_conv+index+size_t(offset)*col,verify_conv+index,
                        size_t(n)*col*sizeof(Bf),cudaMemcpyDeviceToDevice,stream()));
                    site+=col;
                }
            }
        };
        auto issue=[&](bool wide,bool proof,int n,uint32_t* picks){
            if(wide){
                wide_offset=proof?0:-1;forward(start,ids,n,picks,true);
                if(proof)snap_conv(0,n);
                keep(n);
            }else{
                wide_offset=proof?0:-1;forward(start,ids,8,picks,true);
                if(proof)snap_conv(0,8);
                keep(8);wide_offset=proof?8:-1;forward(start+8,ids+8,n-8,picks+8,true);
                if(proof)snap_conv(8,n-8);
                keep(n-8);
            }
            wide_offset=-1;
        };
        auto copy=[&](const void* d,size_t bytes){
            std::vector<unsigned char> h(bytes);CUDA(cudaMemcpyAsync(h.data(),d,bytes,cudaMemcpyDeviceToHost,stream()));CUDA(cudaStreamSynchronize(stream()));return h;
        };
        auto snapshot_kv=[&](int n){
            std::vector<unsigned char> h;h.reserve(size_t(visit_count)*n*kv_heads*(6*head_dim+8));
            for(auto& z:visits){
                auto plane=[&](const void* p,int width_bytes){
                    if(!p)return;
                    size_t dest=h.size();h.resize(dest+size_t(n)*kv_heads*width_bytes);
                    int done=0;
                    while(done<n){
                        int slot=(start+done)%z.ring,amount=std::min(n-done,z.ring-slot);
                        CUDA(cudaMemcpy2DAsync(h.data()+dest+size_t(done)*width_bytes,size_t(n)*width_bytes,
                            static_cast<const unsigned char*>(p)+size_t(slot)*width_bytes,size_t(z.ring)*width_bytes,
                            size_t(amount)*width_bytes,kv_heads,cudaMemcpyDeviceToHost,stream()));
                        done+=amount;
                    }
                };
                plane(z.compressed.k,head_dim);plane(z.compressed.v,head_dim);plane(z.compressed.ks,4);plane(z.compressed.vs,4);
                plane(z.wide_k,head_dim*2);plane(z.wide_v,head_dim*2);
            }
            CUDA(cudaStreamSynchronize(stream()));return h;
        };
        // Compare a truncated path to the same prefix of two incumbent width-eight calls.
        // The oracle can commit one position from the second call even though a standalone verify(1) is invalid.
        if(std::getenv("BF_WIDE_PREFIX_PROOF")){
            graph_decode=false;
            for(int n=9;n<=16;++n){
                std::vector<std::vector<unsigned char>> expected;
                for(int arm=0;arm<2;++arm){
                    restore();uint32_t output[16]{};
                    CUDA(cudaMemsetAsync(wide_states,arm?0x55:0x33,size_t(visit_count)*16*width*4,stream()));
                    CUDA(cudaMemsetAsync(wide_conv,arm?0x55:0x33,size_t(visit_count)*conv_cols*16*sizeof(Bf),stream()));
                    if(arm){
                        wide_offset=0;forward(start,ids,n,output,true);snap_conv(0,n);keep(n);
                    }else{
                        wide_offset=0;forward(start,ids,8,output,true);snap_conv(0,8);keep(8);
                        wide_offset=8;forward(start+8,ids+8,8,output+8,true);snap_conv(8,8);keep(n-8);
                    }
                    wide_offset=-1;
                    if(!std::equal(output,output+n,ids+1))throw std::runtime_error("partial verifier returned unexpected token");
                    std::vector<std::vector<unsigned char>> actual;
                    auto used=[&](const void* device_ptr,size_t per_row,int count,int pitch){
                        auto full_buffer=copy(device_ptr,size_t(count)*pitch*per_row);
                        std::vector<unsigned char> used_rows(size_t(count)*n*per_row);
                        for(int v=0;v<count;++v)
                            std::copy_n(full_buffer.data()+size_t(v)*pitch*per_row,n*per_row,used_rows.data()+size_t(v)*n*per_row);
                        return used_rows;
                    };
                    actual.push_back(used(wide_states,width*4,visit_count,16));
                    std::vector<unsigned char> saved;auto cv=copy(wide_conv,size_t(visit_count)*conv_cols*16*2);
                    for(int v=0;v<visit_count;++v){
                        int site=0;
                        for(int col:{kv_width,kv_width,width,width}){
                            auto first=cv.begin()+size_t(v*conv_cols+site)*16*2;
                            saved.insert(saved.end(),first,first+size_t(n)*col*2);
                            site+=col;
                        }
                    }
                    actual.push_back(std::move(saved));actual.push_back(copy(conv_storage,state_bytes));actual.push_back(snapshot_kv(n));
                    if(!arm){expected=std::move(actual);continue;}
                    size_t total=0;
                    for(size_t k=0;k<actual.size();++k){
                        if(actual[k]!=expected[k]){
                            auto off=std::mismatch(actual[k].begin(),actual[k].end(),expected[k].begin()).first-actual[k].begin();
                            std::fprintf(stderr,"BF_PREFIX_DIFF pos=%d rows=%d field=%zu byte=%zu\n",start,n,k,size_t(off));
                            throw std::runtime_error("prefix verifier state differs");
                        }
                        total+=actual[k].size();actual[k][actual[k].size()/2]^=1;
                        if(actual[k]==expected[k])throw std::logic_error("prefix negative control failed");
                    }
                    std::fprintf(stderr,"BF_PREFIX_EXACT pos=%d rows=%d bytes=%zu negative=4\n",start,n,total);
                }
            }
            restore();graph_decode=graphs_before;
        }


        const int n=16;
        std::vector<std::vector<unsigned char>> ref;
        const char* labels[]={"residual","saved_conv","committed_conv","kv"};
        graph_decode=false;
        for(int arm=0;arm<2;++arm){
            restore();
            CUDA(cudaMemsetAsync(wide_states,arm?0x55:0x33,size_t(visit_count)*16*width*4,stream()));
            CUDA(cudaMemsetAsync(wide_conv,arm?0x55:0x33,size_t(visit_count)*conv_cols*16*sizeof(Bf),stream()));
            uint32_t got[16]{};issue(bool(arm),true,n,got);
            int correct=0;while(correct<n && got[correct]==ids[correct+1])++correct;
            std::fprintf(stderr,"BF_WIDE_IDS arm=%d first_unequal_or_end=%d\n",arm,correct);
            std::vector<std::vector<unsigned char>> current;
            current.push_back(copy(wide_states,size_t(visit_count)*16*width*4));
            current.push_back(copy(wide_conv,size_t(visit_count)*conv_cols*16*sizeof(Bf)));
            current.push_back(copy(conv_storage,state_bytes));
            current.push_back(snapshot_kv(n));
            if(!arm){if(correct!=16)throw std::runtime_error("native eight-row control diverged");ref=std::move(current);}
            else{
                bool okay=correct==n;
                for(size_t k=0;k<current.size();++k){
                    const auto& x=current[k];auto& y=ref[k];
                    if(x.empty() || x.size()!=y.size())throw std::runtime_error("wide proof size");
                    auto it=std::mismatch(x.begin(),x.end(),y.begin()).first;size_t pos=it-x.begin();
                    if(pos<x.size()){
                        okay=false;std::fprintf(stderr,"BF_WIDE_MISMATCH %s offset=%zu old=%02x new=%02x visit=%zu row=%zu channel=%zu\n",
                            labels[k],pos,unsigned(y[pos]),unsigned(x[pos]),pos/(size_t(16)*width*4),(pos/(width*4))%16,(pos/4)%width);
                    }else{y[y.size()/2]^=1;if(x==y)throw std::runtime_error("comparison missed corruption");}
                    std::fprintf(stderr,"BF_WIDE_RAW %s bytes=%zu exact=%d\n",labels[k],x.size(),int(pos==x.size()));
                }
                if(!okay)throw std::runtime_error("wide raw proof failed");
            }
        }
        graph_decode=graphs_before;
        if(!graph_decode)throw std::runtime_error("native CUDA Graphs required");
        auto price=[&](int arm){
            restore();CUDA(cudaStreamSynchronize(stream()));uint32_t out[16]{};
            auto a=std::chrono::steady_clock::now();issue(bool(arm),false,n,out);CUDA(cudaStreamSynchronize(stream()));
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-a).count();
            if(!std::equal(out,out+n,ids+1))throw std::runtime_error("wide sampled target timing differs from gold");
            return ms;
        };
        for(int i=0;i<3;++i){price(0);price(1);}
        for(int i=0;i<25;++i){
            double a,b;if(i%2){b=price(1);a=price(0);}else{a=price(0);b=price(1);}
            std::fprintf(stderr,"BF_WIDE_PAIR %.6f %.6f\n",a,b);
        }
        restore();
    }


    // Price each DSpark width on the same committed prefix. Verification writes tentative
    // K/V beyond the prefix and scratch convolution rows. Only keep() can commit them.
    void calibrate(int position, uint32_t pending) {
        calibration_at = -1;
        if (!dspark || staged || position > length - verify_rows)
            throw std::logic_error("Inkling calibration requires a committed prefix and a full verification window");
        const bool log_forwards = timings;
        timings = false;
        uint32_t path[verify_rows]{pending}, picks[verify_rows]{};
        for (int depth = 1; depth <= draft_depth; ++depth) {
            double samples[3];
            for (int trial = -2; trial < 3; ++trial) {
                const auto began = std::chrono::steady_clock::now();
                dspark->propose(*this, position, pending, depth, path + 1);
                forward(position, path, depth + 1, picks, true);
                staged = 0; // discard the whole tentative window
                if (trial >= 0)
                    samples[trial] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
            }
            std::sort(samples, samples + 3);
            std::fprintf(stderr, "INKLING_COST %d %d %.6f\n", position, depth + 1, samples[1]);
        }
        verifying = false;
        timings = log_forwards;
        std::fflush(stderr);
    }

    void keep(int count) {
        INK_RANGE("keep", staged_start, count);
        if (!has_draft() || count <= 0 || count > staged) throw std::logic_error("invalid Inkling kept path");
        CUDA(cudaSetDevice(device));
        keep_conv<<<dim3((conv_cols + 127) / 128, visit_count), 128, 0, stream()>>>(conv_storage, verify_conv, count);
        commit_draft(staged_start, count, staged_ids[count - 1]);
        record_ids(staged_start, staged_ids, count);
        staged = 0;
    }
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
