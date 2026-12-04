// DSpark state and the native drafter's CUDA launches. Weights come from mtp.safetensors.
constexpr int draft_layers = 3;
constexpr int draft_block = 8;
constexpr int draft_depth = draft_block - 2; // previous input, pending target token, then proposals
constexpr int draft_inner = 9216;
constexpr int draft_rank = 256;
constexpr int draft_taps = 4;
constexpr int draft_keys = ink2d::kChunk;
constexpr int draft_qkv = q_width + 2 * kv_width;

#include "draft_int8.cuh"

__global__ void draft_seed(const float* anchor, const Bf* mask, Bf* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < width) out[blockIdx.y * width + c] = blockIdx.y == 0 ? bf(anchor[c]) : mask[c];
}

template<class T>
__global__ void copy_tap(Bf* taps, const T* source, int tap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c < width) taps[(r * draft_taps + tap) * width + c] = bf(static_cast<float>(source[r * width + c]));
}

__global__ void draft_fold_scores(float* delta, const Bf* base, const Bf* bias) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= vocab) return;
    const float adjusted = value(bf(value(base[token]) + value(bf(delta[token] + value(bias[token])))));
    delta[token] = value(bf(30.0f * tanhf(adjusted / 30.0f)));
}

__global__ void draft_keep_pick(const Pick* picked, int* walk, int step, int* failed) {
    if (picked->invalid) *failed = 1;
    walk[step] = picked->invalid ? 0 : picked->token;
}

#if TF_OPT_PICK
// Find the runner-up to the original pick. Only its own tile must be rescanned.
__global__ void dspark_margin(const float* logits, const Bf* base, const Bf* bias,
                              const Pick* tiles, const Pick* winner, float* margin) {
    constexpr int threads = 128;
    __shared__ Pick second;
    const int tile = winner->token / fast_pick_tile_tokens;
    const int lo = tile * fast_pick_tile_tokens;
    Pick best{-INFINITY, vocab, 0};
    if (threadIdx.x < fast_pick_tile_count && int(threadIdx.x) != tile)
        best = tiles[threadIdx.x];
    for (int i = lo + threadIdx.x; i < lo + fast_pick_tile_tokens && i < vocab; i += threads) {
        if (i == winner->token) continue;
        const float adjusted = value(bf(value(base[i]) + value(bf(logits[i] + value(bias[i])))));
        const float score = value(bf(30.0f * tanhf(adjusted / 30.0f)));
        merge_fast_pick(best, Pick{score, i, !isfinite(score)});
    }
    block_fast_pick<threads>(best, &second);
    __syncthreads();
    if (threadIdx.x == 0)
        *margin = winner->invalid || second.invalid ? -INFINITY : winner->score - second.score;
}
#endif

struct DraftLayer {
    Bf *ctx_norm, *input_norm, *mlp_norm;
    Bf *q_norm, *k_norm, *k_ctx_norm;
    Bf *qkv, *kv_ctx, *wo, *gate_up, *down;
    int8_t *gate_up_int8, *down_int8;
    float *gate_up_scale, *down_scale;
    Bf *k, *v;
    inkling_kv::Fp8 compressed;
    int ring;
};

struct Dspark {
    DraftLayer layers[draft_layers]{};
    bool kv8 = false;
    int proposal_window = 0;
    float confidence_threshold = 0.0f, previous_margin = INFINITY;
    float* device_margin = nullptr;
    bool confidence_trace = false;

    int confidence_depth(int requested) const {
        return confidence_threshold > 0.0f && previous_margin < confidence_threshold
            ? std::min(2, requested) : requested;
    }
    bool pipeline_kv = false;
    int end = 0;
    uint32_t anchor = 0;
    float* alpha;
    Bf *mask, *norm, *markov_norm, *markov_w1, *rnn, *rnn_bias, *fold, *fold_bias;
#if TF_OPT_DSP_RNN
    Bf* recurrent_weights;
    float* recurrent_raw;
#endif
    Bf *taps, *resid, *x, *qkv, *q, *attn, *gate_up, *act, *base, *state, *latent, *frnn;
    int *walk, *failed;
    float *delta, *parts, *part_ml, *context, *scores, *anchor_embed;
    Pick* picked;
    int* device_position;
    int8_t *int8_head = nullptr, *int8_fold = nullptr, *int8_input = nullptr;
    float *head_scale = nullptr, *fold_scale = nullptr, *input_scale = nullptr;
    int* int8_dots = nullptr;
    bool use_int8_ffn = false;
    int8_t* ffn_input = nullptr;
    float* ffn_input_scale = nullptr;
    int* ffn_dots = nullptr;
    struct Graph {
        cudaGraphExec_t exec = nullptr;
        int global_chunks = 0;
        bool warm = false;
        ~Graph() { if (exec) cudaGraphExecDestroy(exec); }
    } graphs[draft_depth];

    template<int cols, class M>
    void load_int8_ffn(M& m, const Checkpoint& cp, const std::string& name, int rows,
                       Bf* staging, int8_t* dst, float* scales) {
        const void* src = cp.get(name, Dtype::bf16, {size_t(rows), cols});
        CUDA(cudaMemcpyAsync(staging, src, size_t(rows) * cols * sizeof(Bf), cudaMemcpyHostToDevice, m.stream()));
        draft_quantize_int8<cols><<<rows, 128, 0, m.stream()>>>(staging, dst, scales);
        CUDA(cudaGetLastError());
    }

    template<int inner, class M, class Out>
    void project_int8_ffn(M& m, const int8_t* w, const float* w_scale, const Bf* x,
                          Out* out, int columns) {
        static_assert(inner % 4 == 0 && draft_block % 4 == 0);
        const auto s = m.stream();
        draft_quantize_int8<inner><<<draft_block, 128, 0, s>>>(x, ffn_input, ffn_input_scale);
        const int32_t one = 1, zero = 0;
        BLAS(cublasGemmEx(m.queue.blas, CUBLAS_OP_T, CUBLAS_OP_N, columns, draft_block, inner, &one,
            w, CUDA_R_8I, inner, ffn_input, CUDA_R_8I, inner, &zero, ffn_dots, CUDA_R_32I,
            columns, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
        draft_dequantize_ffn<<<dim3((columns + 255) / 256, draft_block), 256, 0, s>>>(
            ffn_dots, w_scale, ffn_input_scale, out, columns);
    }

    template<class M>
    void load(M& m, void* context_file, Loader loader) {
        kv8 = m.kv8;
#if TF_OPT_PICK
        if (const char* raw = std::getenv("TF_INKLING_CONFIDENCE_MARGIN")) {
            char* tail = nullptr;
            const float threshold = std::strtof(raw, &tail);
            if (tail == raw || *tail || !std::isfinite(threshold) || threshold < 0.0f || threshold > 60.0f)
                throw std::invalid_argument("TF_INKLING_CONFIDENCE_MARGIN requires 0..60");
            confidence_threshold = threshold;
            if (threshold > 0.0f) device_margin = m.mem.template make<float>(1);
            confidence_trace = std::getenv("TF_INKLING_CONFIDENCE_TRACE") != nullptr;
        }
#endif
        if (const char* mode = std::getenv("TF_INKLING_DSPARK_PIPE"))
            pipeline_kv = mode[0] == '1' && mode[1] == '\0';
        if (const char* text = std::getenv("TF_INKLING_DRAFT_CONTEXT")) {
            char* endptr = nullptr;
            long count = std::strtol(text, &endptr, 10);
            if (endptr == text || *endptr || count < 1024 || count > 131072)
                throw std::invalid_argument("TF_INKLING_DRAFT_CONTEXT requires 1024..131072");
            proposal_window = std::min(int(count), m.length);
        }
        if (const char* mode = std::getenv("TF_INKLING_DSPARK_FFN")) {
            use_int8_ffn = std::strcmp(mode, "int8") == 0;
            if (!use_int8_ffn && std::strcmp(mode, "bf16") != 0)
                throw std::invalid_argument("TF_INKLING_DSPARK_FFN must be int8 or bf16");
        }
        if (const char* format = std::getenv("TF_INKLING_DSPARK_KV")) {
            if (std::strcmp(format, "bf16") == 0) kv8 = false;
            else if (std::strcmp(format, "fp8") == 0) kv8 = true;
            else throw std::invalid_argument("TF_INKLING_DSPARK_KV accepts bf16 or fp8");
        }
        Checkpoint cp{m.mem, context_file, loader, ""};
        const auto* data = static_cast<const unsigned char*>(cp.get("fuse_weight", Dtype::bf16, {draft_taps, draft_taps}));
        float coefficients[draft_taps * draft_taps];
        for (int r = 0; r < draft_taps; ++r) {
            float* row = coefficients + r * draft_taps;
            float maximum = -INFINITY;
            for (int t = 0; t < draft_taps; ++t) {
                uint16_t packed;
                std::memcpy(&packed, data + 2 * (r * draft_taps + t), 2);
                uint32_t bits = uint32_t(packed) << 16;
                std::memcpy(&row[t], &bits, 4);
                if (!std::isfinite(row[t])) throw std::runtime_error("non-finite DSpark fusion");
                maximum = std::fmax(maximum, row[t]);
            }
            float sum = 0;
            for (int t = 0; t < draft_taps; ++t) sum += (row[t] = std::exp(row[t] - maximum));
            for (int t = 0; t < draft_taps; ++t) row[t] /= sum;
        }
        auto& gpu = m.mem;
        alpha = gpu.template make<float>(draft_taps * draft_taps);
        CUDA(cudaMemcpy(alpha, coefficients, sizeof(coefficients), cudaMemcpyHostToDevice));
        mask = cp.bf16("mask_embed", {width});
        norm = cp.bf16("norm.weight", {width});
        markov_norm = cp.bf16("markov_head.dflare_norm.weight", {width});
        markov_w1 = cp.bf16("markov_head.markov_w1.weight", {padded_vocab, draft_rank});
        rnn = cp.bf16("markov_head.rnn_proj.weight", {3 * draft_rank, 2 * draft_rank + 2 * width});
#if TF_OPT_DSP_RNN
        constexpr int recurrent_values = 6 * draft_rank * draft_rank;
        recurrent_weights = gpu.template make<Bf>(recurrent_values);
        recurrent_raw = gpu.template make<float>(3 * draft_rank);
        dsp_rnn_pack_exact<draft_rank><<<(recurrent_values + 255) / 256, 256, 0, m.stream()>>>(
            words(rnn), words(recurrent_weights), 2 * draft_rank + 2 * width);
#endif
        rnn_bias = cp.bf16("markov_head.rnn_proj.bias", {3 * draft_rank});
        const Bf* hidden_out = cp.bf16("markov_head.hidden_out.weight", {width, draft_rank});
        const Bf* hidden_bias = cp.bf16("markov_head.hidden_out.bias", {width});
        fold = gpu.template make<Bf>(size_t(padded_vocab) * draft_rank);
        fold_bias = gpu.template make<Bf>(padded_vocab);
        const float one = 1.0f, zero = 0.0f;
        // Fold the rank-256 output and bias into the shared target vocabulary matrix.
        BLAS(cublasGemmEx(m.queue.blas, CUBLAS_OP_N, CUBLAS_OP_N, draft_rank, padded_vocab, width,
            &one, hidden_out, CUDA_R_16BF, draft_rank, m.unembed, CUDA_R_16BF, width,
            &zero, fold, CUDA_R_16BF, draft_rank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        m.gemm(m.unembed, hidden_bias, fold_bias, padded_vocab, width, 1);
        CUDA(cudaStreamSynchronize(m.stream()));

        DeviceMemory ffn_staging;
        Bf* staging = use_int8_ffn ? ffn_staging.make<Bf>(size_t(draft_inner) * width) : nullptr;
        for (int i = 0; i < draft_layers; ++i) {
            auto& l = layers[i];
            const std::string p = "layers." + std::to_string(i) + ".";
            const std::string a = p + "self_attn.";
            l.ctx_norm = cp.bf16(p + "dflare_norm.weight", {width});
            l.input_norm = cp.bf16(p + "input_layernorm.weight", {width});
            l.mlp_norm = cp.bf16(p + "post_attention_layernorm.weight", {width});
            l.q_norm = cp.bf16(a + "q_norm.weight", {head_dim});
            l.k_norm = cp.bf16(a + "k_norm.weight", {head_dim});
            l.k_ctx_norm = cp.bf16(a + "k_norm_ctx.weight", {head_dim});
            l.qkv = gpu.template make<Bf>(draft_qkv * width);
            cp.put_bf16(a + "q_proj.weight", {q_width, width}, l.qkv);
            cp.put_bf16(a + "k_proj.weight", {kv_width, width}, l.qkv + q_width * width);
            cp.put_bf16(a + "v_proj.weight", {kv_width, width}, l.qkv + (q_width + kv_width) * width);
            l.kv_ctx = gpu.template make<Bf>(2 * kv_width * width);
            cp.put_bf16(a + "k_proj_ctx.weight", {kv_width, width}, l.kv_ctx);
            cp.put_bf16(a + "v_proj_ctx.weight", {kv_width, width}, l.kv_ctx + kv_width * width);
            l.wo = cp.bf16(a + "o_proj.weight", {width, q_width});
            if (use_int8_ffn) {
                constexpr size_t ff_values = size_t(draft_inner) * width;
                l.gate_up_int8 = gpu.template make<int8_t>(2 * ff_values);
                l.gate_up_scale = gpu.template make<float>(2 * draft_inner);
                l.down_int8 = gpu.template make<int8_t>(ff_values);
                l.down_scale = gpu.template make<float>(width);
                load_int8_ffn<width>(m, cp, p + "mlp.gate_proj.weight", draft_inner,
                                     staging, l.gate_up_int8, l.gate_up_scale);
                load_int8_ffn<width>(m, cp, p + "mlp.up_proj.weight", draft_inner,
                                     staging, l.gate_up_int8 + ff_values, l.gate_up_scale + draft_inner);
                load_int8_ffn<draft_inner>(m, cp, p + "mlp.down_proj.weight", width,
                                           staging, l.down_int8, l.down_scale);
                CUDA(cudaStreamSynchronize(m.stream()));
            } else {
                l.gate_up = gpu.template make<Bf>(2 * draft_inner * width);
                cp.put_bf16(p + "mlp.gate_proj.weight", {draft_inner, width}, l.gate_up);
                cp.put_bf16(p + "mlp.up_proj.weight", {draft_inner, width}, l.gate_up + draft_inner * width);
                l.down = cp.bf16(p + "mlp.down_proj.weight", {width, draft_inner});
            }
            l.ring = i == 1 && !proposal_window ? m.length + draft_block : (i == 1 ? proposal_window : window) + draft_block + 1;
            if (kv8) l.compressed = inkling_kv::allocate(gpu, size_t(l.ring) * kv_heads);
            else {
                l.k = gpu.template make<Bf>(size_t(l.ring) * kv_width);
                l.v = gpu.template make<Bf>(size_t(l.ring) * kv_width);
            }
        }
        taps = gpu.template make<Bf>(m.batch * draft_taps * width);
        resid = gpu.template make<Bf>(draft_block * width);
        x = gpu.template make<Bf>(m.batch * width);
        qkv = gpu.template make<Bf>(size_t(m.batch) * 2 * kv_width);
        q = gpu.template make<Bf>(draft_block * q_width);
        attn = gpu.template make<Bf>(draft_block * q_width);
        gate_up = gpu.template make<Bf>(draft_block * 2 * draft_inner);
        act = gpu.template make<Bf>(draft_block * draft_inner);
        base = gpu.template make<Bf>(draft_block * padded_vocab);
        state = gpu.template make<Bf>(draft_rank);
        latent = gpu.template make<Bf>(draft_rank);
        frnn = gpu.template make<Bf>(width);
        walk = gpu.template make<int>(draft_block);
        failed = gpu.template make<int>(1);
        delta = gpu.template make<float>(draft_block * width);
        const int scratch_span = proposal_window ? std::max(window, proposal_window) : m.length;
        const int slots = ((scratch_span + draft_block + draft_keys - 1) / draft_keys + 1) * draft_block * heads;
        parts = gpu.template make<float>(slots * head_dim);
        part_ml = gpu.template make<float>(slots * 2);
        context = gpu.template make<float>(draft_block * 3 * draft_rank);
        scores = gpu.template make<float>(padded_vocab);
        anchor_embed = gpu.template make<float>(width);
        picked = gpu.template make<Pick>(1);
        device_position = gpu.template make<int>(1);
        if (use_int8_ffn) {
            ffn_input = gpu.template make<int8_t>(draft_block * draft_inner);
            ffn_input_scale = gpu.template make<float>(draft_block);
            ffn_dots = gpu.template make<int>(size_t(draft_block) * 2 * draft_inner);
        }
        const char* mode = std::getenv("TF_INKLING_DRAFT_INT8");
        if (!mode || std::strcmp(mode, "base") == 0 || std::strcmp(mode, "both") == 0) {
            static_assert(width % 4 == 0 && draft_block % 4 == 0 && padded_vocab % 4 == 0);
            int8_head = gpu.template make<int8_t>(size_t(padded_vocab) * width);
            head_scale = gpu.template make<float>(padded_vocab);
            int8_input = gpu.template make<int8_t>(draft_block * width);
            input_scale = gpu.template make<float>(draft_block);
            int8_dots = gpu.template make<int>(size_t(draft_block) * padded_vocab);
            draft_quantize_int8<width><<<padded_vocab, 128, 0, m.stream()>>>(m.unembed, int8_head, head_scale);
            if (mode && std::strcmp(mode, "both") == 0) {
                int8_fold = gpu.template make<int8_t>(size_t(padded_vocab) * draft_rank);
                fold_scale = gpu.template make<float>(padded_vocab);
                draft_quantize_int8<draft_rank><<<padded_vocab, 128, 0, m.stream()>>>(fold, int8_fold, fold_scale);
            }
            CUDA(cudaGetLastError());
            CUDA(cudaStreamSynchronize(m.stream()));
        } else if (std::strcmp(mode, "off") != 0) {
            throw std::invalid_argument("TF_INKLING_DRAFT_INT8 must be base, both or off");
        }
    }

    template<class M>
    void commit(M& m, int start, int count, uint32_t last) {
        if (start == 0) {
            end = 0;
            previous_margin = INFINITY;
        }
        if (start != end || count <= 0 || start + count > m.length)
            throw std::logic_error("DSpark commit is out of sequence");
        const auto s = m.stream();
        for (int i = 0; i < draft_layers; ++i) {
            const auto& l = layers[i];
            tf_ink2_dsp_mix<<<count, 256, 0, s>>>(words(taps), alpha + i * draft_taps,
                words(l.ctx_norm), words(x), draft_taps, width, 1e-6f);
            m.gemm(l.kv_ctx, x, qkv, 2 * kv_width, width, count);
            // The beginning of a long prefill chunk has already fallen out of the sliding ring.
            const int first = count > l.ring ? count - l.ring : 0;
            const QkArgs args{words(qkv), nullptr, words(l.k_ctx_norm), nullptr,
                words(kv8 ? m.k_raw : l.k), words(kv8 ? m.v_raw : l.v),
                2 * kv_width, 0, kv_heads, l.ring, start, 1e-6f, 1000000.0f, kv8, first, nullptr};
            tf_ink2_dsp_qk<<<dim3(count - first, kv_heads), 64, 0, s>>>(args);
            if (kv8) inkling_kv::store<true><<<dim3(count - first, kv_heads, 2), head_dim, 0, s>>>(
                words(m.k_raw), words(m.v_raw), l.compressed, kv_heads, l.ring, start, nullptr, first);
        }
        tf_ink2_dsp_mix<<<1, 256, 0, s>>>(words(taps + (count - 1) * draft_taps * width),
            alpha + (draft_taps - 1) * draft_taps, words(markov_norm), words(frnn), draft_taps, width, 1e-6f);
        CUDA(cudaGetLastError());
        end = start + count;
        anchor = last;
    }

    template<class M>
    void propose(M& m, int position, uint32_t pending, int depth, uint32_t* result) {
        if (position != end || position <= 0 || pending >= vocab || depth < 1 || depth > draft_depth)
            throw std::logic_error("invalid DSpark proposal request");
        const auto s = m.stream();
        const int seed[] = {int(anchor), int(pending)};
        CUDA(cudaMemcpyAsync(walk, seed, sizeof(seed), cudaMemcpyHostToDevice, s));
        CUDA(cudaMemcpyAsync(device_position, &position, sizeof(int), cudaMemcpyHostToDevice, s));
        CUDA(cudaMemsetAsync(failed, 0, sizeof(int), s));
        const int chunks = ((proposal_window ? proposal_window : position) + draft_block - 1) / draft_keys + 1;
        auto& graph = graphs[depth - 1];
        if (m.graph_decode && graph.warm) {
            if (graph.exec && graph.global_chunks != chunks) {
                CUDA(cudaGraphExecDestroy(graph.exec));
                graph.exec = nullptr;
            }
            if (!graph.exec) {
                cudaGraph_t capture = nullptr;
                CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                try {
                    propose_body(m, chunks, depth);
                } catch (...) {
                    cudaStreamEndCapture(s, &capture);
                    if (capture) cudaGraphDestroy(capture);
                    throw;
                }
                CUDA(cudaStreamEndCapture(s, &capture));
                const auto status = cudaGraphInstantiate(&graph.exec, capture);
                cudaGraphDestroy(capture);
                CUDA(status);
                graph.global_chunks = chunks;
            }
            CUDA(cudaGraphLaunch(graph.exec, s));
        } else {
            propose_body(m, chunks, depth);
            graph.warm = true;
        }
        int invalid;
        CUDA(cudaMemcpyAsync(&invalid, failed, sizeof(invalid), cudaMemcpyDeviceToHost, s));
        CUDA(cudaMemcpyAsync(result, walk + 2, depth * sizeof(*result), cudaMemcpyDeviceToHost, s));
        if (device_margin)
            CUDA(cudaMemcpyAsync(&previous_margin, device_margin, sizeof(float), cudaMemcpyDeviceToHost, s));
        CUDA(cudaStreamSynchronize(s));
        if (invalid) throw std::runtime_error("non-finite DSpark logits");
        for (int i = 0; i < depth; ++i)
            if (result[i] >= vocab) throw std::runtime_error("invalid DSpark token");
    }

    template<class M>
    void propose_body(M& m, int global_chunks, int depth) {
        const auto s = m.stream();
        m.embed_rows(reinterpret_cast<const uint32_t*>(walk), anchor_embed, 1, true);
        draft_seed<<<dim3((width + 127) / 128, draft_block), 128, 0, s>>>(anchor_embed, mask, resid);
        tf_ink2_dsp_addnorm<<<draft_block, 256, 0, s>>>(words(resid), nullptr, 0, 0,
            words(layers[0].input_norm), words(x), width, 1e-6f);
        for (int i = 0; i < draft_layers; ++i) {
            const auto& l = layers[i];
            m.gemm(l.qkv, x, qkv, draft_qkv, width, draft_block);
            const QkArgs qk{words(qkv), words(l.q_norm), words(l.k_norm), words(q),
                words(kv8 ? m.k_raw : l.k), words(kv8 ? m.v_raw : l.v),
                draft_qkv, heads, kv_heads, l.ring, 0, 1e-6f, 1000000.0f, kv8, 0, device_position};
            tf_ink2_dsp_qk<<<dim3(draft_block, heads + kv_heads), 64, 0, s>>>(qk);
            if (kv8) inkling_kv::store<true><<<dim3(draft_block, kv_heads, 2), head_dim, 0, s>>>(
                words(m.k_raw), words(m.v_raw), l.compressed, kv_heads, l.ring, 0, device_position);
            const int span = i == 1 ? proposal_window : window;
            const DraftRange range{device_position, span, draft_block};
            const int chunks = span ? (span + draft_block + draft_keys - 1) / draft_keys + 1 : global_chunks;
            const AttnArgs a{words(q), words(l.k), words(l.v), parts, part_ml,
                draft_block, heads, kv_heads, l.ring, 0, 0, 0, attention_scale};
            if (kv8 && pipeline_kv)
                tf_ink2_draft_mma_pipeline<<<dim3(1, kv_heads, chunks), 128, 0, s>>>(a, l.compressed, range);
            else if (kv8) tf_ink2_draft_mma<true><<<dim3(1, kv_heads, chunks), 128, 0, s>>>(a, l.compressed, range);
            else tf_ink2_draft_mma<false><<<dim3(1, kv_heads, chunks), 128, 0, s>>>(a, l.compressed, range);
            tf_ink2_dsp_merge<<<draft_block * heads, head_dim, 0, s>>>(parts, part_ml, range, draft_block * heads, words(attn));
            m.gemm(l.wo, attn, delta, width, q_width, draft_block);
            tf_ink2_dsp_addnorm<<<draft_block, 256, 0, s>>>(words(resid), delta, 1, 0,
                words(l.mlp_norm), words(x), width, 1e-6f);
            if (use_int8_ffn)
                project_int8_ffn<width>(m, l.gate_up_int8, l.gate_up_scale, x, gate_up, 2 * draft_inner);
            else
                m.gemm(l.gate_up, x, gate_up, 2 * draft_inner, width, draft_block);
            tf_ink2_dsp_silu<<<dim3((draft_inner + 255) / 256, draft_block), 256, 0, s>>>(
                words(gate_up), words(act), draft_inner);
            if (use_int8_ffn)
                project_int8_ffn<draft_inner>(m, l.down_int8, l.down_scale, act, delta, width);
            else
                m.gemm(l.down, act, delta, width, draft_inner, draft_block);
            const auto* next_gamma = i + 1 == draft_layers ? norm : layers[i + 1].input_norm;
            tf_ink2_dsp_addnorm<<<draft_block, 256, 0, s>>>(words(resid), delta, 1, 0,
                words(const_cast<Bf*>(next_gamma)), words(x), width, 1e-6f);
        }
        if (int8_head) {
            draft_quantize_int8<width><<<draft_block, 128, 0, s>>>(x, int8_input, input_scale);
            const int32_t one = 1, zero = 0;
            BLAS(cublasGemmEx(m.queue.blas, CUBLAS_OP_T, CUBLAS_OP_N, padded_vocab, draft_block, width, &one,
                int8_head, CUDA_R_8I, width, int8_input, CUDA_R_8I, width, &zero,
                int8_dots, CUDA_R_32I, padded_vocab, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
            draft_dequantize_base<<<dim3((padded_vocab + 255) / 256, draft_block), 256, 0, s>>>(
                int8_dots, head_scale, input_scale, base);
        } else {
            m.gemm(m.unembed, x, base, padded_vocab, width, draft_block);
        }
        tf_ink2_dsp_ctx<<<(3 * draft_rank + 7) / 8, 256, 0, s>>>(
            words(x), words(frnn), words(rnn), words(rnn_bias), context, draft_block, width, draft_rank);
        CUDA(cudaMemsetAsync(state, 0, draft_rank * sizeof(Bf), s));
        // The first prediction is already known from the target. Condition subsequent
        // Markov steps on that token while running the original recurrence.
        for (int j = 0; j <= depth; ++j) {
#if TF_OPT_DSP_RNN
            dsp_rnn_project_exact<draft_rank><<<3 * draft_rank / 4, 128, 0, s>>>(context + (j + 1) * 3 * draft_rank,
                words(recurrent_weights), words(markov_w1), walk, j, words(state), recurrent_raw, 2 * draft_rank);
            dsp_rnn_update_exact<draft_rank><<<1, draft_rank, 0, s>>>(recurrent_raw, words(state), words(latent));
#else
            tf_ink2_dsp_rnn<<<1, draft_rank, 0, s>>>(context + (j + 1) * 3 * draft_rank,
                words(rnn), words(markov_w1), walk, j, words(state), words(latent), draft_rank, width);
#endif
            if (j != 0) {
                if (int8_fold) {
                    draft_quantize_int8<draft_rank><<<1, 128, 0, s>>>(latent, int8_input, input_scale);
                    draft_fold_int8<<<(vocab + 7) / 8, 256, 0, s>>>(int8_fold, int8_input, fold_scale, input_scale, scores);
                } else {
                    m.gemm(fold, latent, scores, padded_vocab, draft_rank, 1);
                }
#if TF_OPT_PICK
                fast_pick_tiles<true><<<fast_pick_tile_count, 256, 0, s>>>(
                    scores, 0, base + (j + 1) * padded_vocab, fold_bias, m.pick_scratch);
                fast_pick_merge<<<1, 128, 0, s>>>(m.pick_scratch, picked);
                if (j == 1 && device_margin)
                    dspark_margin<<<1, 128, 0, s>>>(scores, base + (j + 1) * padded_vocab, fold_bias,
                                                     m.pick_scratch, picked, device_margin);
#else
                draft_fold_scores<<<(vocab + 255) / 256, 256, 0, s>>>(scores, base + (j + 1) * padded_vocab, fold_bias);
                pick<<<1, 256, 0, s>>>(scores, picked);
#endif
                draft_keep_pick<<<1, 1, 0, s>>>(picked, walk, j + 1, failed);
            }
        }
        CUDA(cudaGetLastError());
    }
};
