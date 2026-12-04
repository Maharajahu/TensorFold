// Included inside tf_inkling_mini after the common CUDA memory and loader types.
#pragma once

namespace inkling_d2 {
constexpr int layers = 5, block = 8, hidden = 2304, inner = 6912;
constexpr int head_width = 128, query_heads = 32, kv_heads = 8;
constexpr int query_width = query_heads * head_width, kv_width = kv_heads * head_width;
constexpr int target_taps[] = {5, 23, 41, 48};
constexpr int tap_count = 4, tap_width = tap_count * hidden;
constexpr int context_window = 2048, ring_rows = 2176, ingest_batch = 256;
constexpr int groups = hidden / 16, dynamic_width = 4 * groups;
constexpr int selector_rank = 256, shortlist = 16;
constexpr unsigned mask_token = 200056;
constexpr float eps = 1e-6f, theta = 10000.0f, softcap = 30.0f;
static_assert(width == hidden && visit_count == target_taps[tap_count - 1]);
static_assert(vocab == 200058 && padded_vocab == 201024);

__global__ void begin_block(uint32_t* ids, uint32_t* sequence, uint32_t* anchor,
                            uint32_t pending, uint32_t end) {
    if (threadIdx.x < block) ids[threadIdx.x] = threadIdx.x == 0 ? pending : mask_token;
    if (threadIdx.x == 0) {
        *sequence = pending;
        *anchor = end;
    }
}

__global__ void begin_coupled_block(uint32_t* ids, uint32_t* sequence, uint32_t* anchor,
                            uint32_t pending,uint32_t end,inkling_dflash2_kernels::Coupling* dst,uint64_t seed,double temperature) {
    if (threadIdx.x < block) ids[threadIdx.x] = threadIdx.x == 0 ? pending : mask_token;
    if (threadIdx.x == 0) {
        *sequence = pending;
        *anchor = end;dst->seed=seed;dst->temperature=temperature;
    }
}

template<class T>
__global__ void capture(Bf* staged, const T* src, int tap) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= hidden) return;
    staged[size_t(row) * tap_width + tap * hidden + col] = bf(static_cast<float>(src[size_t(row) * hidden + col]));
}

// Normalized final target rows are already BF16. Preserve their original bits.
__global__ void capture_final(Bf* staged, const Bf* src) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= hidden) return;
    staged[size_t(row) * tap_width + (tap_count - 1) * hidden + col] = src[size_t(row) * hidden + col];
}

__global__ void gather(const Bf* ring, int pos, Bf* taps) {
    const int row = blockIdx.x;
    const Bf* src = ring + size_t((pos + row) % ring_rows) * tap_width;
    Bf* dst = taps + size_t(row) * tap_width;
    for (int col = threadIdx.x; col < tap_width; col += blockDim.x) dst[col] = src[col];
}

__global__ void gather_draft_head(const Bf* src, const uint32_t* ids, Bf* dst) {
    const int r = blockIdx.x;
    for(int c=threadIdx.x; c<hidden; c+=blockDim.x) dst[r*hidden+c]=src[size_t(ids[r])*hidden+c];
}
__global__ void unpack_shortlist(uint32_t* ids, const uint32_t* map, unsigned boundary, unsigned size) {
    const unsigned i=threadIdx.x;
    if(i<size && ids[i]!=0xffffffffu && ids[i]>=boundary) ids[i]=map[ids[i]-boundary];
}
// Matrix fragments are packed once; verification continues to read the canonical target checkpoint.
struct IntProjection { const Bf* canonical; uint4* codes; float* scale; int n,k; };
__device__ float int8_scale(const Bf* row,int k,float* shared) {
    float maximum=0;
    for(int i=threadIdx.x;i<k;i+=blockDim.x) maximum=fmaxf(maximum,fabsf(value(row[i])));
    for(int d=16;d;d>>=1) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,d));
    if(!(threadIdx.x&31)) shared[threadIdx.x>>5]=maximum;
    __syncthreads();
    if(!threadIdx.x){
        float m=0;
        for(int j=0;j<int(blockDim.x)/32;++j) m=fmaxf(m,shared[j]);
        shared[0]=m>0.f ? m/127.f : 1.f;
    }
    __syncthreads();
    return shared[0];
}
__device__ __forceinline__ unsigned word_i8(const Bf* a,float inv){
    unsigned result=0;
    #pragma unroll
    for(int j=0;j<4;++j){
        const int code=max(-127,min(127,__float2int_rn(value(a[j])*inv)));
        result|=(unsigned(code)&255)<<(j*8);
    }
    return result;
}
template<bool weights>
__global__ void quant_int8(const Bf* src,unsigned* codes,float* scales,int k) {
    __shared__ float sh[8];
    const int r=blockIdx.x;
    const Bf* row=src+size_t(r)*k;
    const float scale=int8_scale(row,k,sh);
    if(!threadIdx.x) scales[r]=scale;
    for(int i=threadIdx.x;i<k/4;i+=blockDim.x){
        size_t pos=size_t(r)*(k/4)+i;
        if constexpr(weights){
            const int lane=(r%8)*4+i%4;
            pos=(((size_t(r/16)*(k/32)+i/8)*32+lane)*4)+(i%8/4)*2+(r%16/8);
        }
        codes[pos]=word_i8(row+4*i,1.f/scale);
    }
}
template<class Output>
__global__ void project_int8(IntProjection w,const unsigned* x,const float* xs,Output* y,int m,int pitch){
    const int lane=threadIdx.x%32,g=lane/4,t=lane%4;
    const int tile=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(tile>=w.n/16) return;
    const uint4* packed=w.codes+size_t(tile)*(w.k/32)*32+lane;
    int acc[4]={};
    for(int i=0;i<w.k/32;++i){
        const uint4 a=packed[i*32];
        const unsigned* row=x+size_t(g)*(w.k/4)+i*8+t;
        const unsigned b0=g<m ? row[0]:0, b1=g<m ? row[4]:0;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(acc[0]),"+r"(acc[1]),"+r"(acc[2]),"+r"(acc[3])
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
    }
    #pragma unroll
    for(int i=0;i<4;++i){
        const int r=t*2+i%2, c=tile*16+g+i/2*8;
        if(r<m){
            if constexpr(std::is_same_v<Output,int>)y[size_t(r)*pitch+c]=acc[i];
            else y[size_t(r)*pitch+c]=bf((float(acc[i])*w.scale[c])*xs[r]);
        }
    }
}
struct Layer {
    Bf *in_norm, *post_norm, *q_norm, *k_norm;
    Bf *q, *k, *v, *o, *gate, *up, *down;
    Bf *attn_dynamic, *attn_base, *mlp_dynamic, *mlp_base;
};
}  // namespace inkling_d2

struct DFlash2 {
    int end = 0, absorbed = 0;
    uint64_t proposals = 0, projected_rows = 0;
    int batch;
    cublasHandle_t blas;
    cudaStream_t queue;
    inkling_d2::Layer weights[inkling_d2::layers]{};
    Bf *fc, *hidden_norm, *final_norm, *head, *selector_projection, *predecessor, *successor;
    Bf *staged, *taps_ring, *taps, *fused, *normalized, *k_context, *v_context;
    Bf *cache, *x, *convolved, *dynamic, *q_raw, *k_raw, *v_raw, *q, *kb, *vb, *attention;
    Bf *linear_out, *conv_out, *gate, *up, *activation, *logits, *selector_features;
    float *residual, *attention_partials, *top_values;
    uint32_t *ids, *sequence, *top_ids;
    uint32_t* anchor;
    inkling_dflash2_kernels::Coupling* coupled=nullptr;
    double alpha=0;
    bool dual_policy=std::getenv("BF_D2_DUAL")!=nullptr, copy_regime=false;
    int completed_window[16]{},window_sum=0,windows_seen=0,proposal_start=-1,copy_rounds=0,noise_rounds=0,transitions=0;
    cudaGraphExec_t proposal_graphs[inkling_d2::block]{};
    bool warmed[inkling_d2::block]{};
    bool graph_enabled;
    std::vector<inkling_d2::IntProjection> int_plans;
    unsigned* int_x=nullptr;
    float* int_scales=nullptr;
    int head_prefix=padded_vocab, extension=0;
    std::vector<unsigned> prompt_freq;
    uint32_t* extension_ids=nullptr;
    Bf* extension_weights=nullptr;
    bool head_prepared=false;
    void note_prompt(const uint32_t* tokens,int n){
        if(extension && !head_prepared)
            for(int i=0;i<n;++i) if(tokens[i]>=unsigned(head_prefix)) ++prompt_freq[tokens[i]-head_prefix];
    }
    void prepare_head(){
        if(!extension || head_prepared) return;
        // Keep the high-ID special tokens and fill the remaining rows from the request itself.
        std::vector<uint32_t> order(prompt_freq.size());
        for(size_t i=0;i<order.size();++i)order[i]=uint32_t(i)+head_prefix;
        auto earlier=[&](uint32_t a,uint32_t b){
            const unsigned a_special=a>=199998,b_special=b>=199998;
            if(a_special!=b_special) return a_special>b_special;
            const auto fa=prompt_freq[a-head_prefix], fb=prompt_freq[b-head_prefix];
            return fa!=fb ? fa>fb : a<b;
        };
        std::partial_sort(order.begin(),order.begin()+extension,order.end(),earlier);
        CUDA(cudaMemcpyAsync(extension_ids,order.data(),size_t(extension)*sizeof(uint32_t),cudaMemcpyHostToDevice,queue));
        inkling_d2::gather_draft_head<<<extension,256,0,queue>>>(head,extension_ids,extension_weights);
        CUDA(cudaStreamSynchronize(queue));
        head_prepared=true;
    }
    bool confidence = std::getenv("TF_INKLING_D2_CONFIDENCE") != nullptr;
    int hits[7]{}, seen[7]{}, buckets[inkling_d2::block]{};
    int last_position = -1, last_depth = 0, trims = 0;
    void observe(int position, int proposed, int accepted) {
        if (position != last_position || proposed != last_depth) return;
        for (int j = 0; j < proposed && j <= accepted; ++j) {
            ++seen[buckets[j]];
            if (j < accepted) ++hits[buckets[j]];
        }
        last_position = -1;
    }
    inkling_dflash2_kernels::RankKey* rank_lists;
    static constexpr int tiles = (vocab + inkling_dflash2_kernels::shortlist_tile - 1) /
                                 inkling_dflash2_kernels::shortlist_tile;
    static_assert(tiles <= 256);

    template<class M>
    DFlash2(M& m, void* donor, Loader loader)
        : batch(m.batch), blas(m.queue.blas), queue(m.stream()), head(m.unembed) {
        using namespace inkling_d2;
        using namespace inkling_dflash2_kernels;
        auto& mem = m.mem;
        graph_enabled = m.graph_decode;
        if(const char* p=std::getenv("TF_INKLING_D2_HEAD_PREFIX")){
            head_prefix=std::stoi(p);
            if(head_prefix<1024 || head_prefix>vocab || head_prefix%256) throw std::invalid_argument("D2 head prefix must be a multiple of 256");
        }
        if(const char* p=std::getenv("TF_INKLING_D2_HEAD_EXTENSION")){
            extension=std::stoi(p);
            if(extension<256 || extension%256 || head_prefix+extension>vocab)
                throw std::invalid_argument("invalid D2 draft vocabulary extension");
            prompt_freq.resize(vocab-head_prefix);
            extension_ids=mem.template make<uint32_t>(extension);
            extension_weights=mem.template make<Bf>(size_t(extension)*hidden);
        }
        if(head_prefix!=padded_vocab) std::fprintf(stderr,"INKLING_D2_DRAFT_HEAD prefix=%d extra=%d target_vocab=%d\n",head_prefix,extension,vocab);
        anchor = mem.template make<uint32_t>(1);
        if(const char* v=std::getenv("BF_D2_COUPLED")){
            alpha=std::stod(v);
            if(!std::isfinite(alpha) || alpha<=0 || alpha>1)throw std::invalid_argument("BF_D2_COUPLED must be in (0,1]");
            coupled=mem.template make<inkling_dflash2_kernels::Coupling>(1);
        }
        Checkpoint cp{mem, donor, loader, ""};
        fc = cp.bf16("fc.weight", {hidden, tap_width});
        hidden_norm = cp.bf16("hidden_norm.weight", {hidden});
        final_norm = cp.bf16("norm.weight", {hidden});
        selector_projection = cp.bf16("candidate_selector.hidden_projection.weight", {selector_rank, hidden});
        predecessor = cp.bf16("candidate_selector.predecessor_codebook", {padded_vocab, selector_rank});
        successor = cp.bf16("candidate_selector.successor_codebook", {padded_vocab, selector_rank});
        for (int i = 0; i < layers; ++i) {
            auto& w = weights[i];
            const std::string p = "layers." + std::to_string(i) + ".";
            const std::string a = p + "self_attn.";
            w.in_norm = cp.bf16(p + "input_layernorm.weight", {hidden});
            w.post_norm = cp.bf16(p + "post_attention_layernorm.weight", {hidden});
            w.q_norm = cp.bf16(a + "q_norm.weight", {head_width});
            w.k_norm = cp.bf16(a + "k_norm.weight", {head_width});
            w.q = mem.template make<Bf>(size_t(query_width + 2 * inkling_d2::kv_width) * hidden);
            w.k = w.q + size_t(query_width) * hidden;
            w.v = w.k + size_t(inkling_d2::kv_width) * hidden;
            cp.put_bf16(a + "q_proj.weight", {query_width, hidden}, w.q);
            cp.put_bf16(a + "k_proj.weight", {inkling_d2::kv_width, hidden}, w.k);
            cp.put_bf16(a + "v_proj.weight", {inkling_d2::kv_width, hidden}, w.v);
            w.o = cp.bf16(a + "o_proj.weight", {hidden, query_width});
            w.gate = mem.template make<Bf>(size_t(2 * inner) * hidden);
            w.up = w.gate + size_t(inner) * hidden;
            cp.put_bf16(p + "mlp.gate_proj.weight", {inner, hidden}, w.gate);
            cp.put_bf16(p + "mlp.up_proj.weight", {inner, hidden}, w.up);
            w.down = cp.bf16(p + "mlp.down_proj.weight", {hidden, inner});
            w.attn_dynamic = cp.bf16(p + "attention_conv.kernel_projection.weight", {dynamic_width, hidden});
            w.attn_base = cp.bf16(p + "attention_conv.base_kernel", {2, 2, hidden});
            w.mlp_dynamic = cp.bf16(p + "mlp_conv.kernel_projection.weight", {dynamic_width, hidden});
            w.mlp_base = cp.bf16(p + "mlp_conv.base_kernel", {2, 2, hidden});
        }
        auto buffer = [&](size_t n) { return mem.template make<Bf>(n); };
        staged = buffer(size_t(std::min(batch, ring_rows)) * tap_width);
        taps_ring = buffer(size_t(ring_rows) * tap_width);
        taps = buffer(ingest_batch * tap_width);
        fused = buffer(ingest_batch * hidden);
        normalized = buffer(ingest_batch * hidden);
        k_context = buffer(ingest_batch * 2 * inkling_d2::kv_width);
        v_context = k_context + inkling_d2::kv_width;
        cache = buffer(size_t(layers) * 2 * ring_rows * inkling_d2::kv_width);
        x = buffer(block * hidden);
        convolved = buffer(block * hidden);
        dynamic = buffer(block * dynamic_width);
        q_raw = buffer(block * (query_width + 2 * inkling_d2::kv_width));
        k_raw = q_raw + query_width;
        v_raw = k_raw + inkling_d2::kv_width;
        q = buffer(block * query_width);
        kb = buffer(block * inkling_d2::kv_width);
        vb = buffer(block * inkling_d2::kv_width);
        attention = buffer(block * query_width);
        linear_out = buffer(block * hidden);
        conv_out = buffer(block * hidden);
        gate = buffer(block * 2 * inner);
        up = gate + inner;
        activation = buffer(block * inner);
        logits = buffer(size_t(block - 1) * padded_vocab);
        selector_features = buffer((block - 1) * selector_rank);
        residual = mem.template make<float>(block * hidden);
        constexpr int max_chunks = (context_window + block + CHUNK - 1) / CHUNK;
        attention_partials = mem.template make<float>(block * query_heads * max_chunks * PART);
        top_values = mem.template make<float>((block - 1) * shortlist);
        ids = mem.template make<uint32_t>(block);
        sequence = mem.template make<uint32_t>(2 * block);
        top_ids = mem.template make<uint32_t>((block - 1) * shortlist);
        rank_lists = mem.template make<RankKey>((block - 1) * tiles * shortlist);
        if(const char* mode=std::getenv("TF_INKLING_D2_INT8")){
            const std::string choice(mode);
            if(choice!="head" && choice!="core" && choice!="all") throw std::invalid_argument("invalid D2 INT8 selection");
            int_x=mem.template make<unsigned>(size_t(block)*tap_width/4);
            int_scales=mem.template make<float>(block);
            size_t bytes=0;
            auto add=[&](Bf* w,int n,int k){
                if(n%16 || k%32 || k>tap_width) throw std::logic_error("unsupported D2 INT8 shape");
                IntProjection plan{w,mem.template make<uint4>(size_t(n)*k/16),mem.template make<float>(n),n,k};
                quant_int8<true><<<n,256,0,queue>>>(w,reinterpret_cast<unsigned*>(plan.codes),plan.scale,k);
                int_plans.push_back(plan);
                bytes+=size_t(n)*(k+sizeof(float));
            };
            if(choice!="core") add(head,padded_vocab,hidden);
            if(choice!="head"){
                for(auto& w:weights){
                    add(w.q,query_width+2*inkling_d2::kv_width,hidden); add(w.k,2*inkling_d2::kv_width,hidden);
                    add(w.o,hidden,query_width);add(w.gate,2*inner,hidden);add(w.down,hidden,inner);
                }
                add(fc,hidden,tap_width);
            }
            CUDA(cudaStreamSynchronize(queue));
            std::fprintf(stderr,"INKLING_D2_INT8 mode=%s matrices=%zu packed_bytes=%zu target=canonical\n",mode,int_plans.size(),bytes);
        }
    }

    ~DFlash2() {
        for (auto graph : proposal_graphs) if (graph) cudaGraphExecDestroy(graph);
    }

    // Align cuBLAS input/output layout with the engine's BF16 row representation.
    void project(const Bf* weight, const Bf* input, Bf* output, int cols, int in, int n, int leading=0) {
        if(n<=inkling_d2::block) for(const auto& p:int_plans){
            if(p.canonical==weight && p.n==cols && p.k==in){
                inkling_d2::quant_int8<false><<<n,128,0,queue>>>(input,int_x,int_scales,in);
                inkling_d2::project_int8<<<(cols+63)/64,128,0,queue>>>(p,int_x,int_scales,output,n,leading?leading:cols);
                return;
            }
        }
        const float one = 1.0f, zero = 0.0f;
        BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, n, in,
            &one, weight, CUDA_R_16BF, in, input, CUDA_R_16BF, in,
            &zero, output, CUDA_R_16BF, leading ? leading : cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    static const uint16_t* words(const Bf* data) { return reinterpret_cast<const uint16_t*>(data); }
    static uint16_t* words(Bf* data) { return reinterpret_cast<uint16_t*>(data); }

    Bf* keys(int layer) { return cache + size_t(layer) * 2 * inkling_d2::ring_rows * inkling_d2::kv_width; }
    Bf* values(int layer) { return keys(layer) + size_t(inkling_d2::ring_rows) * inkling_d2::kv_width; }

    void reset() {
        std::fill_n(completed_window,16,0);window_sum=windows_seen=copy_rounds=noise_rounds=transitions=0;
        proposal_start=-1;copy_regime=false;
        std::fill_n(seen, 7, 0);
        std::fill_n(hits, 7, 0);
        last_position = -1;
        trims = 0;
        end = 0;
        absorbed = 0;
        head_prepared=false;
        std::fill(prompt_freq.begin(),prompt_freq.end(),0u);
    }

    void stage(int visit, const float* input, int n) {
        using namespace inkling_d2;
        for (int tap = 0; tap < tap_count - 1; ++tap) {
            if (visit != target_taps[tap]) continue;
            if (n < 1 || n > batch) throw std::logic_error("invalid Inkling DFlash2 tap batch");
            const int keep = std::min(n, ring_rows);
            capture<<<dim3((hidden + 127) / 128, keep), 128, 0, queue>>>(
                staged, input + size_t(n - keep) * hidden, tap);
            return;
        }
    }

    void stageFinal(const Bf* input, int n) {
        using namespace inkling_d2;
        if (n < 1 || n > batch) throw std::logic_error("invalid Inkling DFlash2 final tap batch");
        capture_final<<<dim3((hidden + 127) / 128, n), 128, 0, queue>>>(staged, input);
    }

    void commit(int n) {
        if(dual_policy && proposal_start==end){
            const int i=windows_seen%16;
            window_sum+=n-completed_window[i];completed_window[i]=n;++windows_seen;proposal_start=-1;
            bool old=copy_regime;
            if(windows_seen>=16){
                if(window_sum>=84)copy_regime=true;
                else if(window_sum<=72)copy_regime=false;
            }
            transitions+=old!=copy_regime;
            if(windows_seen%128==0 || end+n>=131065)std::fprintf(stderr,"BF_D2_DUAL windows=%d copied_mode=%d noise_mode=%d transitions=%d\n",windows_seen,copy_rounds,noise_rounds,transitions);
        }
        using namespace inkling_d2;
        if (n < 1 || n > batch) throw std::logic_error("invalid Inkling DFlash2 committed prefix");
        const int keep = std::min(n, ring_rows);
        const int skip = n - keep;
        const int slot = (end + skip) % ring_rows;
        const int first = std::min(keep, ring_rows - slot);
        constexpr size_t row_bytes = tap_width * sizeof(Bf);
        CUDA(cudaMemcpyAsync(taps_ring + size_t(slot) * tap_width,
                             staged, first * row_bytes, cudaMemcpyDeviceToDevice, queue));
        if (first < keep)
            CUDA(cudaMemcpyAsync(taps_ring, staged + size_t(first) * tap_width,
                                 (keep - first) * row_bytes, cudaMemcpyDeviceToDevice, queue));
        end += n;
    }

    void absorb() {
        using namespace inkling_d2;
        using namespace inkling_dflash2_kernels;
        // Project only the live tail. Rejected target rows were never committed.
        for (int pos = std::max(absorbed, end - context_window - block); pos < end;) {
            const int n = std::min(ingest_batch, end - pos);
            const auto count = unsigned(n);
            gather<<<n, 256, 0, queue>>>(taps_ring, pos, taps);
            project(fc, taps, fused, hidden, tap_width, n);
            tf_ink2_df2_norm16<<<n, 256, 0, queue>>>(words(fused), words(hidden_norm),
                NormArgs{count, hidden, eps, 0}, words(normalized));
            for (int i = 0; i < layers; ++i) {
                const auto& w = weights[i];
                project(w.k, normalized, k_context, 2 * inkling_d2::kv_width, hidden, n);
                tf_ink2_df2_ctx_kv<<<dim3(inkling_d2::kv_heads, n), 32, 0, queue>>>(
                    words(k_context), words(v_context), words(w.k_norm),
                    CtxArgs{count, unsigned(pos), ring_rows, eps, theta}, words(keys(i)), words(values(i)));
            }
            projected_rows += n;
            pos += n;
        }
        absorbed = end;
    }

    template<class M>
    int propose(M& model, uint32_t pending, int depth, uint32_t* host_out, bool adaptive) {
        using namespace inkling_d2;
        using namespace inkling_dflash2_kernels;
        if (end <= 0 || pending >= vocab || depth < 1 || depth >= block || !host_out)
            throw std::logic_error("invalid Inkling DFlash2 proposal request");
        prepare_head();
        absorb();
        const unsigned begin = unsigned(std::max(0, end + 1 - context_window));
        const unsigned retained = unsigned(end) - begin;
        const unsigned chunks = (retained + block + CHUNK - 1) / CHUNK;
        const AttendArgs args{block, unsigned(end), 0, begin, retained, retained + block,
                             context_window, ring_rows, chunks, 1.0f / sqrtf(float(head_width))};
        if(coupled){
            const auto& r=model.sampling;
            double factor=alpha;
            if(dual_policy){
                proposal_start=end;
                if(copy_regime){factor=0.;++copy_rounds;}else ++noise_rounds;
            }
            const double t=(r.top_k==0 && r.top_p==1. && r.min_p==0.)?factor*r.temperature:0.;
            if(!proposals)std::fprintf(stderr,"BF_D2_COUPLED alpha=%.3f effective_T=%.3f pos=%d seed=%llu\n",alpha,t,end,(unsigned long long)r.seed);
            begin_coupled_block<<<1,32,0,queue>>>(ids,sequence,anchor,pending,unsigned(end),coupled,r.seed,t);
        }else begin_block<<<1, 32, 0, queue>>>(ids, sequence, anchor, pending, unsigned(end));
        const auto enqueue = [&]() {
        model.embed_rows(ids, residual, block, true);

        const auto norm = [&](const Bf* weight, bool add) {
            tf_ink2_df2_norm<<<block, 256, 0, queue>>>(residual, words(conv_out), words(weight),
                NormArgs{block, hidden, eps, unsigned(add)}, words(x));
        };
        const auto conv = [&](const Bf* input, const Bf* base, unsigned side, Bf* output) {
            tf_ink2_df2_conv<<<dim3((hidden + 255) / 256, block), 256, 0, queue>>>(
                words(input), words(dynamic), words(base), ConvArgs{block, hidden, block, groups, side}, words(output));
        };
        for (int i = 0; i < layers; ++i) {
            const auto& w = weights[i];
            norm(w.in_norm, i != 0);
            project(w.attn_dynamic, x, dynamic, dynamic_width, hidden, block);
            conv(x, w.attn_base, 0, convolved);
            project(w.q, convolved, q_raw, query_width + 2 * inkling_d2::kv_width, hidden, block);
            tf_ink2_df2_block_qkv<<<dim3(query_heads + inkling_d2::kv_heads, block), 32, 0, queue>>>(
                words(q_raw), words(k_raw), words(v_raw), words(w.q_norm), words(w.k_norm),
                BlockQkvArgs{block, block, 0, eps, theta}, words(q), words(kb), words(vb), anchor);
            tf_ink2_df2_attend<<<dim3(inkling_d2::kv_heads, block, chunks), 32, 0, queue>>>(
                words(q), words(kb), words(vb), words(keys(i)), words(values(i)), args, attention_partials, anchor);
            tf_ink2_df2_attend_merge<<<dim3(query_heads, block), 32, 0, queue>>>(
                attention_partials, args, words(attention));
            project(w.o, attention, linear_out, hidden, query_width, block);
            conv(linear_out, w.attn_base, 1, conv_out);
            norm(w.post_norm, true);
            project(w.mlp_dynamic, x, dynamic, dynamic_width, hidden, block);
            conv(x, w.mlp_base, 0, convolved);
            project(w.gate, convolved, gate, 2 * inner, hidden, block);
            tf_ink2_df2_silu_mul<<<(block * inner + 255) / 256, 256, 0, queue>>>(
                words(gate), words(up), ActArgs{block * inner, inner}, words(activation));
            project(w.down, activation, linear_out, hidden, inner, block);
            conv(linear_out, w.mlp_base, 1, conv_out);
        }
        norm(final_norm, true);
        const int pitch=head_prefix+extension;
        project(head,x+hidden,logits,head_prefix,hidden,depth,pitch);
        if(extension) project(extension_weights,x+hidden,logits+head_prefix,extension,hidden,depth,pitch);
        project(selector_projection, x + hidden, selector_features, selector_rank, hidden, depth);
        const auto active=unsigned(std::min(pitch,vocab));
        const int used_tiles=(active+shortlist_tile-1)/shortlist_tile;
        const TopkArgs rank_args{unsigned(depth),active,shortlist,unsigned(pitch)};
        rank_tiles<<<dim3(used_tiles, depth), 128, 0, queue>>>(words(logits), rank_args, rank_lists);
        merge_tiles<<<depth, 256, 0, queue>>>(words(logits), rank_args, rank_lists, used_tiles, top_values, top_ids);
        if(extension) unpack_shortlist<<<1,128,0,queue>>>(top_ids,extension_ids,head_prefix,depth*shortlist);
        if(coupled)bf_inkling_d2_coupled_walk<<<1,256,0,queue>>>(top_values,top_ids,words(selector_features),
            words(predecessor),words(successor),WalkArgs{unsigned(depth),selector_rank,shortlist,vocab,softcap},sequence,anchor,coupled);
        else tf_ink2_df2_walk<<<1, 256, 0, queue>>>(top_values, top_ids, words(selector_features),
            words(predecessor), words(successor), WalkArgs{unsigned(depth), selector_rank, shortlist, vocab, softcap},
            sequence);
        };
        // Retained keys and all launch shapes are constant once the window is full.
        // The two kernels that consume the absolute position read it from this stream.
        const bool stable = graph_enabled && end >= context_window;
        if (!stable || !warmed[depth]) {
            enqueue();
            if (stable) warmed[depth] = true;
        } else {
            auto& executable = proposal_graphs[depth];
            if (!executable) {
                cudaGraph_t graph = nullptr;
                CUDA(cudaStreamBeginCapture(queue, cudaStreamCaptureModeThreadLocal));
                try {
                    enqueue();
                } catch (...) {
                    cudaStreamEndCapture(queue, &graph);
                    if (graph) cudaGraphDestroy(graph);
                    throw;
                }
                CUDA(cudaStreamEndCapture(queue, &graph));
                auto result = cudaGraphInstantiate(&executable, graph);
                cudaGraphDestroy(graph);
                CUDA(result);
            }
            CUDA(cudaGraphLaunch(executable, queue));
        }
        CUDA(cudaGetLastError());
        uint32_t reply[2 * block];
        const bool select = confidence && adaptive;
        CUDA(cudaMemcpyAsync(select ? reply : host_out, sequence + 1, (select ? 2 : 1) * depth * sizeof(*host_out), cudaMemcpyDeviceToHost, queue));
        CUDA(cudaStreamSynchronize(queue));
        if (select) std::copy_n(reply, depth, host_out);
        for (int i = 0; i < depth; ++i)
            if (host_out[i] >= vocab) throw std::runtime_error("invalid Inkling DFlash2 proposal token");
        if (++proposals == 1)
            std::fprintf(stderr, "INKLING_DFLASH2_FIRST pos=%d context_rows=%u projected_rows=%llu depth=%d pending=%u first=%u weights=bf16\n",
                         end, retained, static_cast<unsigned long long>(projected_rows), depth, pending, host_out[0]);
        if (!select) return depth;
        // Measured total round cost for widths 1..7 on the RTX 5090.
        constexpr float cost[] = {13.2f,14.1f,14.4f,15.4f,15.9f,16.4f,17.0f};
        constexpr float prior[] = {.22f,.34f,.46f,.59f,.73f,.85f,.94f};
        constexpr float edges[] = {.25f,.75f,1.5f,3.f,6.f,12.f};
        float prefix = 1.f, expected = 1.f, best = -1.f;
        int chosen = depth;
        for (int j = 0; j < depth; ++j) {
            float margin;
            std::memcpy(&margin, reply + depth + j, sizeof(float));
            int b = int(std::upper_bound(edges, edges + 6, margin) - edges);
            buckets[j] = b;
            prefix *= (hits[b] + 8.f * prior[b]) / (seen[b] + 8.f);
            expected += prefix;
            const float rate = expected / cost[j];
            if ((j+1 >= 3 || j+1 == depth) && rate > best) { best = rate; chosen = j+1; }
        }
        if (chosen < depth && ++trims == 1)
            std::fprintf(stderr, "INKLING_D2_CONFIDENCE_TRIM pos=%d requested=%d verified=%d\n", end, depth, chosen);
        last_depth = chosen;
        last_position = end;
        return chosen;
    }
};
