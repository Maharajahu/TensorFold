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
        // Require five matching tokens including the pending token and a target-confirmed continuation.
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
