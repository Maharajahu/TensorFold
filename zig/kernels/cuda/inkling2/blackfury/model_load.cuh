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
