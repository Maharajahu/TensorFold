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
        // Keep a tile-aligned halo for both three-input convolutions and produce every KV row.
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
        // Initialize the discarded leading halo to preserve GEMM segment boundaries on fresh scratch.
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
        // Local visits retain recent rows and share a prompt working ring on one stream.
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
                // All query lanes are live beyond the learned relative-bias table for this prefix.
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
                        // Poison trailing columns so a missed tile cannot inherit the control output.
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
        // Keep the original 2,048-row GEMM boundaries and short tail when dropping dead queries.
        const int trim=last_compact?(final_skip(z)/2048)*2048:0;
        if(trim){
            // After committing attention history, only the suffix needs output projection and convolution.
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
