    void replay_decode(int start) {
        INK_RANGE("target_graph", start, rows);
        // The segment buffer carries position; only the global attention grid uses its capture bucket.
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
        // The two width-eight oracle calls can keep one row from the second, which verify(1) cannot do alone.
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


    // Price widths on one committed prefix. Only keep() commits the tentative KV and convolution rows.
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
