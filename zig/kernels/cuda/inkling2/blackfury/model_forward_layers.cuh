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
            // Each eight-row group has a routing mask; run one causal convolution after both groups.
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
