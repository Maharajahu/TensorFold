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
        // Plain decode and verify use the same GEMM reduction kernel for each live row.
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
