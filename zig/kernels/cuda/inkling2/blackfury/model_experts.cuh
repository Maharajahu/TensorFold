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
        // Read the original activation before DOWN reuses its buffer for GEMM output.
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
