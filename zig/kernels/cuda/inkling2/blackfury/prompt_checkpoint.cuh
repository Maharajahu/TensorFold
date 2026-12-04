    // Global attention rows before the cut cannot change on this single lane.
    // Local attention, its widened mirror, the convolutions and D2 observations
    // wrap or advance during decode. Keep exactly those buffers in a private slot.
    struct CacheRegion { void* live; size_t bytes; };
    std::vector<CacheRegion> prefix_regions;
    unsigned char* prefix_storage = nullptr;
    int prefix_position = 0;

    void init_prefix(uint64_t budget) {
        if (!dflash2 || dspark || !kv8 || prefix_storage)
            throw std::runtime_error("retained prompts require one native FP8 DFlash2 lane");
        CUDA(cudaSetDevice(device));
        auto add = [&](void* ptr, size_t bytes) {
            if (!ptr || !bytes) throw std::logic_error("missing prompt checkpoint state");
            prefix_regions.push_back({ptr, bytes});
        };
        add(conv_storage, size_t(visit_count) * conv_elements * sizeof(Bf));
        for (int i = 0; i < visit_count; ++i) {
            if (!layers[visit_layer[i]].local) continue;
            const Visit& z = visits[i];
            const size_t cells = size_t(z.ring) * kv_heads;
            add(z.compressed.k, cells * head_dim);
            add(z.compressed.v, cells * head_dim);
            add(z.compressed.ks, cells * sizeof(float));
            add(z.compressed.vs, cells * sizeof(float));
            if (z.wide_k) {
                const size_t mirror = size_t(inkling_kv::short_ring) * kv_width * sizeof(Bf);
                add(z.wide_k, mirror);
                add(z.wide_v, mirror);
            }
        }
        add(dflash2->taps_ring, size_t(inkling_d2::ring_rows) * inkling_d2::tap_width * sizeof(Bf));
        size_t bytes = 0;
        for (const auto& region : prefix_regions) bytes += region.bytes;
        if (bytes > budget) throw std::runtime_error("prompt checkpoint needs " + std::to_string(bytes) + " device bytes");
        prefix_storage = mem.make<unsigned char>(bytes);
        std::fprintf(stderr,"INKLING_PROMPT_CACHE bytes=%zu slots=1\n",bytes);
    }

    void prefix_state(const uint32_t* ids_host, int count, bool restore) {
        if (!prefix_storage || !ids_host || count <= 0 || count >= length)
            throw std::invalid_argument("invalid prompt checkpoint");
        if (restore ? count != prefix_position : (staged != 0 || dflash2->end != count || dflash2->absorbed != 0))
            throw std::logic_error("checkpoint is not a committed prefill boundary");
        CUDA(cudaSetDevice(device));
        prefix_position = 0;
        size_t offset = 0;
        for (const auto& region : prefix_regions) {
            void* dst = restore ? region.live : prefix_storage + offset;
            const void* src = restore ? prefix_storage + offset : region.live;
            CUDA(cudaMemcpyAsync(dst, src, region.bytes, cudaMemcpyDeviceToDevice, stream()));
            offset += region.bytes;
        }
        CUDA(cudaStreamSynchronize(stream()));
        if (restore) {
            staged = 0;
            verifying = false;
            decode_steps = 0;
            dflash2->reset();
            dflash2->end = count;
            // Mirrors the ordinary prefill's prompt histogram and reconstructs
            // the target suffix table / history used by D2 proposal selection.
            record_ids(0, ids_host, count);
#ifdef TF_INKLING_PARITY_LOGITS
            load_teacher();
#endif
        }
        prefix_position = count;
    }
