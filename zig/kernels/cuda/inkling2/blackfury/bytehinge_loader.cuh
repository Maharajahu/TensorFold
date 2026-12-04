// Checked host planner and bounded upload for the v1.0.6 BF16 embedding representation.
struct ByteHingeEmbedding {
    bytehinge::Descriptor* directory = nullptr;
    uint8_t* heap = nullptr;
    bool target_traced = false, draft_traced = false;

    bool load(Checkpoint& cp, cudaStream_t stream) {
        const char* setting = std::getenv("TF_INKLING_BYTEHINGE_EMBED");
        if (!setting || std::strcmp(setting, "0") == 0) return false;
        if (std::strcmp(setting, "1") != 0)
            throw std::invalid_argument("TF_INKLING_BYTEHINGE_EMBED expects 0 or 1");

        constexpr size_t row_bytes = width * sizeof(uint16_t);
        constexpr size_t raw_bytes = size_t(padded_vocab) * row_bytes;
        const auto* raw = static_cast<const uint16_t*>(cp.get("embed.weight", Dtype::bf16, {padded_vocab, width}));
        std::vector<bytehinge::Descriptor> descriptors(padded_vocab);
        size_t bytes = 0;
        unsigned kinds[3]{};
        for (int row = 0; row < padded_vocab; ++row) {
            const uint16_t* data = raw + size_t(row) * width;
            unsigned bad3 = 0, bad4 = 0;
            for (int col = 0; col < width; ++col) {
                const unsigned exponent = (data[col] >> 7) & 255u;
                bad3 += (exponent - bytehinge::base3) > 7u;
                bad4 += (exponent - bytehinge::base4) > 15u;
            }
            unsigned tag = 0, patches = 0;
            size_t selected = row_bytes;
            const auto consider = [&](unsigned id, unsigned bits, unsigned exceptions) {
                const size_t size = (width + bytehinge::groups * bits + 4u * exceptions + 15u) & ~size_t(15);
                if (size < selected) { tag = id; patches = exceptions; selected = size; }
            };
            consider(1, 3, bad3);
            consider(2, 4, bad4);
            descriptors[row] = {uint32_t(bytes / 16), (tag << bytehinge::tag_shift) | patches};
            ++kinds[tag];
            bytes += selected;
        }
        bytes = (bytes + 255) & ~size_t(255);
        const size_t map_bytes = descriptors.size() * sizeof(descriptors[0]);
        if (bytes + map_bytes >= raw_bytes) {
            std::fprintf(stderr, "INKLING_BYTEHINGE_FALLBACK reason=no_memory_gain raw_bytes=%zu encoded_bytes=%zu\n",
                         raw_bytes, bytes + map_bytes);
            return false;
        }
        directory = cp.device.make<bytehinge::Descriptor>(descriptors.size());
        heap = cp.device.make<uint8_t>(bytes);
        CUDA(cudaMemcpyAsync(directory, descriptors.data(), map_bytes, cudaMemcpyHostToDevice, stream));

        constexpr unsigned chunk = 1024;
        constexpr unsigned groups = bytehinge::groups;
        DeviceMemory temporary;
        auto* source = temporary.make<bytehinge::Words>(size_t(chunk) * groups);
        auto* restored = temporary.make<bytehinge::Words>(size_t(chunk) * groups);
        auto* errors = temporary.make<unsigned>(1);
        CUDA(cudaMemsetAsync(errors, 0, sizeof(unsigned), stream));
        for (unsigned first = 0; first < padded_vocab; first += chunk) {
            const unsigned rows = std::min(chunk, unsigned(padded_vocab) - first);
            const unsigned vectors = rows * groups;
            CUDA(cudaMemcpyAsync(source, raw + size_t(first) * width, rows * row_bytes, cudaMemcpyHostToDevice, stream));
            bytehinge::bh_embed_pack<<<rows, 256, 0, stream>>>(source, heap, directory, first, errors);
            bytehinge::restore_batch<<<rows, 256, 0, stream>>>(heap, directory, first, restored);
            bytehinge::bh_embed_equal<<<(vectors + 255)/256, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(source), reinterpret_cast<const uint4*>(restored), vectors, errors);
            CUDA(cudaGetLastError());
        }
        unsigned mismatches;
        CUDA(cudaMemcpyAsync(&mismatches, errors, sizeof(mismatches), cudaMemcpyDeviceToHost, stream));
        CUDA(cudaStreamSynchronize(stream));
        if (mismatches)
            throw std::runtime_error("ByteHinge input embedding failed lossless GPU round-trip: " + std::to_string(mismatches));
        std::fprintf(stderr, "INKLING_BYTEHINGE_EMBED rows=%d width=%d raw_rows=%u rows3=%u rows4=%u raw_bytes=%zu stored_bytes=%zu saved_bytes=%zu verified_bytes=%zu\n",
                     padded_vocab, width, kinds[0], kinds[1], kinds[2], raw_bytes, bytes + map_bytes,
                     raw_bytes - bytes - map_bytes, raw_bytes);
        return true;
    }
};
