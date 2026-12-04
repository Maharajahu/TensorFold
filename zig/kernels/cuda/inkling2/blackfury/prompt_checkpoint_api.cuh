extern "C" __declspec(dllexport) int bf_inkling_cache_init(Model* model, uint64_t budget, char* err, size_t cap) {
    try { model->init_prefix(budget); return 0; }
    catch (const std::exception& e) { tf_inkling_mini::error_text(err, cap, e.what()); return 1; }
}
extern "C" __declspec(dllexport) int bf_inkling_cache_state(Model* model, const uint32_t* ids, int count,
        int restore, char* err, size_t cap) {
    try { model->prefix_state(ids, count, restore != 0); return 0; }
    catch (const std::exception& e) { tf_inkling_mini::error_text(err, cap, e.what()); return 1; }
}
