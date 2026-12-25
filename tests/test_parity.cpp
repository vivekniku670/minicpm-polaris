#include "core/gguf.hpp"
#include "core/tokenizer.hpp"
#include "engine/cpu_engine.hpp"
#include "engine/gpu_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace mp;

static float cosine_sim(const float* a, const float* b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

static uint32_t argmax_f(const float* a, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; ++i) {
        if (a[i] > a[best]) best = i;
    }
    return best;
}

int main(int argc, char** argv) {
    const std::string model = (argc > 1) ? argv[1] : "/home/vivekniku670/minicpm_wsp/minicpm_base_copy.gguf";
    GGUFFile gguf;
    std::string err;
    if (!gguf.open(model, &err)) {
        std::cout << "[SKIP] Model not present (" << model << "): " << err << "\n";
        return 0;
    }
    Tokenizer tok;
    if (!tok.load_from_gguf(gguf, &err)) {
        std::cerr << "[FAIL] Tokenizer: " << err << "\n";
        return 1;
    }
    CpuEngine cpu;
    if (!cpu.load(gguf, 64, &err)) {
        std::cerr << "[FAIL] CpuEngine load: " << err << "\n";
        return 1;
    }
    GpuEngine gpu;
    if (!gpu.load(gguf, 64, &err)) {
        std::cerr << "[FAIL] GpuEngine load: " << err << "\n";
        return 1;
    }

    std::cout << "GPU: " << gpu.device_info().name
              << " | platform=" << gpu.device_info().platform_name
              << " | CU=" << gpu.device_info().compute_units
              << " | subgroup_shuffle=" << gpu.device_info().has_subgroup_shuffle
              << " | fp16=" << gpu.device_info().has_fp16 << "\n";

    // Print VRAM footprint & display-safe reserve info
    const auto st = gpu.stats();
    std::cout << "VRAM: used=" << (st.vram_used_bytes / (1024.0 * 1024.0)) << " MiB"
              << " | repacked_weights=" << (gpu.repacked_weight_bytes() / (1024.0 * 1024.0)) << " MiB"
              << " | raw_weights=" << (st.weight_bytes / (1024.0 * 1024.0)) << " MiB"
              << " | total=" << (st.vram_total_bytes / (1024.0 * 1024.0)) << " MiB"
              << " | reserve=" << (st.vram_reserve_bytes / (1024.0 * 1024.0)) << " MiB"
              << " | display_safe=" << st.display_safe << "\n";

    // Test multi-token sequence covering BOTH DeltaNet (layers 0-2,4-6...) and Full GQA (layer 3,7...)
    const std::string prompt = "The capital of France is";
    auto ids = tok.encode(prompt, true);
    if (!cpu.prefill(ids, &err) || !gpu.prefill(ids, &err)) {
        std::cerr << "[FAIL] Prefill: " << err << "\n";
        return 1;
    }

    const uint32_t V = cpu.config().n_vocab;
    const float* cl = cpu.get_logits();
    const float* gl = gpu.get_logits();

    float cos = cosine_sim(cl, gl, V);
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < V; ++i) max_abs = std::max(max_abs, std::fabs(cl[i] - gl[i]));
    uint32_t c_top = argmax_f(cl, V);
    uint32_t g_top = argmax_f(gl, V);

    std::cout << "Prefill parity (" << ids.size() << " tok): cos=" << cos
              << " max_abs=" << max_abs
              << " cpu_top=" << c_top << "('" << tok.decode_token(c_top) << "')"
              << " gpu_top=" << g_top << "('" << tok.decode_token(g_top) << "')\n";

    bool ok = (cos > 0.9998f) && (c_top == g_top);

    // Check 3 decode steps + GPU argmax path parity
    int32_t cur = static_cast<int32_t>(c_top);
    for (int step = 0; step < 3; ++step) {
        if (!cpu.forward_token(cur, true, &err)) { std::cerr << err << "\n"; return 1; }
        int32_t g_next = gpu.forward_token_argmax(cur, &err);
        if (g_next < 0) { std::cerr << err << "\n"; return 1; }
        const float* cl2 = cpu.get_logits();
        const float* gl2 = gpu.get_logits();
        float c2 = cosine_sim(cl2, gl2, V);
        int32_t c_next = static_cast<int32_t>(argmax_f(cl2, V));
        std::cout << "Step " << step << ": cos=" << c2
                  << " cpu=" << c_next << "('" << tok.decode_token(c_next) << "')"
                  << " gpu_argmax=" << g_next << "('" << tok.decode_token(g_next) << "')\n";
        ok = ok && (c2 > 0.9998f) && (c_next == g_next);
        cur = c_next;
    }

    // Multi-chunk prefill (24 tokens -> 3 chunks at default prefill_batch=8) vs token-by-token GPU
    const std::string long_prompt =
        "The quick brown fox jumps over the lazy dog while engineers inspect memory bandwidth, "
        "wavefront occupancy, and desktop frame pacing on AMD Polaris.";
    auto long_ids = tok.encode(long_prompt, true);
    gpu.reset();
    for (size_t i = 0; i < long_ids.size(); ++i) {
        const bool need_logits = (i + 1 == long_ids.size());
        if (!gpu.forward_token(long_ids[i], need_logits, &err)) {
            std::cerr << "[FAIL] token-by-token forward: " << err << "\n";
            return 1;
        }
    }
    std::vector<float> seq_logits(gpu.get_logits(), gpu.get_logits() + V);
    uint32_t seq_top = argmax_f(seq_logits.data(), V);

    gpu.reset();
    if (!gpu.prefill(long_ids, &err)) {
        std::cerr << "[FAIL] multi-chunk prefill: " << err << "\n";
        return 1;
    }
    const float* batch_logits = gpu.get_logits();
    float b_cos = cosine_sim(seq_logits.data(), batch_logits, V);
    float b_max_abs = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        b_max_abs = std::max(b_max_abs, std::fabs(seq_logits[i] - batch_logits[i]));
    }
    uint32_t batch_top = argmax_f(batch_logits, V);
    std::cout << "Multi-chunk prefill vs seq (" << long_ids.size() << " tok): cos=" << b_cos
              << " max_abs=" << b_max_abs
              << " seq_top=" << seq_top << "('" << tok.decode_token(seq_top) << "')"
              << " batch_top=" << batch_top << "('" << tok.decode_token(batch_top) << "')\n";
    ok = ok && (b_cos > 0.9998f) && (seq_top == batch_top);

    if (!ok) {
        std::cerr << "[FAIL] CPU/GPU parity check failed!\n";
        return 1;
    }
    std::cout << "[PASS] CPU vs OpenCL GPU parity verified!\n";

    // Unprofiled v2 decode throughput preview (32 greedy tokens, exact full-vocab argmax)
    gpu.reset();
    if (!gpu.prefill(ids, &err)) return 1;
    auto t0 = std::chrono::steady_clock::now();
    int32_t nxt = static_cast<int32_t>(argmax_f(gpu.get_logits(), V));
    int gen = 0;
    for (int i = 0; i < 32; ++i) {
        nxt = gpu.forward_token_argmax(nxt, &err);
        if (nxt < 0) { std::cerr << err << "\n"; return 1; }
        ++gen;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double tps = 1000.0 * gen / ms;
    double gbps = tps * (static_cast<double>(gpu.stats().weight_bytes) / 1e9);
    std::cout << "v2 GPU decode (exact full-vocab argmax): " << gen << " tok in " << ms
              << " ms = " << tps << " tok/s (" << gbps << " GB/s eff weight BW)\n";
    return 0;
}
