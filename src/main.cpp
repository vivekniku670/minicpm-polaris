#include "core/gguf.hpp"
#include "core/sampling.hpp"
#include "core/tokenizer.hpp"
#include "engine/cpu_engine.hpp"
#ifdef MINICPM_HAS_OPENCL
#include "engine/gpu_engine.hpp"
#endif
#include "server/http_server.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace mp;

namespace {

HttpServer* g_active_server = nullptr;

void on_signal(int) {
    if (g_active_server) g_active_server->stop();
}

struct CliArgs {
    std::string cmd;
    std::string model = "/home/vivekniku670/minicpm_wsp/minicpm_base_copy.gguf";
#ifdef MINICPM_HAS_OPENCL
    std::string backend = "gpu";
#else
    std::string backend = "cpu";
#endif
    uint32_t ctx = 2048;
    float temp = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float repeat_penalty = 1.0f;
    uint32_t max_tokens = 128;
    uint32_t prompt_tokens = 0;
    uint32_t gen_tokens = 64;
    std::string prompt = "The capital of France is";
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    bool think = false;
    bool json = false;

    // Display-driver GPU safety defaults
    uint32_t vram_reserve_mb = 640;
    uint32_t prefill_batch = 8;
    uint32_t yield_ms = 1;
    bool flush_per_layer = true;
    bool display_safe = true;
    bool max_speed = false;
    bool reserve_explicit = false;
};

void print_usage() {
    std::cout <<
        "Usage: minicpm-polaris <command> [options]\n"
        "\n"
        "Commands:\n"
        "  inspect    Inspect GGUF metadata, architecture, and tensor summary\n"
        "  generate   Single-shot text generation (--prompt ...)\n"
        "  chat       Interactive terminal chat session\n"
        "  bench      Prefill + decode benchmark (supports --prompt-tokens, --gen-tokens, --json)\n"
        "  profile    Per-kernel OpenCL profile (avg us, max ms, effective GB/s)\n"
        "  serve      OpenAI-compatible HTTP/SSE API server + live telemetry Web UI\n"
        "  verify     CPU vs OpenCL GPU cosine/top-1 + multi-chunk prefill parity check\n"
        "\n"
        "Options:\n"
        "  --model <path>           GGUF model path\n"
        "  --backend cpu|gpu        Execution backend (default: gpu when OpenCL enabled)\n"
        "  --ctx <n>                Max context length (default: 2048)\n"
        "  --prompt <text>          Prompt text\n"
        "  --prompt-tokens <n>      Build repeated prompt of exactly n tokens (bench/profile)\n"
        "  --gen-tokens <n>         Tokens to generate in bench/profile (default: 64)\n"
        "  --max-tokens <n>         Max tokens to generate in generate/chat (default: 128)\n"
        "  --temp <f>               Sampling temperature, 0=greedy (default: 0.0)\n"
        "  --top-k <n>              Top-k sampling (default: 0)\n"
        "  --top-p <f>              Top-p sampling (default: 1.0)\n"
        "  --repeat-penalty <f>     Repeat penalty (default: 1.0)\n"
        "  --think                  Enable Qwen3.5/MiniCPM thinking tag\n"
        "  --host <ip>              Server bind host (default: 127.0.0.1)\n"
        "  --port <n>               Server port (default: 8080)\n"
        "  --json                   Emit machine-readable JSON (bench)\n"
        "\n"
        "GPU Display-Driver Safety Options (active by default):\n"
        "  --vram-reserve-mb <n>    Keep at least n MiB VRAM free for display (default: 640)\n"
        "  --prefill-batch <1..16>  Chunk size for prefill kernels (default: 8)\n"
        "  --yield-ms <n>           Pause ms between prefill chunks (default: 1)\n"
        "  --no-flush-per-layer     Disable per-layer command queue flushes\n"
        "  --max-speed              Preset: prefill-batch=16, yield-ms=0, no-flush-per-layer\n";
}

bool parse_args(int argc, char** argv, CliArgs& a) {
    if (argc < 2) {
        print_usage();
        return false;
    }
    a.cmd = argv[1];
    if (a.cmd == "-h" || a.cmd == "--help") {
        print_usage();
        return false;
    }
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (k == "--model") { if (auto* v = need("--model")) a.model = v; else return false; }
        else if (k == "--backend") { if (auto* v = need("--backend")) a.backend = v; else return false; }
        else if (k == "--ctx") { if (auto* v = need("--ctx")) a.ctx = static_cast<uint32_t>(std::stoul(v)); else return false; }
        else if (k == "--temp") { if (auto* v = need("--temp")) a.temp = std::stof(v); else return false; }
        else if (k == "--top-k") { if (auto* v = need("--top-k")) a.top_k = std::stoi(v); else return false; }
        else if (k == "--top-p") { if (auto* v = need("--top-p")) a.top_p = std::stof(v); else return false; }
        else if (k == "--repeat-penalty") { if (auto* v = need("--repeat-penalty")) a.repeat_penalty = std::stof(v); else return false; }
        else if (k == "--max-tokens") { if (auto* v = need("--max-tokens")) a.max_tokens = static_cast<uint32_t>(std::stoul(v)); else return false; }
        else if (k == "--prompt-tokens") { if (auto* v = need("--prompt-tokens")) a.prompt_tokens = static_cast<uint32_t>(std::stoul(v)); else return false; }
        else if (k == "--gen-tokens") { if (auto* v = need("--gen-tokens")) a.gen_tokens = static_cast<uint32_t>(std::stoul(v)); else return false; }
        else if (k == "--prompt") { if (auto* v = need("--prompt")) a.prompt = v; else return false; }
        else if (k == "--host") { if (auto* v = need("--host")) a.host = v; else return false; }
        else if (k == "--port") { if (auto* v = need("--port")) a.port = static_cast<uint16_t>(std::stoul(v)); else return false; }
        else if (k == "--vram-reserve-mb") {
            if (auto* v = need("--vram-reserve-mb")) {
                a.vram_reserve_mb = static_cast<uint32_t>(std::stoul(v));
                a.reserve_explicit = true;
            } else return false;
        }
        else if (k == "--prefill-batch") {
            if (auto* v = need("--prefill-batch")) {
                a.prefill_batch = std::clamp<uint32_t>(static_cast<uint32_t>(std::stoul(v)), 1u, 16u);
            } else return false;
        }
        else if (k == "--yield-ms") {
            if (auto* v = need("--yield-ms")) a.yield_ms = static_cast<uint32_t>(std::stoul(v)); else return false;
        }
        else if (k == "--no-flush-per-layer") { a.flush_per_layer = false; }
        else if (k == "--max-speed") { a.max_speed = true; }
        else if (k == "--think") { a.think = true; }
        else if (k == "--json") { a.json = true; }
        else {
            std::cerr << "Unknown option: " << k << "\n";
            return false;
        }
    }
    if (a.max_speed) {
        a.prefill_batch = 16;
        a.yield_ms = 0;
        a.flush_per_layer = false;
        a.display_safe = false;
    }
    return true;
}

std::unique_ptr<IEngine> make_engine(const CliArgs& a, const GGUFFile& gguf, std::string* err, uint64_t* repacked_out = nullptr) {
    if (repacked_out) *repacked_out = 0;
    if (a.backend == "cpu") {
        auto e = std::make_unique<CpuEngine>();
        if (!e->load(gguf, a.ctx, err)) return nullptr;
        return e;
    }
#ifdef MINICPM_HAS_OPENCL
    if (a.backend == "gpu") {
        auto e = std::make_unique<GpuEngine>();
        GpuSafetyConfig sc;
        sc.vram_reserve_mb = a.vram_reserve_mb;
        sc.prefill_batch = a.prefill_batch;
        sc.yield_ms = a.yield_ms;
        sc.flush_per_layer = a.flush_per_layer;
        sc.display_safe = a.display_safe;
        e->set_safety_config(sc);
        if (!e->load(gguf, a.ctx, err)) return nullptr;
        if (repacked_out) *repacked_out = e->repacked_weight_bytes();
        return e;
    }
#endif
    if (err) *err = "Unsupported backend: " + a.backend;
    return nullptr;
}

std::vector<int32_t> build_prompt_ids(const Tokenizer& tok, const CliArgs& a) {
    if (a.prompt_tokens == 0) {
        return tok.encode(a.prompt, true);
    }
    const std::string seed_text =
        "The quick brown fox jumps over the lazy dog while AMD Polaris executes "
        "quantized matrix-vector kernels within desktop VRAM headroom. ";
    auto seed = tok.encode(seed_text, false);
    if (seed.empty()) seed.push_back(tok.bos_id());
    std::vector<int32_t> out;
    out.reserve(a.prompt_tokens);
    while (out.size() < a.prompt_tokens) {
        for (int32_t id : seed) {
            out.push_back(id);
            if (out.size() >= a.prompt_tokens) break;
        }
    }
    return out;
}

uint32_t argmax_f(const float* a, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; ++i) {
        if (a[i] > a[best]) best = i;
    }
    return best;
}

void print_vram_summary(const EngineStats& st, uint64_t repacked_bytes) {
    constexpr double kMiB = 1024.0 * 1024.0;
    if (st.vram_total_bytes == 0) {
        std::cout << "Memory: raw_weights=" << std::fixed << std::setprecision(1)
                  << (st.weight_bytes / kMiB) << " MiB | kv=" << (st.kv_bytes / kMiB)
                  << " MiB | state=" << (st.state_bytes / kMiB) << " MiB\n";
        return;
    }
    const double free_mib = st.vram_total_bytes > st.vram_used_bytes
        ? (st.vram_total_bytes - st.vram_used_bytes) / kMiB : 0.0;
    std::cout << "VRAM: used=" << std::fixed << std::setprecision(1)
              << (st.vram_used_bytes / kMiB) << " / " << (st.vram_total_bytes / kMiB) << " MiB"
              << " | free_headroom=" << free_mib << " MiB"
              << " | display_reserve=" << (st.vram_reserve_bytes / kMiB) << " MiB"
              << " | mode=" << (st.display_safe ? "display-safe" : "max-speed") << "\n"
              << "Breakdown: raw_weights=" << (st.weight_bytes / kMiB) << " MiB"
              << " | repacked_weights=" << (repacked_bytes / kMiB) << " MiB"
              << " | kv=" << (st.kv_bytes / kMiB) << " MiB"
              << " | state=" << (st.state_bytes / kMiB) << " MiB\n";
}

void print_profile_table(const std::string& title, std::vector<KernelProfile> profs, uint32_t denom) {
    std::sort(profs.begin(), profs.end(), [](const auto& a, const auto& b) {
        return a.total_ms > b.total_ms;
    });
    double total_ms = 0.0;
    double worst_ms = 0.0;
    for (const auto& p : profs) {
        total_ms += p.total_ms;
        worst_ms = std::max(worst_ms, p.max_ms);
    }
    std::cout << "\n=== " << title << " ===\n"
              << std::left << std::setw(32) << "kernel"
              << std::right << std::setw(8) << "calls"
              << std::setw(10) << "avg_us"
              << std::setw(10) << "max_ms"
              << std::setw(11) << "total_ms"
              << std::setw(10) << "eff_GB/s"
              << std::setw(8) << "pct" << "\n"
              << std::string(89, '-') << "\n";
    for (const auto& p : profs) {
        const double pct = total_ms > 0.0 ? (100.0 * p.total_ms / total_ms) : 0.0;
        const char* flag = p.max_ms >= 16.6 ? " [!>16.6ms]" : (p.max_ms >= 10.0 ? " [~10ms]" : "");
        std::cout << std::left << std::setw(32) << p.name
                  << std::right << std::setw(8) << p.calls
                  << std::setw(10) << std::fixed << std::setprecision(1) << p.avg_us()
                  << std::setw(10) << std::fixed << std::setprecision(3) << p.max_ms
                  << std::setw(11) << std::fixed << std::setprecision(3) << p.total_ms
                  << std::setw(10) << std::fixed << std::setprecision(2) << p.eff_gbps()
                  << std::setw(7) << std::fixed << std::setprecision(1) << pct << "%"
                  << flag << "\n";
    }
    std::cout << std::string(89, '-') << "\n"
              << "GPU kernel sum: " << std::fixed << std::setprecision(3) << total_ms << " ms";
    if (denom > 0) {
        std::cout << " (" << (total_ms / denom) << " ms/tok)";
    }
    std::cout << " | max single-kernel: " << worst_ms << " ms"
              << (worst_ms < 16.6 ? " (OK for 60 Hz display)" : " (EXCEEDS 16.6 ms 60 Hz frame!)") << "\n";
}

int cmd_inspect(const GGUFFile& gguf) {
    const ModelConfig cfg = gguf.parse_config();
    std::cout << "File: " << gguf.path() << "\n"
              << "GGUF v" << gguf.version()
              << " | size=" << std::fixed << std::setprecision(2) << (gguf.file_size() / (1024.0 * 1024.0)) << " MiB"
              << " | tensor_data=" << (gguf.total_tensor_bytes() / (1024.0 * 1024.0)) << " MiB"
              << " | tensors=" << gguf.tensors().size() << "\n"
              << "Arch: " << cfg.arch
              << " | layers=" << cfg.n_layers
              << " | n_embd=" << cfg.n_embd
              << " | n_ff=" << cfg.n_ff
              << " | heads=" << cfg.n_heads << "/" << cfg.n_kv_heads
              << " | head_dim=" << cfg.head_dim
              << " | vocab=" << cfg.n_vocab
              << " | tied=" << (cfg.tied_output ? "yes" : "no") << "\n"
              << "DeltaNet: conv_k=" << cfg.ssm_conv_kernel
              << " | state=" << cfg.ssm_state_size
              << " | groups=" << cfg.ssm_group_count
              << " | rank=" << cfg.ssm_time_step_rank
              << " | inner=" << cfg.ssm_inner_size << "\n";
    std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> by_type;
    for (const auto& t : gguf.tensors()) {
        auto& e = by_type[ggml_type_name(t.type)];
        e.first += 1;
        e.second += t.byte_size;
    }
    std::cout << "Tensor types:\n";
    for (const auto& [name, st] : by_type) {
        std::cout << "  " << std::left << std::setw(8) << name
                  << ": " << std::setw(4) << st.first << " tensors, "
                  << std::fixed << std::setprecision(2) << (st.second / (1024.0 * 1024.0)) << " MiB\n";
    }
    return 0;
}

int cmd_generate(const CliArgs& a, const GGUFFile& gguf, const Tokenizer& tok) {
    std::string err;
    uint64_t repacked = 0;
    auto eng = make_engine(a, gguf, &err, &repacked);
    if (!eng) { std::cerr << "[FAIL] " << err << "\n"; return 1; }

    auto ids = tok.encode(a.prompt, true);
    if (ids.empty() || ids.size() >= eng->max_ctx()) {
        std::cerr << "[FAIL] Invalid prompt length: " << ids.size() << "\n";
        return 1;
    }
    auto tp0 = std::chrono::steady_clock::now();
    if (!eng->prefill(ids, &err)) { std::cerr << "[FAIL] " << err << "\n"; return 1; }
    auto tp1 = std::chrono::steady_clock::now();

    SamplerParams sp{a.temp, a.top_p, a.top_k, a.repeat_penalty, 42};
    Sampler sampler(sp);
    const bool greedy = (sp.temperature <= 1e-6f && sp.repeat_penalty <= 1.0001f);
    std::vector<int32_t> recent;
    int32_t next_tok = sampler.sample(eng->get_logits(), eng->config().n_vocab, recent);

    std::cout << a.prompt << std::flush;
    auto td0 = std::chrono::steady_clock::now();
    uint32_t gen = 0;
    for (uint32_t i = 0; i < a.max_tokens && eng->pos() < eng->max_ctx(); ++i) {
        if (tok.is_stop_token(next_tok)) break;
        std::cout << tok.decode_token(next_tok) << std::flush;
        recent.push_back(next_tok);
        if (recent.size() > 64) recent.erase(recent.begin());
        ++gen;
        if (i + 1 >= a.max_tokens) break;
        if (greedy) {
            next_tok = eng->forward_token_argmax(next_tok, &err);
            if (next_tok < 0) { std::cerr << "\n[FAIL] " << err << "\n"; return 1; }
        } else {
            if (!eng->forward_token(next_tok, true, &err)) { std::cerr << "\n[FAIL] " << err << "\n"; return 1; }
            next_tok = sampler.sample(eng->get_logits(), eng->config().n_vocab, recent);
        }
    }
    auto td1 = std::chrono::steady_clock::now();
    const double pms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    const double dms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    const double dtps = dms > 0.0 ? (1000.0 * gen / dms) : 0.0;
    std::cout << "\n\n[" << eng->stats().backend_name << "] prefill " << ids.size() << " tok in "
              << std::fixed << std::setprecision(1) << pms << " ms (" << (1000.0 * ids.size() / std::max(0.01, pms))
              << " tok/s) | decode " << gen << " tok in " << dms << " ms (" << dtps << " tok/s, "
              << (dtps * eng->stats().weight_bytes / 1e9) << " GB/s raw eff)\n";
    print_vram_summary(eng->stats(), repacked);
    return 0;
}

int cmd_chat(const CliArgs& a, const GGUFFile& gguf, const Tokenizer& tok) {
    std::string err;
    uint64_t repacked = 0;
    auto eng = make_engine(a, gguf, &err, &repacked);
    if (!eng) { std::cerr << "[FAIL] " << err << "\n"; return 1; }
    std::cout << "minicpm-polaris interactive chat (" << eng->stats().backend_name << ", type /exit to quit, /clear to reset)\n";
    print_vram_summary(eng->stats(), repacked);

    std::vector<ChatMessage> history;
    SamplerParams sp{a.temp, a.top_p, a.top_k, a.repeat_penalty, 42};
    Sampler sampler(sp);
    const bool greedy = (sp.temperature <= 1e-6f && sp.repeat_penalty <= 1.0001f);

    std::string line;
    while (true) {
        std::cout << "\n> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/clear") { history.clear(); std::cout << "(cleared)\n"; continue; }
        if (line.empty()) continue;

        history.push_back({"user", line});
        auto ids = tok.encode(tok.apply_chat_template(history, a.think), true);
        if (ids.size() >= eng->max_ctx()) {
            std::cerr << "[WARN] Context limit reached; run /clear.\n";
            history.pop_back();
            continue;
        }
        eng->reset();
        if (!eng->prefill(ids, &err)) { std::cerr << "[FAIL] " << err << "\n"; return 1; }

        std::string reply;
        std::vector<int32_t> recent;
        int32_t next_tok = sampler.sample(eng->get_logits(), eng->config().n_vocab, recent);
        for (uint32_t i = 0; i < a.max_tokens && eng->pos() < eng->max_ctx(); ++i) {
            if (tok.is_stop_token(next_tok)) break;
            std::string piece = tok.decode_token(next_tok);
            reply += piece;
            std::cout << piece << std::flush;
            recent.push_back(next_tok);
            if (recent.size() > 64) recent.erase(recent.begin());
            if (i + 1 >= a.max_tokens) break;
            if (greedy) {
                next_tok = eng->forward_token_argmax(next_tok, &err);
                if (next_tok < 0) { std::cerr << "\n[FAIL] " << err << "\n"; return 1; }
            } else {
                if (!eng->forward_token(next_tok, true, &err)) { std::cerr << "\n[FAIL] " << err << "\n"; return 1; }
                next_tok = sampler.sample(eng->get_logits(), eng->config().n_vocab, recent);
            }
        }
        std::cout << "\n";
        history.push_back({"assistant", reply});
    }
    return 0;
}

int cmd_bench(const CliArgs& a, const GGUFFile& gguf, const Tokenizer& tok) {
    std::string err;
    uint64_t repacked = 0;
    auto ids = build_prompt_ids(tok, a);
    uint32_t needed_ctx = std::max<uint32_t>(a.ctx, static_cast<uint32_t>(ids.size()) + a.gen_tokens + 16u);
    CliArgs run_a = a;
    run_a.ctx = needed_ctx;

    auto eng = make_engine(run_a, gguf, &err, &repacked);
    if (!eng) { std::cerr << "[FAIL] " << err << "\n"; return 1; }

    // Warmup (small 4-token prefill + 2 decode steps so shader/driver caches are hot)
    std::vector<int32_t> warm(ids.begin(), ids.begin() + std::min<size_t>(4, ids.size()));
    if (!eng->prefill(warm, &err)) { std::cerr << "[FAIL] warmup: " << err << "\n"; return 1; }
    int32_t wt = static_cast<int32_t>(argmax_f(eng->get_logits(), eng->config().n_vocab));
    for (int i = 0; i < 2; ++i) {
        wt = eng->forward_token_argmax(wt, &err);
        if (wt < 0) { std::cerr << "[FAIL] warmup decode: " << err << "\n"; return 1; }
    }

    // Measured prefill
    eng->reset();
    auto tp0 = std::chrono::steady_clock::now();
    if (!eng->prefill(ids, &err)) { std::cerr << "[FAIL] prefill: " << err << "\n"; return 1; }
    auto tp1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    const double prefill_tps = 1000.0 * ids.size() / std::max(0.01, prefill_ms);

    // Measured decode (exact full-vocab greedy argmax)
    int32_t cur = static_cast<int32_t>(argmax_f(eng->get_logits(), eng->config().n_vocab));
    auto td0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < a.gen_tokens; ++i) {
        cur = eng->forward_token_argmax(cur, &err);
        if (cur < 0) { std::cerr << "[FAIL] decode: " << err << "\n"; return 1; }
    }
    auto td1 = std::chrono::steady_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    const double decode_tps = 1000.0 * a.gen_tokens / std::max(0.01, decode_ms);

    const EngineStats st = eng->stats();
    const double raw_gbps = decode_tps * (static_cast<double>(st.weight_bytes) / 1e9);
    const double rep_gbps = repacked > 0 ? decode_tps * (static_cast<double>(repacked) / 1e9) : raw_gbps;
    constexpr double kMiB = 1024.0 * 1024.0;

    if (a.json) {
        std::cout << std::fixed << std::setprecision(3)
                  << "{"
                  << "\"backend\":\"" << st.backend_name << "\","
                  << "\"device\":\"" << st.device_name << "\","
                  << "\"display_safe\":" << (st.display_safe ? "true" : "false") << ","
                  << "\"prefill_batch\":" << a.prefill_batch << ","
                  << "\"yield_ms\":" << a.yield_ms << ","
                  << "\"flush_per_layer\":" << (a.flush_per_layer ? "true" : "false") << ","
                  << "\"prompt_tokens\":" << ids.size() << ","
                  << "\"prefill_ms\":" << prefill_ms << ","
                  << "\"prefill_tok_s\":" << prefill_tps << ","
                  << "\"gen_tokens\":" << a.gen_tokens << ","
                  << "\"decode_ms\":" << decode_ms << ","
                  << "\"decode_tok_s\":" << decode_tps << ","
                  << "\"eff_raw_gbps\":" << raw_gbps << ","
                  << "\"eff_repacked_gbps\":" << rep_gbps << ","
                  << "\"vram_used_mib\":" << (st.vram_used_bytes / kMiB) << ","
                  << "\"vram_total_mib\":" << (st.vram_total_bytes / kMiB) << ","
                  << "\"vram_reserve_mib\":" << (st.vram_reserve_bytes / kMiB)
                  << "}\n";
        return 0;
    }

    std::cout << "Backend: " << st.backend_name << " (" << st.device_name << ")\n"
              << "Config: ctx=" << run_a.ctx
              << " | prefill_batch=" << a.prefill_batch
              << " | yield_ms=" << a.yield_ms
              << " | flush_per_layer=" << (a.flush_per_layer ? "on" : "off")
              << " | display_safe=" << (st.display_safe ? "on" : "off") << "\n";
    print_vram_summary(st, repacked);
    std::cout << std::fixed << std::setprecision(2)
              << "Prefill (" << ids.size() << " tok): " << prefill_ms << " ms = " << prefill_tps << " tok/s\n"
              << "Decode  (" << a.gen_tokens << " tok, exact full-vocab argmax): "
              << decode_ms << " ms = " << decode_tps << " tok/s\n"
              << "Eff BW: " << raw_gbps << " GB/s (raw model weights) | "
              << rep_gbps << " GB/s (repacked VRAM weights) | roof=87.68 GB/s\n";
    return 0;
}

int cmd_profile(const CliArgs& a, const GGUFFile& gguf, const Tokenizer& tok) {
    std::string err;
    uint64_t repacked = 0;
    auto ids = build_prompt_ids(tok, a);
    uint32_t needed_ctx = std::max<uint32_t>(a.ctx, static_cast<uint32_t>(ids.size()) + a.gen_tokens + 16u);
    CliArgs run_a = a;
    run_a.ctx = needed_ctx;

    auto eng = make_engine(run_a, gguf, &err, &repacked);
    if (!eng) { std::cerr << "[FAIL] " << err << "\n"; return 1; }

    print_vram_summary(eng->stats(), repacked);

    // Warmup unprofiled
    std::vector<int32_t> warm(ids.begin(), ids.begin() + std::min<size_t>(4, ids.size()));
    if (!eng->prefill(warm, &err)) { std::cerr << "[FAIL] " << err << "\n"; return 1; }
    int32_t wt = static_cast<int32_t>(argmax_f(eng->get_logits(), eng->config().n_vocab));
    wt = eng->forward_token_argmax(wt, &err);
    if (wt < 0) { std::cerr << "[FAIL] " << err << "\n"; return 1; }

    // Profile prefill
    eng->reset();
    eng->reset_profiling();
    eng->set_profiling(true);
    if (!eng->prefill(ids, &err)) { std::cerr << "[FAIL] " << err << "\n"; return 1; }
    auto prefill_profs = eng->stats().profiles;

    // Profile decode
    const uint32_t p_gen = std::min<uint32_t>(a.gen_tokens, 32u);
    int32_t cur = static_cast<int32_t>(argmax_f(eng->get_logits(), eng->config().n_vocab));
    eng->reset_profiling();
    for (uint32_t i = 0; i < p_gen; ++i) {
        cur = eng->forward_token_argmax(cur, &err);
        if (cur < 0) { std::cerr << "[FAIL] " << err << "\n"; return 1; }
    }
    auto decode_profs = eng->stats().profiles;
    eng->set_profiling(false);

    print_profile_table("Prefill (" + std::to_string(ids.size()) + " tok, batch=" +
                        std::to_string(a.prefill_batch) + ")", std::move(prefill_profs),
                        static_cast<uint32_t>(ids.size()));
    print_profile_table("Decode (" + std::to_string(p_gen) + " tok, exact argmax)",
                        std::move(decode_profs), p_gen);
    return 0;
}

int cmd_serve(const CliArgs& a, const GGUFFile& gguf, const Tokenizer& tok) {
    std::string err;
    uint64_t repacked = 0;
    auto eng = make_engine(a, gguf, &err, &repacked);
    if (!eng) { std::cerr << "[FAIL] " << err << "\n"; return 1; }
    print_vram_summary(eng->stats(), repacked);

    ServerConfig sc;
    sc.host = a.host;
    sc.port = a.port;
    sc.model_id = "minicpm-v-4.6";
    HttpServer server(*eng, tok, sc);
    g_active_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    bool ok = server.run(&err);
    g_active_server = nullptr;
    if (!ok) {
        std::cerr << "[FAIL] " << err << "\n";
        return 1;
    }
    return 0;
}

int cmd_verify(const CliArgs& a, const GGUFFile& gguf, const Tokenizer& tok) {
#ifndef MINICPM_HAS_OPENCL
    (void)a; (void)gguf; (void)tok;
    std::cerr << "[SKIP] Built without OpenCL support.\n";
    return 0;
#else
    std::string err;
    CpuEngine cpu;
    if (!cpu.load(gguf, 128, &err)) { std::cerr << "[FAIL] CPU: " << err << "\n"; return 1; }
    GpuEngine gpu;
    GpuSafetyConfig sc;
    sc.vram_reserve_mb = a.vram_reserve_mb;
    sc.prefill_batch = a.prefill_batch;
    sc.yield_ms = a.yield_ms;
    sc.flush_per_layer = a.flush_per_layer;
    sc.display_safe = a.display_safe;
    gpu.set_safety_config(sc);
    if (!gpu.load(gguf, 128, &err)) { std::cerr << "[FAIL] GPU: " << err << "\n"; return 1; }

    print_vram_summary(gpu.stats(), gpu.repacked_weight_bytes());

    auto cos_sim = [](const float* x, const float* y, uint32_t n) {
        double d = 0.0, nx = 0.0, ny = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            d += static_cast<double>(x[i]) * y[i];
            nx += static_cast<double>(x[i]) * x[i];
            ny += static_cast<double>(y[i]) * y[i];
        }
        return (nx > 0.0 && ny > 0.0) ? static_cast<float>(d / (std::sqrt(nx) * std::sqrt(ny))) : 0.0f;
    };

    const uint32_t V = cpu.config().n_vocab;
    auto ids = tok.encode(a.prompt, true);
    if (!cpu.prefill(ids, &err) || !gpu.prefill(ids, &err)) {
        std::cerr << "[FAIL] prefill: " << err << "\n"; return 1;
    }
    float c0 = cos_sim(cpu.get_logits(), gpu.get_logits(), V);
    uint32_t ct = argmax_f(cpu.get_logits(), V);
    uint32_t gt = argmax_f(gpu.get_logits(), V);
    std::cout << "Prefill (" << ids.size() << " tok): cos=" << c0
              << " cpu=" << ct << "('" << tok.decode_token(ct) << "')"
              << " gpu=" << gt << "('" << tok.decode_token(gt) << "')\n";
    bool ok = (c0 > 0.9998f) && (ct == gt);

    int32_t cur = static_cast<int32_t>(ct);
    for (int s = 0; s < 3; ++s) {
        if (!cpu.forward_token(cur, true, &err)) { std::cerr << err << "\n"; return 1; }
        int32_t gn = gpu.forward_token_argmax(cur, &err);
        if (gn < 0) { std::cerr << err << "\n"; return 1; }
        float cs = cos_sim(cpu.get_logits(), gpu.get_logits(), V);
        int32_t cn = static_cast<int32_t>(argmax_f(cpu.get_logits(), V));
        std::cout << "Step " << s << ": cos=" << cs
                  << " cpu=" << cn << "('" << tok.decode_token(cn) << "')"
                  << " gpu_argmax=" << gn << "('" << tok.decode_token(gn) << "')\n";
        ok = ok && (cs > 0.9998f) && (cn == gn);
        cur = cn;
    }
    std::cout << (ok ? "[PASS] Parity verified.\n" : "[FAIL] Parity mismatch.\n");
    return ok ? 0 : 1;
#endif
}

} // namespace

int main(int argc, char** argv) {
    CliArgs a;
    if (!parse_args(argc, argv, a)) return (argc < 2) ? 1 : 0;

    GGUFFile gguf;
    std::string err;
    if (!gguf.open(a.model, &err)) {
        std::cerr << "[FAIL] Failed to open model '" << a.model << "': " << err << "\n";
        return 1;
    }
    if (a.cmd == "inspect") return cmd_inspect(gguf);

    Tokenizer tok;
    if (!tok.load_from_gguf(gguf, &err)) {
        std::cerr << "[FAIL] Tokenizer: " << err << "\n";
        return 1;
    }

    if (a.cmd == "generate") return cmd_generate(a, gguf, tok);
    if (a.cmd == "chat")     return cmd_chat(a, gguf, tok);
    if (a.cmd == "bench")    return cmd_bench(a, gguf, tok);
    if (a.cmd == "profile")  return cmd_profile(a, gguf, tok);
    if (a.cmd == "serve")    return cmd_serve(a, gguf, tok);
    if (a.cmd == "verify")   return cmd_verify(a, gguf, tok);

    std::cerr << "Unknown command: " << a.cmd << "\n";
    print_usage();
    return 1;
}
