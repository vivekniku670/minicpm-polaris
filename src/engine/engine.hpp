#pragma once

#include "core/config.hpp"
#include "core/gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mp {

struct KernelProfile {
    std::string name;
    uint64_t calls = 0;
    double total_ms = 0.0;
    double max_ms = 0.0;
    double bytes_moved = 0.0;

    double avg_us() const { return calls ? (total_ms * 1000.0 / calls) : 0.0; }
    double eff_gbps() const { return total_ms > 0.0 ? (bytes_moved / (total_ms * 1e6)) : 0.0; }
};

struct EngineStats {
    std::string backend_name;
    std::string device_name;
    uint64_t weight_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_reserve_bytes = 0;
    bool display_safe = false;
    uint32_t max_ctx = 0;
    uint32_t pos = 0;

    double last_prefill_ms = 0.0;
    uint32_t last_prefill_tokens = 0;
    double last_decode_ms = 0.0;
    uint32_t last_decode_tokens = 0;

    double prefill_tok_s() const {
        return last_prefill_ms > 0.0 ? (1000.0 * last_prefill_tokens / last_prefill_ms) : 0.0;
    }
    double decode_tok_s() const {
        return last_decode_ms > 0.0 ? (1000.0 * last_decode_tokens / last_decode_ms) : 0.0;
    }
    double effective_gbps() const {
        return decode_tok_s() * (static_cast<double>(weight_bytes) / 1e9);
    }

    std::vector<KernelProfile> profiles;
};

class IEngine {
public:
    virtual ~IEngine() = default;

    virtual bool load(const GGUFFile& gguf, uint32_t max_ctx, std::string* err = nullptr) = 0;
    virtual void reset() = 0;

    // Runs a single token at the current sequence position and advances position by 1.
    // If compute_logits is false, LM head may be skipped (useful for intermediate prefill tokens).
    virtual bool forward_token(int32_t token_id, bool compute_logits = true, std::string* err = nullptr) = 0;

    // Runs a prompt sequence starting at current position; computes logits for the last token.
    virtual bool prefill(const std::vector<int32_t>& tokens, std::string* err = nullptr) {
        if (tokens.empty()) return true;
        for (size_t i = 0; i < tokens.size(); ++i) {
            bool want_logits = (i + 1 == tokens.size());
            if (!forward_token(tokens[i], want_logits, err)) return false;
        }
        return true;
    }

    // Optional fast GPU greedy argmax path (returns -1 if unsupported; caller falls back to get_logits()).
    virtual int32_t forward_token_argmax(int32_t token_id, std::string* err = nullptr) {
        if (!forward_token(token_id, true, err)) return -1;
        const float* l = get_logits();
        if (!l) return -1;
        uint32_t n = config().n_vocab;
        uint32_t best = 0;
        float best_v = l[0];
        for (uint32_t i = 1; i < n; ++i) {
            if (l[i] > best_v) {
                best_v = l[i];
                best = i;
            }
        }
        return static_cast<int32_t>(best);
    }

    // Copies/returns logits vector of length config().n_vocab for the last computed position.
    virtual const float* get_logits() = 0;

    virtual const ModelConfig& config() const = 0;
    virtual EngineStats stats() const = 0;
    virtual void set_profiling(bool enabled) { (void)enabled; }
    virtual void reset_profiling() {}
    virtual uint32_t pos() const = 0;
    virtual uint32_t max_ctx() const = 0;

    // Allows testing layout toggles (e.g., q_gate_interleaved, rope_neox) before locking defaults.
    virtual void override_layout(bool q_gate_interleaved, bool rope_neox, bool ssm_v_grouped) {
        (void)q_gate_interleaved;
        (void)rope_neox;
        (void)ssm_v_grouped;
    }
};

} // namespace mp
