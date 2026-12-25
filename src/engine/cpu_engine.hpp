#pragma once

#include "engine/engine.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mp {

class CpuEngine final : public IEngine {
public:
    bool load(const GGUFFile& gguf, uint32_t max_ctx, std::string* err = nullptr) override;
    void reset() override;
    bool forward_token(int32_t token_id, bool compute_logits = true, std::string* err = nullptr) override;
    const float* get_logits() override { return logits_.data(); }

    const ModelConfig& config() const override { return cfg_; }
    EngineStats stats() const override;
    uint32_t pos() const override { return pos_; }
    uint32_t max_ctx() const override { return max_ctx_; }

    void override_layout(bool q_gate_interleaved, bool rope_neox, bool ssm_v_grouped) override {
        cfg_.q_gate_interleaved = q_gate_interleaved;
        cfg_.rope_neox = rope_neox;
        cfg_.ssm_v_grouped = ssm_v_grouped;
    }

    // Read-only diagnostic hooks for parity testing.
    const std::vector<float>& last_hidden() const { return x_; }
    const std::vector<float>& last_final_norm() const { return x_norm_; }

private:
    struct TensorRef {
        const void* data = nullptr;
        GGMLType type = GGMLType::F32;
        uint64_t cols = 0;
        uint64_t rows = 0;
    };

    struct LayerWeights {
        bool is_full_attn = false;
        const float* attn_norm = nullptr;
        const float* post_attn_norm = nullptr;

        // Full attention weights
        TensorRef attn_q, attn_k, attn_v, attn_output;
        const float* attn_q_norm = nullptr;
        const float* attn_k_norm = nullptr;

        // Gated DeltaNet / SSM weights
        TensorRef attn_qkv, attn_gate, ssm_alpha, ssm_beta, ssm_out;
        const float* ssm_conv1d = nullptr; // [conv_kernel x ssm_qkv_dim]
        const float* ssm_a = nullptr;      // [n_v_heads] (already -exp(A_log))
        const float* ssm_dt_bias = nullptr;// [n_v_heads]
        const float* ssm_norm = nullptr;   // [state_size]

        // FFN (SwiGLU)
        TensorRef ffn_gate, ffn_up, ffn_down;
    };

    struct SSMState {
        // conv_buf[c * (conv_kernel - 1) + t] holds last (conv_kernel - 1) inputs per channel
        std::vector<float> conv_buf;
        // S[h, v, k] row-major for coalesced k-dots (matching GPU layout)
        std::vector<float> ssm_s;
    };

    struct KVCache {
        // [max_ctx * kv_dim]
        std::vector<float> k;
        std::vector<float> v;
    };

    bool bind_tensor(const GGUFFile& gguf, const std::string& name, TensorRef& out, std::string* err);
    const float* bind_f32(const GGUFFile& gguf, const std::string& name, uint64_t expect_n, std::string* err);

    ModelConfig cfg_;
    uint32_t max_ctx_ = 2048;
    uint32_t pos_ = 0;
    uint64_t weight_bytes_ = 0;

    TensorRef tok_embd_;
    TensorRef output_w_;
    const float* output_norm_ = nullptr;
    std::vector<LayerWeights> layers_;

    std::vector<SSMState> ssm_states_;
    std::vector<KVCache> kv_caches_;
    std::vector<int32_t> layer_state_idx_; // maps layer -> ssm_states_ or kv_caches_ index

    // Scratch buffers
    std::vector<float> x_;
    std::vector<float> x_norm_;
    std::vector<float> qkv_;
    std::vector<float> qkv_conv_;
    std::vector<float> ssm_z_;
    std::vector<float> ssm_alpha_buf_;
    std::vector<float> ssm_beta_buf_;
    std::vector<float> ssm_y_;
    std::vector<float> q_full_;
    std::vector<float> q_head_;
    std::vector<float> g_head_;
    std::vector<float> k_cur_;
    std::vector<float> v_cur_;
    std::vector<float> attn_out_;
    std::vector<float> attn_scores_;
    std::vector<float> ffn_gate_;
    std::vector<float> ffn_up_;
    std::vector<float> proj_out_;
    std::vector<float> logits_;
};

} // namespace mp
