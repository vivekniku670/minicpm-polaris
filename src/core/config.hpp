#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mp {

enum class GGMLType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    BF16 = 30,
};

struct ModelConfig {
    std::string arch = "qwen35";
    std::string name = "MiniCPM-V 4.6";
    uint32_t n_layers = 24;
    uint32_t n_ctx_train = 262144;
    uint32_t n_embd = 1024;
    uint32_t n_ff = 3584;
    uint32_t n_heads = 8;
    uint32_t n_kv_heads = 2;
    uint32_t head_dim = 256;       // key_length == value_length
    uint32_t rope_dim = 64;        // partial RoPE dimension count
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;
    uint32_t full_attn_interval = 4;

    // Gated DeltaNet / SSM params
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_state_size = 128;  // d_k = d_v per head
    uint32_t ssm_group_count = 16;  // n_qk_heads
    uint32_t ssm_time_step_rank = 16; // n_v_heads
    uint32_t ssm_inner_size = 2048; // n_v_heads * state_size

    // Vocabulary
    uint32_t n_vocab = 248094;
    uint32_t bos_token_id = 248045;
    uint32_t eos_token_id = 248046;
    uint32_t pad_token_id = 248044;

    // Sampling defaults from GGUF
    float default_temp = 0.7f;
    float default_top_p = 1.0f;
    int32_t default_top_k = 0;

    // Layout flags (verified against llama.cpp / Ollama)
    bool q_gate_interleaved = true; // true: [q_h(256), gate_h(256)] per head; false: [q_all, gate_all]
    bool rope_neox = true;          // true: (i, i+rope_dim/2); false: (2i, 2i+1)
    bool ssm_v_grouped = true;      // Qwen3.5 qkv order: [Q, K, V]
    bool tied_output = true;

    bool is_full_attn(uint32_t layer) const {
        return full_attn_interval > 0 && ((layer + 1) % full_attn_interval == 0);
    }

    uint32_t n_full_attn_layers() const {
        uint32_t c = 0;
        for (uint32_t i = 0; i < n_layers; ++i) {
            if (is_full_attn(i)) ++c;
        }
        return c;
    }

    uint32_t n_ssm_layers() const {
        return n_layers - n_full_attn_layers();
    }

    // Derived dimensions
    uint32_t q_dim() const { return n_heads * head_dim; }       // 2048
    uint32_t kv_dim() const { return n_kv_heads * head_dim; }   // 512
    uint32_t ssm_qk_dim() const { return ssm_group_count * ssm_state_size; } // 2048
    uint32_t ssm_v_dim() const { return ssm_inner_size; }       // 2048
    uint32_t ssm_qkv_dim() const { return 2 * ssm_qk_dim() + ssm_v_dim(); } // 6144
};

} // namespace mp
