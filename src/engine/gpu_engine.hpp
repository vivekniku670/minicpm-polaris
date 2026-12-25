#pragma once

#include "engine/engine.hpp"
#include "gpu/cl_runtime.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mp {

struct GpuSafetyConfig {
    // Keep at least this much VRAM free for the desktop compositor / display driver.
    uint32_t vram_reserve_mb = 640;
    // Prefill chunk size (1..16). Default 8 keeps individual GPU kernels short on shared display GPUs.
    uint32_t prefill_batch = 8;
    // Cooperative pause (ms) between prefill chunks after clFinish so display frames stay smooth.
    uint32_t yield_ms = 1;
    // Flush command queue periodically (between layers during load and prefill) to avoid long DRM bursts.
    bool flush_per_layer = true;
    // Display-safe summary flag for telemetry.
    bool display_safe = true;
};

class GpuEngine final : public IEngine {
public:
    GpuEngine() = default;
    ~GpuEngine() override;

    void set_kernel_path(const std::string& path) { kernel_path_ = path; }
    void set_safety_config(const GpuSafetyConfig& cfg) { safety_ = cfg; }
    const GpuSafetyConfig& safety_config() const { return safety_; }

    bool load(const GGUFFile& gguf, uint32_t max_ctx, std::string* err = nullptr) override;
    void reset() override;
    bool forward_token(int32_t token_id, bool compute_logits = true, std::string* err = nullptr) override;
    bool prefill(const std::vector<int32_t>& tokens, std::string* err = nullptr) override;
    int32_t forward_token_argmax(int32_t token_id, std::string* err = nullptr) override;
    const float* get_logits() override;

    const ModelConfig& config() const override { return cfg_; }
    EngineStats stats() const override;
    void set_profiling(bool enabled) override { cl_.set_profiling(enabled); }
    void reset_profiling() override { cl_.reset_profiles(); }
    uint32_t pos() const override { return pos_; }
    uint32_t max_ctx() const override { return max_ctx_; }

    void override_layout(bool q_gate_interleaved, bool rope_neox, bool ssm_v_grouped) override {
        cfg_.q_gate_interleaved = q_gate_interleaved;
        cfg_.rope_neox = rope_neox;
        cfg_.ssm_v_grouped = ssm_v_grouped;
    }

    const CLDeviceInfo& device_info() const { return cl_.device_info(); }
    uint64_t repacked_weight_bytes() const { return repacked_weight_bytes_; }

private:
    static constexpr uint32_t kMaxBatch = 16;

    struct GpuTensor {
        cl_mem buf = nullptr;    // F32 weights | Q6_K i8 q_buf | Q4_K packed uint4 qs_buf
        cl_mem meta1 = nullptr;  // Q6_K ushort sc_buf | Q4_K half2 dm_buf
        cl_mem meta2 = nullptr;  // Q6_K half d_buf
        GGMLType type = GGMLType::F32;
        uint32_t cols = 0;
        uint32_t rows = 0;
        uint64_t raw_bytes = 0;
        uint64_t vram_bytes = 0;
    };

    struct LayerGpu {
        bool is_full_attn = false;
        cl_mem attn_norm = nullptr;
        cl_mem post_attn_norm = nullptr;

        // Full attention
        GpuTensor attn_q, attn_k, attn_v, attn_output;
        cl_mem attn_q_norm = nullptr;
        cl_mem attn_k_norm = nullptr;

        // DeltaNet / SSM
        GpuTensor attn_qkv, attn_gate, ssm_alpha, ssm_beta, ssm_out;
        cl_mem ssm_conv1d = nullptr;
        cl_mem ssm_a = nullptr;
        cl_mem ssm_dt_bias = nullptr;
        cl_mem ssm_norm = nullptr;

        // FFN
        GpuTensor ffn_gate, ffn_up, ffn_down;

        int32_t state_idx = -1;
    };

    bool upload_tensor(const GGUFFile& gguf, const std::string& name, GpuTensor& out, std::string* err);
    bool upload_tensor_as_f32(const GGUFFile& gguf, const std::string& name, GpuTensor& out, std::string* err);
    cl_mem upload_f32(const GGUFFile& gguf, const std::string& name, uint64_t expect_n, std::string* err);
    bool ensure_batch_buffers(std::string* err);
    bool launch_matvec(const GpuTensor& w, cl_mem x, cl_mem y, const char* tag, std::string* err);
    bool launch_matmul(const GpuTensor& w, cl_mem x, cl_mem y, uint32_t bt, const char* tag, std::string* err);
    bool prefill_chunk(const int32_t* tokens, uint32_t bt, bool compute_last_logits, std::string* err);
    void release_all();

    CLRuntime cl_;
    cl_program prog_ = nullptr;
    std::string kernel_path_;
    GpuSafetyConfig safety_;

    // v2 Polaris Wave64 kernels
    cl_kernel k_embed_q6k_i8_ = nullptr;
    cl_kernel k_embed_q6k_i8_batch_ = nullptr;
    cl_kernel k_rmsnorm_ = nullptr;
    cl_kernel k_res_add_rmsnorm_ = nullptr;
    cl_kernel k_matvec_q6k_i8_r8_ = nullptr;
    cl_kernel k_matmul_q6k_i8_t16_r2_ = nullptr;
    cl_kernel k_matvec_q4k_u4_h2_r8_ = nullptr;
    cl_kernel k_matvec_q4k_kv_h2_r8_ = nullptr;
    cl_kernel k_matvec_q4k_gate_up_swiglu_h2_r4_ = nullptr;
    cl_kernel k_matmul_q4k_u4_h2_t16_r2_ = nullptr;
    cl_kernel k_matmul_q4k_gate_up_swiglu_t16_r1_ = nullptr;
    cl_kernel k_ssm_alpha_beta_batch_ = nullptr;
    cl_kernel k_conv1d_silu_batch_ = nullptr;
    cl_kernel k_deltanet_chunk_ = nullptr;
    cl_kernel k_ssm_norm_silu_gate_ = nullptr;
    cl_kernel k_qk_norm_rope_kv_ = nullptr;
    cl_kernel k_gqa_decode_w64_ = nullptr;
    cl_kernel k_argmax1_ = nullptr;
    cl_kernel k_argmax2_ = nullptr;

    ModelConfig cfg_;
    uint32_t max_ctx_ = 2048;
    uint32_t pos_ = 0;
    uint64_t weight_bytes_ = 0;
    uint64_t repacked_weight_bytes_ = 0;
    uint64_t state_bytes_ = 0;
    uint64_t kv_bytes_ = 0;

    GpuTensor tok_embd_;
    GpuTensor output_w_;
    cl_mem output_norm_ = nullptr;
    std::vector<LayerGpu> layers_;

    // State buffers
    std::vector<cl_mem> ssm_conv_buf_;
    std::vector<cl_mem> ssm_state_s_;
    std::vector<cl_mem> kv_k_;
    std::vector<cl_mem> kv_v_;

    // Single-token activation scratch buffers
    cl_mem d_x_ = nullptr;
    cl_mem d_x_norm_ = nullptr;
    cl_mem d_qkv_ = nullptr;
    cl_mem d_qkv_conv_ = nullptr;
    cl_mem d_ssm_z_ = nullptr;
    cl_mem d_ssm_alpha_ = nullptr;
    cl_mem d_ssm_beta_ = nullptr;
    cl_mem d_ssm_y_ = nullptr;
    cl_mem d_q_full_ = nullptr;
    cl_mem d_q_head_ = nullptr;
    cl_mem d_g_head_ = nullptr;
    cl_mem d_k_cur_ = nullptr;
    cl_mem d_v_cur_ = nullptr;
    cl_mem d_attn_out_ = nullptr;
    cl_mem d_ffn_act_ = nullptr;
    cl_mem d_proj_out_ = nullptr;
    cl_mem d_logits_ = nullptr;
    cl_mem d_argmax_val_ = nullptr;
    cl_mem d_argmax_idx_ = nullptr;
    cl_mem d_argmax_out_ = nullptr;

    // Batched prefill scratch buffers (lazily allocated for bt <= kMaxBatch)
    cl_mem d_tok_ids_ = nullptr;
    cl_mem d_bx_ = nullptr;
    cl_mem d_bx_norm_ = nullptr;
    cl_mem d_bproj_ = nullptr;
    cl_mem d_bqkv_ = nullptr;
    cl_mem d_bqkv_conv_ = nullptr;
    cl_mem d_bssm_z_ = nullptr;
    cl_mem d_bssm_alpha_ = nullptr;
    cl_mem d_bssm_beta_ = nullptr;
    cl_mem d_bssm_y_ = nullptr;
    cl_mem d_bq_full_ = nullptr;
    cl_mem d_bq_head_ = nullptr;
    cl_mem d_bg_head_ = nullptr;
    cl_mem d_bk_cur_ = nullptr;
    cl_mem d_bv_cur_ = nullptr;
    cl_mem d_battn_out_ = nullptr;
    cl_mem d_bffn_act_ = nullptr;

    bool logits_valid_ = false;
    bool logits_synced_ = false;
    std::vector<float> logits_host_;
    std::vector<cl_mem> owned_buffers_;
};

} // namespace mp
