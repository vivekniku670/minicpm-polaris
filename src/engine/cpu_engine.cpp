#include "engine/cpu_engine.hpp"
#include "core/quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>

namespace mp {

namespace {

inline float silu(float v) {
    return v / (1.0f + std::exp(-v));
}

inline float sigmoid(float v) {
    return 1.0f / (1.0f + std::exp(-v));
}

inline float softplus(float v) {
    return (v > 20.0f) ? v : std::log1p(std::exp(v));
}

void rmsnorm_cpu(const float* x, const float* w, float* y, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
}

void apply_rope_cpu(float* vec, uint32_t head_dim, uint32_t rope_dim,
                    uint32_t pos, float freq_base, bool neox) {
    (void)head_dim;
    const uint32_t half = rope_dim / 2;
    const float inv_rope_dim = 1.0f / static_cast<float>(rope_dim);
    for (uint32_t i = 0; i < half; ++i) {
        const float freq = std::pow(freq_base, -2.0f * static_cast<float>(i) * inv_rope_dim);
        const float theta = static_cast<float>(pos) * freq;
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        if (neox) {
            const float x0 = vec[i];
            const float x1 = vec[i + half];
            vec[i]        = x0 * c - x1 * s;
            vec[i + half] = x0 * s + x1 * c;
        } else {
            const float x0 = vec[2 * i];
            const float x1 = vec[2 * i + 1];
            vec[2 * i]     = x0 * c - x1 * s;
            vec[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

void l2_norm_cpu(float* vec, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += vec[i] * vec[i];
    const float inv = 1.0f / std::sqrt(ss + eps);
    for (uint32_t i = 0; i < n; ++i) vec[i] *= inv;
}

} // namespace

bool CpuEngine::bind_tensor(const GGUFFile& gguf, const std::string& name, TensorRef& out, std::string* err) {
    const GGUFTensorInfo* t = gguf.find_tensor(name);
    if (!t) {
        if (err) *err = "Missing tensor: " + name;
        return false;
    }
    if (t->type != GGMLType::F32 && t->type != GGMLType::Q4_K && t->type != GGMLType::Q6_K) {
        if (err) *err = "Unsupported tensor type for CPU engine: " + name + " (" + ggml_type_name(t->type) + ")";
        return false;
    }
    out.data = t->data;
    out.type = t->type;
    out.cols = t->cols();
    out.rows = t->rows();
    return true;
}

const float* CpuEngine::bind_f32(const GGUFFile& gguf, const std::string& name, uint64_t expect_n, std::string* err) {
    const GGUFTensorInfo* t = gguf.find_tensor(name);
    if (!t) {
        if (err) *err = "Missing F32 tensor: " + name;
        return nullptr;
    }
    if (t->type != GGMLType::F32) {
        if (err) *err = "Expected F32 tensor: " + name + " got " + ggml_type_name(t->type);
        return nullptr;
    }
    if (expect_n > 0 && t->nelements() != expect_n) {
        if (err) *err = "Shape mismatch for " + name + ": expected " + std::to_string(expect_n)
                        + " got " + std::to_string(t->nelements());
        return nullptr;
    }
    return reinterpret_cast<const float*>(t->data);
}

bool CpuEngine::load(const GGUFFile& gguf, uint32_t max_ctx, std::string* err) {
    if (!gguf.is_open()) {
        if (err) *err = "GGUF file is not open";
        return false;
    }
    cfg_ = gguf.parse_config();
    max_ctx_ = std::max<uint32_t>(1, max_ctx);
    weight_bytes_ = gguf.total_tensor_bytes();

    if (!bind_tensor(gguf, "token_embd.weight", tok_embd_, err)) return false;
    if (cfg_.tied_output) {
        output_w_ = tok_embd_;
    } else if (!bind_tensor(gguf, "output.weight", output_w_, err)) {
        return false;
    }
    output_norm_ = bind_f32(gguf, "output_norm.weight", cfg_.n_embd, err);
    if (!output_norm_) return false;

    layers_.clear();
    layers_.resize(cfg_.n_layers);
    layer_state_idx_.assign(cfg_.n_layers, -1);
    ssm_states_.clear();
    kv_caches_.clear();

    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerWeights& lw = layers_[l];
        lw.is_full_attn = cfg_.is_full_attn(l);

        lw.attn_norm = bind_f32(gguf, p + "attn_norm.weight", cfg_.n_embd, err);
        lw.post_attn_norm = bind_f32(gguf, p + "post_attention_norm.weight", cfg_.n_embd, err);
        if (!lw.attn_norm || !lw.post_attn_norm) return false;

        if (!bind_tensor(gguf, p + "ffn_gate.weight", lw.ffn_gate, err)) return false;
        if (!bind_tensor(gguf, p + "ffn_up.weight", lw.ffn_up, err)) return false;
        if (!bind_tensor(gguf, p + "ffn_down.weight", lw.ffn_down, err)) return false;

        if (lw.is_full_attn) {
            if (!bind_tensor(gguf, p + "attn_q.weight", lw.attn_q, err)) return false;
            if (!bind_tensor(gguf, p + "attn_k.weight", lw.attn_k, err)) return false;
            if (!bind_tensor(gguf, p + "attn_v.weight", lw.attn_v, err)) return false;
            if (!bind_tensor(gguf, p + "attn_output.weight", lw.attn_output, err)) return false;
            lw.attn_q_norm = bind_f32(gguf, p + "attn_q_norm.weight", cfg_.head_dim, err);
            lw.attn_k_norm = bind_f32(gguf, p + "attn_k_norm.weight", cfg_.head_dim, err);
            if (!lw.attn_q_norm || !lw.attn_k_norm) return false;

            layer_state_idx_[l] = static_cast<int32_t>(kv_caches_.size());
            KVCache kv;
            kv.k.assign(static_cast<size_t>(max_ctx_) * cfg_.kv_dim(), 0.0f);
            kv.v.assign(static_cast<size_t>(max_ctx_) * cfg_.kv_dim(), 0.0f);
            kv_caches_.push_back(std::move(kv));
        } else {
            if (!bind_tensor(gguf, p + "attn_qkv.weight", lw.attn_qkv, err)) return false;
            if (!bind_tensor(gguf, p + "attn_gate.weight", lw.attn_gate, err)) return false;
            if (!bind_tensor(gguf, p + "ssm_alpha.weight", lw.ssm_alpha, err)) return false;
            if (!bind_tensor(gguf, p + "ssm_beta.weight", lw.ssm_beta, err)) return false;
            if (!bind_tensor(gguf, p + "ssm_out.weight", lw.ssm_out, err)) return false;
            lw.ssm_conv1d = bind_f32(gguf, p + "ssm_conv1d.weight",
                                     static_cast<uint64_t>(cfg_.ssm_conv_kernel) * cfg_.ssm_qkv_dim(), err);
            lw.ssm_a = bind_f32(gguf, p + "ssm_a", cfg_.ssm_time_step_rank, err);
            lw.ssm_dt_bias = bind_f32(gguf, p + "ssm_dt.bias", cfg_.ssm_time_step_rank, err);
            lw.ssm_norm = bind_f32(gguf, p + "ssm_norm.weight", cfg_.ssm_state_size, err);
            if (!lw.ssm_conv1d || !lw.ssm_a || !lw.ssm_dt_bias || !lw.ssm_norm) return false;

            layer_state_idx_[l] = static_cast<int32_t>(ssm_states_.size());
            SSMState st;
            st.conv_buf.assign(static_cast<size_t>(cfg_.ssm_qkv_dim()) * (cfg_.ssm_conv_kernel - 1), 0.0f);
            st.ssm_s.assign(static_cast<size_t>(cfg_.ssm_time_step_rank) * cfg_.ssm_state_size * cfg_.ssm_state_size, 0.0f);
            ssm_states_.push_back(std::move(st));
        }
    }

    // Allocate scratch buffers
    x_.assign(cfg_.n_embd, 0.0f);
    x_norm_.assign(cfg_.n_embd, 0.0f);
    qkv_.assign(cfg_.ssm_qkv_dim(), 0.0f);
    qkv_conv_.assign(cfg_.ssm_qkv_dim(), 0.0f);
    ssm_z_.assign(cfg_.ssm_v_dim(), 0.0f);
    ssm_alpha_buf_.assign(cfg_.ssm_time_step_rank, 0.0f);
    ssm_beta_buf_.assign(cfg_.ssm_time_step_rank, 0.0f);
    ssm_y_.assign(cfg_.ssm_v_dim(), 0.0f);
    q_full_.assign(static_cast<size_t>(cfg_.n_heads) * 2 * cfg_.head_dim, 0.0f);
    q_head_.assign(cfg_.q_dim(), 0.0f);
    g_head_.assign(cfg_.q_dim(), 0.0f);
    k_cur_.assign(cfg_.kv_dim(), 0.0f);
    v_cur_.assign(cfg_.kv_dim(), 0.0f);
    attn_out_.assign(cfg_.q_dim(), 0.0f);
    attn_scores_.assign(max_ctx_, 0.0f);
    ffn_gate_.assign(cfg_.n_ff, 0.0f);
    ffn_up_.assign(cfg_.n_ff, 0.0f);
    proj_out_.assign(cfg_.n_embd, 0.0f);
    logits_.assign(cfg_.n_vocab, 0.0f);

    pos_ = 0;
    return true;
}

void CpuEngine::reset() {
    pos_ = 0;
    for (auto& st : ssm_states_) {
        std::fill(st.conv_buf.begin(), st.conv_buf.end(), 0.0f);
        std::fill(st.ssm_s.begin(), st.ssm_s.end(), 0.0f);
    }
    for (auto& kv : kv_caches_) {
        std::fill(kv.k.begin(), kv.k.end(), 0.0f);
        std::fill(kv.v.begin(), kv.v.end(), 0.0f);
    }
}

bool CpuEngine::forward_token(int32_t token_id, bool compute_logits, std::string* err) {
    if (pos_ >= max_ctx_) {
        if (err) *err = "Context limit exceeded (" + std::to_string(max_ctx_) + ")";
        return false;
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg_.n_vocab) {
        if (err) *err = "Token ID out of range: " + std::to_string(token_id);
        return false;
    }

    // Embedding lookup
    const uint64_t row_bytes = (tok_embd_.type == GGMLType::Q6_K)
                               ? (tok_embd_.cols / QK_K) * sizeof(BlockQ6K)
                               : (tok_embd_.type == GGMLType::Q4_K)
                               ? (tok_embd_.cols / QK_K) * sizeof(BlockQ4K)
                               : tok_embd_.cols * sizeof(float);
    const uint8_t* emb_row = static_cast<const uint8_t*>(tok_embd_.data) + static_cast<uint64_t>(token_id) * row_bytes;
    dequant_row(emb_row, tok_embd_.type, x_.data(), cfg_.n_embd);

    const uint32_t E = cfg_.n_embd;
    const uint32_t D = cfg_.head_dim;
    const uint32_t K = cfg_.ssm_conv_kernel;
    const uint32_t d_k = cfg_.ssm_state_size;
    const uint32_t n_qk_heads = cfg_.ssm_group_count;
    const uint32_t n_v_heads = cfg_.ssm_time_step_rank;
    const uint32_t qkv_dim = cfg_.ssm_qkv_dim();
    const uint32_t qk_dim = cfg_.ssm_qk_dim();
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d_k));
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& lw = layers_[l];
        rmsnorm_cpu(x_.data(), lw.attn_norm, x_norm_.data(), E, cfg_.rms_eps);

        if (lw.is_full_attn) {
            // Gated GQA attention
            matvec_cpu(lw.attn_q.data, lw.attn_q.type, lw.attn_q.cols, lw.attn_q.rows, x_norm_.data(), q_full_.data());
            matvec_cpu(lw.attn_k.data, lw.attn_k.type, lw.attn_k.cols, lw.attn_k.rows, x_norm_.data(), k_cur_.data());
            matvec_cpu(lw.attn_v.data, lw.attn_v.type, lw.attn_v.cols, lw.attn_v.rows, x_norm_.data(), v_cur_.data());

            for (uint32_t h = 0; h < cfg_.n_heads; ++h) {
                if (cfg_.q_gate_interleaved) {
                    std::memcpy(q_head_.data() + h * D, q_full_.data() + (2 * h) * D, D * sizeof(float));
                    std::memcpy(g_head_.data() + h * D, q_full_.data() + (2 * h + 1) * D, D * sizeof(float));
                } else {
                    std::memcpy(q_head_.data() + h * D, q_full_.data() + h * D, D * sizeof(float));
                    std::memcpy(g_head_.data() + h * D, q_full_.data() + cfg_.q_dim() + h * D, D * sizeof(float));
                }
                rmsnorm_cpu(q_head_.data() + h * D, lw.attn_q_norm, q_head_.data() + h * D, D, cfg_.rms_eps);
                apply_rope_cpu(q_head_.data() + h * D, D, cfg_.rope_dim, pos_, cfg_.rope_freq_base, cfg_.rope_neox);
            }

            for (uint32_t kh = 0; kh < cfg_.n_kv_heads; ++kh) {
                rmsnorm_cpu(k_cur_.data() + kh * D, lw.attn_k_norm, k_cur_.data() + kh * D, D, cfg_.rms_eps);
                apply_rope_cpu(k_cur_.data() + kh * D, D, cfg_.rope_dim, pos_, cfg_.rope_freq_base, cfg_.rope_neox);
            }

            KVCache& kv = kv_caches_[layer_state_idx_[l]];
            std::memcpy(kv.k.data() + static_cast<size_t>(pos_) * cfg_.kv_dim(), k_cur_.data(), cfg_.kv_dim() * sizeof(float));
            std::memcpy(kv.v.data() + static_cast<size_t>(pos_) * cfg_.kv_dim(), v_cur_.data(), cfg_.kv_dim() * sizeof(float));

            const uint32_t kv_group = cfg_.n_heads / cfg_.n_kv_heads;
            const uint32_t seq_len = pos_ + 1;
            for (uint32_t h = 0; h < cfg_.n_heads; ++h) {
                const uint32_t kh = h / kv_group;
                const float* qh = q_head_.data() + h * D;
                const float* gh = g_head_.data() + h * D;
                float max_s = -1e30f;
                for (uint32_t t = 0; t < seq_len; ++t) {
                    const float* kt = kv.k.data() + static_cast<size_t>(t) * cfg_.kv_dim() + kh * D;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) dot += qh[d] * kt[d];
                    const float sc = dot * attn_scale;
                    attn_scores_[t] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (uint32_t t = 0; t < seq_len; ++t) {
                    const float e = std::exp(attn_scores_[t] - max_s);
                    attn_scores_[t] = e;
                    sum_e += e;
                }
                const float inv_s = 1.0f / sum_e;
                float* oh = attn_out_.data() + h * D;
                std::fill(oh, oh + D, 0.0f);
                for (uint32_t t = 0; t < seq_len; ++t) {
                    const float p = attn_scores_[t] * inv_s;
                    const float* vt = kv.v.data() + static_cast<size_t>(t) * cfg_.kv_dim() + kh * D;
                    for (uint32_t d = 0; d < D; ++d) oh[d] += p * vt[d];
                }
                for (uint32_t d = 0; d < D; ++d) oh[d] *= sigmoid(gh[d]);
            }

            matvec_cpu(lw.attn_output.data, lw.attn_output.type, lw.attn_output.cols, lw.attn_output.rows,
                       attn_out_.data(), proj_out_.data());
        } else {
            // Gated DeltaNet (linear recurrent attention)
            matvec_cpu(lw.attn_qkv.data, lw.attn_qkv.type, lw.attn_qkv.cols, lw.attn_qkv.rows, x_norm_.data(), qkv_.data());
            matvec_cpu(lw.attn_gate.data, lw.attn_gate.type, lw.attn_gate.cols, lw.attn_gate.rows, x_norm_.data(), ssm_z_.data());
            matvec_cpu(lw.ssm_alpha.data, lw.ssm_alpha.type, lw.ssm_alpha.cols, lw.ssm_alpha.rows, x_norm_.data(), ssm_alpha_buf_.data());
            matvec_cpu(lw.ssm_beta.data, lw.ssm_beta.type, lw.ssm_beta.cols, lw.ssm_beta.rows, x_norm_.data(), ssm_beta_buf_.data());

            SSMState& st = ssm_states_[layer_state_idx_[l]];
            // Depthwise causal conv1d + SiLU
            const uint32_t hist_len = K - 1;
            for (uint32_t c = 0; c < qkv_dim; ++c) {
                float* hb = st.conv_buf.data() + c * hist_len;
                const float* cw = lw.ssm_conv1d + c * K;
                float acc = cw[hist_len] * qkv_[c];
                for (uint32_t j = 0; j < hist_len; ++j) acc += cw[j] * hb[j];
                for (uint32_t j = 0; j + 1 < hist_len; ++j) hb[j] = hb[j + 1];
                if (hist_len > 0) hb[hist_len - 1] = qkv_[c];
                qkv_conv_[c] = silu(acc);
            }

            // Q, K L2-normalization per head
            float* q_base = qkv_conv_.data();
            float* k_base = qkv_conv_.data() + qk_dim;
            float* v_base = qkv_conv_.data() + 2 * qk_dim;
            for (uint32_t qh = 0; qh < n_qk_heads; ++qh) {
                l2_norm_cpu(q_base + qh * d_k, d_k, cfg_.rms_eps);
                l2_norm_cpu(k_base + qh * d_k, d_k, cfg_.rms_eps);
            }

            const uint32_t v_per_qk = n_v_heads / n_qk_heads;
            for (uint32_t vh = 0; vh < n_v_heads; ++vh) {
                const uint32_t qh = vh / v_per_qk;
                const float* qv = q_base + qh * d_k;
                const float* kv = k_base + qh * d_k;
                const float* vv = v_base + vh * d_k;
                const float g = std::exp(lw.ssm_a[vh] * softplus(ssm_alpha_buf_[vh] + lw.ssm_dt_bias[vh]));
                const float beta = sigmoid(ssm_beta_buf_[vh]);

                float* S = st.ssm_s.data() + static_cast<size_t>(vh) * d_k * d_k;
                float* yh = ssm_y_.data() + vh * d_k;

                for (uint32_t vi = 0; vi < d_k; ++vi) {
                    float* s_row = S + vi * d_k;
                    float kv_mem = 0.0f;
                    for (uint32_t ki = 0; ki < d_k; ++ki) {
                        const float sv = s_row[ki] * g;
                        s_row[ki] = sv;
                        kv_mem += sv * kv[ki];
                    }
                    const float delta = (vv[vi] - kv_mem) * beta;
                    float out_v = 0.0f;
                    for (uint32_t ki = 0; ki < d_k; ++ki) {
                        const float sv = s_row[ki] + kv[ki] * delta;
                        s_row[ki] = sv;
                        out_v += sv * qv[ki];
                    }
                    yh[vi] = out_v * q_scale;
                }

                // Gated RMSNorm per head: rmsnorm(y_h, ssm_norm, eps) * silu(z_h)
                rmsnorm_cpu(yh, lw.ssm_norm, yh, d_k, cfg_.rms_eps);
                const float* zh = ssm_z_.data() + vh * d_k;
                for (uint32_t vi = 0; vi < d_k; ++vi) yh[vi] *= silu(zh[vi]);
            }

            matvec_cpu(lw.ssm_out.data, lw.ssm_out.type, lw.ssm_out.cols, lw.ssm_out.rows, ssm_y_.data(), proj_out_.data());
        }

        for (uint32_t i = 0; i < E; ++i) x_[i] += proj_out_[i];

        // SwiGLU FFN
        rmsnorm_cpu(x_.data(), lw.post_attn_norm, x_norm_.data(), E, cfg_.rms_eps);
        matvec_cpu(lw.ffn_gate.data, lw.ffn_gate.type, lw.ffn_gate.cols, lw.ffn_gate.rows, x_norm_.data(), ffn_gate_.data());
        matvec_cpu(lw.ffn_up.data, lw.ffn_up.type, lw.ffn_up.cols, lw.ffn_up.rows, x_norm_.data(), ffn_up_.data());
        for (uint32_t i = 0; i < cfg_.n_ff; ++i) ffn_gate_[i] = silu(ffn_gate_[i]) * ffn_up_[i];
        matvec_cpu(lw.ffn_down.data, lw.ffn_down.type, lw.ffn_down.cols, lw.ffn_down.rows, ffn_gate_.data(), proj_out_.data());
        for (uint32_t i = 0; i < E; ++i) x_[i] += proj_out_[i];
    }

    rmsnorm_cpu(x_.data(), output_norm_, x_norm_.data(), E, cfg_.rms_eps);
    if (compute_logits) {
        matvec_cpu(output_w_.data, output_w_.type, output_w_.cols, output_w_.rows, x_norm_.data(), logits_.data());
    }
    ++pos_;
    return true;
}

EngineStats CpuEngine::stats() const {
    EngineStats s;
    s.backend_name = "cpu";
    s.device_name = "CPU Reference (F32, 8 threads)";
    s.weight_bytes = weight_bytes_;
    uint64_t sb = 0;
    for (const auto& st : ssm_states_) {
        sb += (st.conv_buf.size() + st.ssm_s.size()) * sizeof(float);
    }
    uint64_t kb = 0;
    for (const auto& kv : kv_caches_) {
        kb += (kv.k.size() + kv.v.size()) * sizeof(float);
    }
    s.state_bytes = sb;
    s.kv_bytes = kb;
    s.max_ctx = max_ctx_;
    s.pos = pos_;
    return s;
}

} // namespace mp
