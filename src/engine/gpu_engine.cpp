#include "engine/gpu_engine.hpp"

#include "core/quant.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <sstream>
#include <thread>
#include <vector>

#ifndef MINICPM_KERNEL_DIR
#define MINICPM_KERNEL_DIR "src/gpu/kernels"
#endif

namespace mp {

namespace {

inline void get_scale_min_k4_local(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

// 100% lossless Q6_K -> contiguous int8[32] + ushort sc2 + fp16 d repack.
// Matches src/core/quant.cpp dequant_row_q6_k exactly and enables 83.56 GB/s loads on RX 550.
void repack_q6k_to_i8(const BlockQ6K* blocks, uint64_t n_blocks,
                      std::vector<int8_t>& q_buf,
                      std::vector<uint16_t>& sc_buf,
                      std::vector<uint16_t>& d_buf) {
    q_buf.resize(n_blocks * 256u);
    sc_buf.resize(n_blocks * 8u);
    d_buf.resize(n_blocks);

    for (uint64_t b = 0; b < n_blocks; ++b) {
        const BlockQ6K& blk = blocks[b];
        int8_t q[256];
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = blk.ql + n * 64;
            const uint8_t* qh = blk.qh + n * 32;
            const int base = n * 128;
            for (int l = 0; l < 32; ++l) {
                q[base + l + 0]  = static_cast<int8_t>(((ql[l + 0]  & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
                q[base + l + 32] = static_cast<int8_t>(((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                q[base + l + 64] = static_cast<int8_t>(((ql[l + 0]  >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32);
                q[base + l + 96] = static_cast<int8_t>(((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32);
            }
        }
        std::memcpy(q_buf.data() + b * 256u, q, 256u);
        for (int c = 0; c < 8; ++c) {
            const uint8_t s0 = static_cast<uint8_t>(blk.scales[2 * c + 0]);
            const uint8_t s1 = static_cast<uint8_t>(blk.scales[2 * c + 1]);
            sc_buf[b * 8u + static_cast<uint64_t>(c)] =
                static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
        }
        d_buf[b] = blk.d;
    }
}

// Q4_K -> packed SOA (uint4 nibble-interleaved qs + half2 pre-multiplied [d*sc, dmin*m]).
// Matches q4k_dot32_u4 in polaris_qwen35.cl exactly.
void repack_q4k_to_soa(const BlockQ4K* blocks, uint64_t n_blocks,
                       std::vector<uint8_t>& qs_buf,
                       std::vector<uint16_t>& dm_buf) {
    qs_buf.resize(n_blocks * 8u * 16u);
    dm_buf.resize(n_blocks * 8u * 2u);

    for (uint64_t b = 0; b < n_blocks; ++b) {
        const BlockQ4K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);

        for (int g = 0; g < 4; ++g) {
            const uint8_t* q = blk.qs + g * 32;
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_local(2 * g + 0, blk.scales, sc0, m0);
            get_scale_min_k4_local(2 * g + 1, blk.scales, sc1, m1);

            uint8_t w0[32], w1[32];
            for (int l = 0; l < 32; ++l) {
                w0[l] = static_cast<uint8_t>(q[l] & 0x0Fu);
                w1[l] = static_cast<uint8_t>(q[l] >> 4);
            }

            auto pack32 = [&](int c_idx, const uint8_t* w, uint8_t sc, uint8_t m) {
                const uint64_t idx = b * 8u + static_cast<uint64_t>(c_idx);
                uint8_t* dst = qs_buf.data() + idx * 16u;
                for (int u = 0; u < 4; ++u) {
                    for (int lane = 0; lane < 4; ++lane) {
                        dst[4 * u + lane] = static_cast<uint8_t>(
                            (w[8 * u + lane] & 0x0Fu) | ((w[8 * u + 4 + lane] & 0x0Fu) << 4));
                    }
                }
                dm_buf[2 * idx + 0] = fp32_to_fp16(d * static_cast<float>(sc));
                dm_buf[2 * idx + 1] = fp32_to_fp16(dmin * static_cast<float>(m));
            };

            pack32(2 * g + 0, w0, sc0, m0);
            pack32(2 * g + 1, w1, sc1, m1);
        }
    }
}

inline size_t round_up_64(size_t n) {
    return ((n + 63u) / 64u) * 64u;
}

inline size_t subgs_to_global64(size_t subgs) {
    const size_t wgs = (subgs + 1u) / 2u;
    return std::max<size_t>(1, wgs) * 64u;
}

uint64_t estimate_repacked_bytes(const GGUFFile& gguf) {
    uint64_t total = 0;
    for (const auto& t : gguf.tensors()) {
        const uint64_t n = t.nelements();
        if (t.name.find("ssm_alpha.weight") != std::string::npos ||
            t.name.find("ssm_beta.weight") != std::string::npos) {
            total += n * sizeof(float);
        } else if (t.type == GGMLType::Q6_K) {
            const uint64_t nb = n / QK_K;
            total += nb * (256u + 16u + 2u);
        } else if (t.type == GGMLType::Q4_K) {
            const uint64_t nb = n / QK_K;
            total += nb * (128u + 32u);
        } else {
            total += t.byte_size;
        }
    }
    return total;
}

} // namespace

GpuEngine::~GpuEngine() {
    release_all();
}

void GpuEngine::release_all() {
    for (cl_mem b : owned_buffers_) cl_.free_buffer(b);
    owned_buffers_.clear();
    layers_.clear();
    ssm_conv_buf_.clear();
    ssm_state_s_.clear();
    kv_k_.clear();
    kv_v_.clear();

    d_tok_ids_ = d_bx_ = d_bx_norm_ = d_bproj_ = d_bqkv_ = d_bqkv_conv_ = nullptr;
    d_bssm_z_ = d_bssm_alpha_ = d_bssm_beta_ = d_bssm_y_ = nullptr;
    d_bq_full_ = d_bq_head_ = d_bg_head_ = d_bk_cur_ = d_bv_cur_ = d_battn_out_ = d_bffn_act_ = nullptr;

    auto rel_k = [&](cl_kernel& k) {
        if (k) { cl_.fn().ReleaseKernel(k); k = nullptr; }
    };
    rel_k(k_embed_q6k_i8_);
    rel_k(k_embed_q6k_i8_batch_);
    rel_k(k_rmsnorm_);
    rel_k(k_res_add_rmsnorm_);
    rel_k(k_matvec_q6k_i8_r8_);
    rel_k(k_matmul_q6k_i8_t16_r2_);
    rel_k(k_matvec_q4k_u4_h2_r8_);
    rel_k(k_matvec_q4k_kv_h2_r8_);
    rel_k(k_matvec_q4k_gate_up_swiglu_h2_r4_);
    rel_k(k_matmul_q4k_u4_h2_t16_r2_);
    rel_k(k_matmul_q4k_gate_up_swiglu_t16_r1_);
    rel_k(k_ssm_alpha_beta_batch_);
    rel_k(k_conv1d_silu_batch_);
    rel_k(k_deltanet_chunk_);
    rel_k(k_ssm_norm_silu_gate_);
    rel_k(k_qk_norm_rope_kv_);
    rel_k(k_gqa_decode_w64_);
    rel_k(k_argmax1_);
    rel_k(k_argmax2_);

    if (prog_) {
        cl_.fn().ReleaseProgram(prog_);
        prog_ = nullptr;
    }
    cl_.shutdown();
    state_bytes_ = 0;
    kv_bytes_ = 0;
    weight_bytes_ = 0;
    repacked_weight_bytes_ = 0;
}

bool GpuEngine::upload_tensor(const GGUFFile& gguf, const std::string& name, GpuTensor& out, std::string* err) {
    const GGUFTensorInfo* t = gguf.find_tensor(name);
    if (!t) {
        if (err) *err = "Missing tensor: " + name;
        return false;
    }
    out = {};
    out.type = t->type;
    out.cols = static_cast<uint32_t>(t->cols());
    out.rows = static_cast<uint32_t>(t->rows());
    out.raw_bytes = t->byte_size;

    if (t->type == GGMLType::Q6_K) {
        if ((out.cols % QK_K) != 0) {
            if (err) *err = "Q6_K tensor cols not multiple of 256: " + name;
            return false;
        }
        const uint64_t n_blocks = t->nelements() / QK_K;
        std::vector<int8_t> q_buf;
        std::vector<uint16_t> sc_buf, d_buf;
        repack_q6k_to_i8(reinterpret_cast<const BlockQ6K*>(t->data), n_blocks, q_buf, sc_buf, d_buf);

        out.buf = cl_.alloc_buffer(q_buf.size() * sizeof(int8_t), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, q_buf.data(), err);
        out.meta1 = cl_.alloc_buffer(sc_buf.size() * sizeof(uint16_t), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sc_buf.data(), err);
        out.meta2 = cl_.alloc_buffer(d_buf.size() * sizeof(uint16_t), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, d_buf.data(), err);
        if (!out.buf || !out.meta1 || !out.meta2) return false;
        owned_buffers_.push_back(out.buf);
        owned_buffers_.push_back(out.meta1);
        owned_buffers_.push_back(out.meta2);
        out.vram_bytes = q_buf.size() * sizeof(int8_t) + sc_buf.size() * sizeof(uint16_t) + d_buf.size() * sizeof(uint16_t);
        repacked_weight_bytes_ += out.vram_bytes;
        return true;
    }

    if (t->type == GGMLType::Q4_K) {
        if ((out.cols % QK_K) != 0) {
            if (err) *err = "Q4_K tensor cols not multiple of 256: " + name;
            return false;
        }
        const uint64_t n_blocks = t->nelements() / QK_K;
        std::vector<uint8_t> qs_buf;
        std::vector<uint16_t> dm_buf;
        repack_q4k_to_soa(reinterpret_cast<const BlockQ4K*>(t->data), n_blocks, qs_buf, dm_buf);

        out.buf = cl_.alloc_buffer(qs_buf.size() * sizeof(uint8_t), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, qs_buf.data(), err);
        out.meta1 = cl_.alloc_buffer(dm_buf.size() * sizeof(uint16_t), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, dm_buf.data(), err);
        if (!out.buf || !out.meta1) return false;
        owned_buffers_.push_back(out.buf);
        owned_buffers_.push_back(out.meta1);
        out.vram_bytes = qs_buf.size() * sizeof(uint8_t) + dm_buf.size() * sizeof(uint16_t);
        repacked_weight_bytes_ += out.vram_bytes;
        return true;
    }

    if (t->type == GGMLType::F32) {
        out.buf = cl_.alloc_buffer(t->byte_size, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, t->data, err);
        if (!out.buf) return false;
        owned_buffers_.push_back(out.buf);
        out.vram_bytes = t->byte_size;
        repacked_weight_bytes_ += out.vram_bytes;
        return true;
    }

    if (err) *err = "Unsupported GPU tensor type: " + name + " (" + ggml_type_name(t->type) + ")";
    return false;
}

bool GpuEngine::upload_tensor_as_f32(const GGUFFile& gguf, const std::string& name, GpuTensor& out, std::string* err) {
    const GGUFTensorInfo* t = gguf.find_tensor(name);
    if (!t) {
        if (err) *err = "Missing tensor: " + name;
        return false;
    }
    out = {};
    out.type = GGMLType::F32;
    out.cols = static_cast<uint32_t>(t->cols());
    out.rows = static_cast<uint32_t>(t->rows());
    out.raw_bytes = t->byte_size;

    const uint64_t n = t->nelements();
    std::vector<float> f32(n);
    if (t->type == GGMLType::F32) {
        std::memcpy(f32.data(), t->data, n * sizeof(float));
    } else if (t->type == GGMLType::F16) {
        const auto* h = reinterpret_cast<const uint16_t*>(t->data);
        for (uint64_t i = 0; i < n; ++i) f32[i] = fp16_to_fp32(h[i]);
    } else if (t->type == GGMLType::Q4_K || t->type == GGMLType::Q6_K) {
        if ((out.cols % QK_K) != 0) {
            if (err) *err = "Quantized tensor cols not multiple of 256: " + name;
            return false;
        }
        const uint64_t row_bytes = (t->type == GGMLType::Q4_K)
            ? (static_cast<uint64_t>(out.cols) / QK_K) * sizeof(BlockQ4K)
            : (static_cast<uint64_t>(out.cols) / QK_K) * sizeof(BlockQ6K);
        for (uint32_t r = 0; r < out.rows; ++r) {
            dequant_row(t->data + static_cast<uint64_t>(r) * row_bytes, t->type,
                        f32.data() + static_cast<uint64_t>(r) * out.cols, out.cols);
        }
    } else {
        if (err) *err = "Unsupported alpha/beta tensor type: " + name + " (" + ggml_type_name(t->type) + ")";
        return false;
    }

    const size_t bytes = n * sizeof(float);
    out.buf = cl_.alloc_buffer(bytes, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, f32.data(), err);
    if (!out.buf) return false;
    owned_buffers_.push_back(out.buf);
    out.vram_bytes = bytes;
    repacked_weight_bytes_ += out.vram_bytes;
    return true;
}

cl_mem GpuEngine::upload_f32(const GGUFFile& gguf, const std::string& name, uint64_t expect_n, std::string* err) {
    const GGUFTensorInfo* t = gguf.find_tensor(name);
    if (!t) {
        if (err) *err = "Missing F32 tensor: " + name;
        return nullptr;
    }
    if (t->type != GGMLType::F32 || (expect_n > 0 && t->nelements() != expect_n)) {
        if (err) *err = "Bad F32 tensor: " + name;
        return nullptr;
    }
    cl_mem buf = cl_.alloc_buffer(t->byte_size, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, t->data, err);
    if (!buf) return nullptr;
    owned_buffers_.push_back(buf);
    repacked_weight_bytes_ += t->byte_size;
    return buf;
}

bool GpuEngine::load(const GGUFFile& gguf, uint32_t max_ctx, std::string* err) {
    release_all();
    if (!gguf.is_open()) {
        if (err) *err = "GGUF file is not open";
        return false;
    }
    if (!cl_.init(err, true)) return false;

    if (!cl_.device_info().has_subgroup_shuffle || !cl_.device_info().has_fp16) {
        if (err) {
            *err = "OpenCL device lacks required cl_khr_subgroup_shuffle or cl_khr_fp16 extension (" +
                   cl_.device_info().name + ")";
        }
        return false;
    }

    cfg_ = gguf.parse_config();
    max_ctx_ = std::max<uint32_t>(1, max_ctx);
    weight_bytes_ = gguf.total_tensor_bytes();

    if (cfg_.ssm_state_size != 128u) {
        if (err) *err = "v2 DeltaNet kernel requires ssm_state_size == 128 (got " + std::to_string(cfg_.ssm_state_size) + ")";
        return false;
    }
    if (cfg_.head_dim != 256u) {
        if (err) *err = "v2 GQA kernel requires head_dim == 256 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if ((cfg_.n_embd % 32u) != 0u) {
        if (err) *err = "v2 kernels require n_embd multiple of 32";
        return false;
    }

    // Display-driver VRAM headroom check BEFORE allocating weights/KV/state.
    uint64_t proj_weights = estimate_repacked_bytes(gguf);
    uint64_t proj_kv = 0;
    uint64_t proj_state = 0;
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (cfg_.is_full_attn(l)) {
            proj_kv += 2ull * static_cast<uint64_t>(max_ctx_) * cfg_.kv_dim() * sizeof(uint16_t);
        } else {
            proj_state += static_cast<uint64_t>(cfg_.ssm_qkv_dim()) * (cfg_.ssm_conv_kernel - 1u) * sizeof(float);
            proj_state += static_cast<uint64_t>(cfg_.ssm_time_step_rank) * cfg_.ssm_state_size * cfg_.ssm_state_size * sizeof(float);
        }
    }
    const uint64_t proj_scratch = 32ull * 1024ull * 1024ull; // activations + logits + safety margin
    const uint64_t proj_total = proj_weights + proj_kv + proj_state + proj_scratch;
    const uint64_t dev_total = cl_.device_info().global_mem_bytes;
    const uint64_t reserve = static_cast<uint64_t>(safety_.vram_reserve_mb) * 1024ull * 1024ull;
    if (dev_total > 0 && reserve < dev_total && proj_total > (dev_total - reserve)) {
        if (err) {
            std::ostringstream oss;
            oss << "Display-safe VRAM guard refused allocation: projected "
                << (proj_total / (1024 * 1024)) << " MiB exceeds budget "
                << ((dev_total - reserve) / (1024 * 1024)) << " MiB ("
                << (dev_total / (1024 * 1024)) << " MiB total minus "
                << safety_.vram_reserve_mb << " MiB display reserve). "
                << "Reduce --ctx or lower --vram-reserve-mb.";
            *err = oss.str();
        }
        return false;
    }

    const std::string kpath = kernel_path_.empty()
        ? (std::string(MINICPM_KERNEL_DIR) + "/polaris_qwen35.cl")
        : kernel_path_;
    prog_ = cl_.build_program_from_file(kpath, "-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros", err);
    if (!prog_) return false;

    auto mk = [&](cl_kernel& dst, const char* name) -> bool {
        dst = cl_.create_kernel(prog_, name, err);
        return dst != nullptr;
    };
    if (!mk(k_embed_q6k_i8_, "embed_lookup_q6k_i8") ||
        !mk(k_embed_q6k_i8_batch_, "embed_lookup_q6k_i8_batch") ||
        !mk(k_rmsnorm_, "rmsnorm_f32") ||
        !mk(k_res_add_rmsnorm_, "res_add_rmsnorm_f32") ||
        !mk(k_matvec_q6k_i8_r8_, "matvec_q6k_i8_r8") ||
        !mk(k_matmul_q6k_i8_t16_r2_, "matmul_q6k_i8_t16_r2") ||
        !mk(k_matvec_q4k_u4_h2_r8_, "matvec_q4k_soa_u4_h2_r8") ||
        !mk(k_matvec_q4k_kv_h2_r8_, "matvec_q4k_kv_h2_r8") ||
        !mk(k_matvec_q4k_gate_up_swiglu_h2_r4_, "matvec_q4k_gate_up_swiglu_h2_r4") ||
        !mk(k_matmul_q4k_u4_h2_t16_r2_, "matmul_q4k_u4_h2_t16_r2") ||
        !mk(k_matmul_q4k_gate_up_swiglu_t16_r1_, "matmul_q4k_gate_up_swiglu_t16_r1") ||
        !mk(k_ssm_alpha_beta_batch_, "ssm_alpha_beta_f32_batch") ||
        !mk(k_conv1d_silu_batch_, "deltanet_conv1d_silu_batch") ||
        !mk(k_deltanet_chunk_, "deltanet_chunk_f32_split4_64") ||
        !mk(k_ssm_norm_silu_gate_, "ssm_norm_silu_gate_f32") ||
        !mk(k_qk_norm_rope_kv_, "attn_qk_norm_rope_kv_append") ||
        !mk(k_gqa_decode_w64_, "gqa_decode_attn_f16kv_w64") ||
        !mk(k_argmax1_, "argmax_stage1") ||
        !mk(k_argmax2_, "argmax_stage2")) {
        return false;
    }

    if (!upload_tensor(gguf, "token_embd.weight", tok_embd_, err)) return false;
    if (tok_embd_.type != GGMLType::Q6_K) {
        if (err) *err = "v2 embed kernel currently requires Q6_K token_embd.weight";
        return false;
    }
    if (cfg_.tied_output) {
        output_w_ = tok_embd_;
    } else if (!upload_tensor(gguf, "output.weight", output_w_, err)) {
        return false;
    }
    output_norm_ = upload_f32(gguf, "output_norm.weight", cfg_.n_embd, err);
    if (!output_norm_) return false;
    if (safety_.flush_per_layer) cl_.flush();

    layers_.resize(cfg_.n_layers);
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerGpu& lw = layers_[l];
        lw.is_full_attn = cfg_.is_full_attn(l);
        lw.attn_norm = upload_f32(gguf, p + "attn_norm.weight", cfg_.n_embd, err);
        lw.post_attn_norm = upload_f32(gguf, p + "post_attention_norm.weight", cfg_.n_embd, err);
        if (!lw.attn_norm || !lw.post_attn_norm) return false;

        if (!upload_tensor(gguf, p + "ffn_gate.weight", lw.ffn_gate, err)) return false;
        if (!upload_tensor(gguf, p + "ffn_up.weight", lw.ffn_up, err)) return false;
        if (!upload_tensor(gguf, p + "ffn_down.weight", lw.ffn_down, err)) return false;

        if (lw.is_full_attn) {
            if (!upload_tensor(gguf, p + "attn_q.weight", lw.attn_q, err)) return false;
            if (!upload_tensor(gguf, p + "attn_k.weight", lw.attn_k, err)) return false;
            if (!upload_tensor(gguf, p + "attn_v.weight", lw.attn_v, err)) return false;
            if (!upload_tensor(gguf, p + "attn_output.weight", lw.attn_output, err)) return false;
            lw.attn_q_norm = upload_f32(gguf, p + "attn_q_norm.weight", cfg_.head_dim, err);
            lw.attn_k_norm = upload_f32(gguf, p + "attn_k_norm.weight", cfg_.head_dim, err);
            if (!lw.attn_q_norm || !lw.attn_k_norm) return false;

            const size_t kv_sz = static_cast<size_t>(max_ctx_) * cfg_.kv_dim() * sizeof(uint16_t);
            cl_mem kb = cl_.alloc_buffer(kv_sz, CL_MEM_READ_WRITE, nullptr, err);
            cl_mem vb = cl_.alloc_buffer(kv_sz, CL_MEM_READ_WRITE, nullptr, err);
            if (!kb || !vb) return false;
            owned_buffers_.push_back(kb);
            owned_buffers_.push_back(vb);
            lw.state_idx = static_cast<int32_t>(kv_k_.size());
            kv_k_.push_back(kb);
            kv_v_.push_back(vb);
            kv_bytes_ += 2ull * kv_sz;
        } else {
            if (!upload_tensor(gguf, p + "attn_qkv.weight", lw.attn_qkv, err)) return false;
            if (!upload_tensor(gguf, p + "attn_gate.weight", lw.attn_gate, err)) return false;
            if (!upload_tensor_as_f32(gguf, p + "ssm_alpha.weight", lw.ssm_alpha, err)) return false;
            if (!upload_tensor_as_f32(gguf, p + "ssm_beta.weight", lw.ssm_beta, err)) return false;
            if (!upload_tensor(gguf, p + "ssm_out.weight", lw.ssm_out, err)) return false;
            lw.ssm_conv1d = upload_f32(gguf, p + "ssm_conv1d.weight",
                                       static_cast<uint64_t>(cfg_.ssm_conv_kernel) * cfg_.ssm_qkv_dim(), err);
            lw.ssm_a = upload_f32(gguf, p + "ssm_a", cfg_.ssm_time_step_rank, err);
            lw.ssm_dt_bias = upload_f32(gguf, p + "ssm_dt.bias", cfg_.ssm_time_step_rank, err);
            lw.ssm_norm = upload_f32(gguf, p + "ssm_norm.weight", cfg_.ssm_state_size, err);
            if (!lw.ssm_conv1d || !lw.ssm_a || !lw.ssm_dt_bias || !lw.ssm_norm) return false;

            const size_t cb_sz = static_cast<size_t>(cfg_.ssm_qkv_dim()) * (cfg_.ssm_conv_kernel - 1u) * sizeof(float);
            const size_t ss_sz = static_cast<size_t>(cfg_.ssm_time_step_rank) * cfg_.ssm_state_size * cfg_.ssm_state_size * sizeof(float);
            cl_mem cb = cl_.alloc_buffer(cb_sz, CL_MEM_READ_WRITE, nullptr, err);
            cl_mem sb = cl_.alloc_buffer(ss_sz, CL_MEM_READ_WRITE, nullptr, err);
            if (!cb || !sb) return false;
            owned_buffers_.push_back(cb);
            owned_buffers_.push_back(sb);
            lw.state_idx = static_cast<int32_t>(ssm_conv_buf_.size());
            ssm_conv_buf_.push_back(cb);
            ssm_state_s_.push_back(sb);
            state_bytes_ += cb_sz + ss_sz;
        }
        if (safety_.flush_per_layer) cl_.flush();
    }

    auto alloc_rw = [&](cl_mem& dst, size_t elems, size_t esz = sizeof(float)) -> bool {
        dst = cl_.alloc_buffer(elems * esz, CL_MEM_READ_WRITE, nullptr, err);
        if (!dst) return false;
        owned_buffers_.push_back(dst);
        return true;
    };
    if (!alloc_rw(d_x_, cfg_.n_embd) ||
        !alloc_rw(d_x_norm_, cfg_.n_embd) ||
        !alloc_rw(d_qkv_, cfg_.ssm_qkv_dim()) ||
        !alloc_rw(d_qkv_conv_, cfg_.ssm_qkv_dim()) ||
        !alloc_rw(d_ssm_z_, cfg_.ssm_v_dim()) ||
        !alloc_rw(d_ssm_alpha_, cfg_.ssm_time_step_rank) ||
        !alloc_rw(d_ssm_beta_, cfg_.ssm_time_step_rank) ||
        !alloc_rw(d_ssm_y_, cfg_.ssm_v_dim()) ||
        !alloc_rw(d_q_full_, static_cast<size_t>(cfg_.n_heads) * 2 * cfg_.head_dim) ||
        !alloc_rw(d_q_head_, cfg_.q_dim()) ||
        !alloc_rw(d_g_head_, cfg_.q_dim()) ||
        !alloc_rw(d_k_cur_, cfg_.kv_dim()) ||
        !alloc_rw(d_v_cur_, cfg_.kv_dim()) ||
        !alloc_rw(d_attn_out_, cfg_.q_dim()) ||
        !alloc_rw(d_ffn_act_, cfg_.n_ff) ||
        !alloc_rw(d_proj_out_, cfg_.n_embd) ||
        !alloc_rw(d_logits_, cfg_.n_vocab) ||
        !alloc_rw(d_argmax_val_, 256) ||
        !alloc_rw(d_argmax_idx_, 256, sizeof(int32_t)) ||
        !alloc_rw(d_argmax_out_, 1, sizeof(int32_t))) {
        return false;
    }

    logits_host_.assign(cfg_.n_vocab, 0.0f);
    reset();
    return cl_.finish(err);
}

bool GpuEngine::ensure_batch_buffers(std::string* err) {
    if (d_bx_) return true;
    auto alloc_rw = [&](cl_mem& dst, size_t elems, size_t esz = sizeof(float)) -> bool {
        dst = cl_.alloc_buffer(elems * esz, CL_MEM_READ_WRITE, nullptr, err);
        if (!dst) return false;
        owned_buffers_.push_back(dst);
        return true;
    };
    const size_t B = kMaxBatch;
    return alloc_rw(d_tok_ids_, B, sizeof(int32_t)) &&
           alloc_rw(d_bx_, B * cfg_.n_embd) &&
           alloc_rw(d_bx_norm_, B * cfg_.n_embd) &&
           alloc_rw(d_bproj_, B * cfg_.n_embd) &&
           alloc_rw(d_bqkv_, B * cfg_.ssm_qkv_dim()) &&
           alloc_rw(d_bqkv_conv_, B * cfg_.ssm_qkv_dim()) &&
           alloc_rw(d_bssm_z_, B * cfg_.ssm_v_dim()) &&
           alloc_rw(d_bssm_alpha_, B * cfg_.ssm_time_step_rank) &&
           alloc_rw(d_bssm_beta_, B * cfg_.ssm_time_step_rank) &&
           alloc_rw(d_bssm_y_, B * cfg_.ssm_v_dim()) &&
           alloc_rw(d_bq_full_, B * static_cast<size_t>(cfg_.n_heads) * 2 * cfg_.head_dim) &&
           alloc_rw(d_bq_head_, B * cfg_.q_dim()) &&
           alloc_rw(d_bg_head_, B * cfg_.q_dim()) &&
           alloc_rw(d_bk_cur_, B * cfg_.kv_dim()) &&
           alloc_rw(d_bv_cur_, B * cfg_.kv_dim()) &&
           alloc_rw(d_battn_out_, B * cfg_.q_dim()) &&
           alloc_rw(d_bffn_act_, B * cfg_.n_ff);
}

void GpuEngine::reset() {
    pos_ = 0;
    logits_valid_ = false;
    logits_synced_ = false;
    const size_t cb_sz = static_cast<size_t>(cfg_.ssm_qkv_dim()) * (cfg_.ssm_conv_kernel - 1u) * sizeof(float);
    const size_t ss_sz = static_cast<size_t>(cfg_.ssm_time_step_rank) * cfg_.ssm_state_size * cfg_.ssm_state_size * sizeof(float);
    for (cl_mem b : ssm_conv_buf_) cl_.zero_buffer(b, 0, cb_sz);
    for (cl_mem b : ssm_state_s_) cl_.zero_buffer(b, 0, ss_sz);
    const size_t kv_sz = static_cast<size_t>(max_ctx_) * cfg_.kv_dim() * sizeof(uint16_t);
    for (cl_mem b : kv_k_) cl_.zero_buffer(b, 0, kv_sz);
    for (cl_mem b : kv_v_) cl_.zero_buffer(b, 0, kv_sz);
    cl_.finish();
}

bool GpuEngine::launch_matvec(const GpuTensor& w, cl_mem x, cl_mem y, const char* tag, std::string* err) {
    if (w.type == GGMLType::Q6_K) {
        bool ok = true;
        ok &= cl_.set_arg(k_matvec_q6k_i8_r8_, 0, w.buf);
        ok &= cl_.set_arg(k_matvec_q6k_i8_r8_, 1, w.meta1);
        ok &= cl_.set_arg(k_matvec_q6k_i8_r8_, 2, w.meta2);
        ok &= cl_.set_arg(k_matvec_q6k_i8_r8_, 3, x);
        ok &= cl_.set_arg(k_matvec_q6k_i8_r8_, 4, y);
        ok &= cl_.set_arg(k_matvec_q6k_i8_r8_, 5, w.cols);
        ok &= cl_.set_arg(k_matvec_q6k_i8_r8_, 6, w.rows);
        if (!ok) {
            if (err) *err = std::string("set_arg failed for ") + tag;
            return false;
        }
        const size_t subgs = (w.rows + 7u) / 8u;
        return cl_.launch(k_matvec_q6k_i8_r8_, subgs_to_global64(subgs), 64u,
                          tag, static_cast<double>(w.vram_bytes), err);
    }
    if (w.type == GGMLType::Q4_K) {
        bool ok = true;
        ok &= cl_.set_arg(k_matvec_q4k_u4_h2_r8_, 0, w.buf);
        ok &= cl_.set_arg(k_matvec_q4k_u4_h2_r8_, 1, w.meta1);
        ok &= cl_.set_arg(k_matvec_q4k_u4_h2_r8_, 2, x);
        ok &= cl_.set_arg(k_matvec_q4k_u4_h2_r8_, 3, y);
        ok &= cl_.set_arg(k_matvec_q4k_u4_h2_r8_, 4, w.cols);
        ok &= cl_.set_arg(k_matvec_q4k_u4_h2_r8_, 5, w.rows);
        if (!ok) {
            if (err) *err = std::string("set_arg failed for ") + tag;
            return false;
        }
        const size_t subgs = (w.rows + 7u) / 8u;
        return cl_.launch(k_matvec_q4k_u4_h2_r8_, subgs_to_global64(subgs), 64u,
                          tag, static_cast<double>(w.vram_bytes), err);
    }
    if (err) *err = std::string("Unsupported GPU matvec type for ") + tag;
    return false;
}

bool GpuEngine::launch_matmul(const GpuTensor& w, cl_mem x, cl_mem y, uint32_t bt, const char* tag, std::string* err) {
    if (w.type == GGMLType::Q6_K) {
        bool ok = true;
        ok &= cl_.set_arg(k_matmul_q6k_i8_t16_r2_, 0, w.buf);
        ok &= cl_.set_arg(k_matmul_q6k_i8_t16_r2_, 1, w.meta1);
        ok &= cl_.set_arg(k_matmul_q6k_i8_t16_r2_, 2, w.meta2);
        ok &= cl_.set_arg(k_matmul_q6k_i8_t16_r2_, 3, x);
        ok &= cl_.set_arg(k_matmul_q6k_i8_t16_r2_, 4, y);
        ok &= cl_.set_arg(k_matmul_q6k_i8_t16_r2_, 5, w.cols);
        ok &= cl_.set_arg(k_matmul_q6k_i8_t16_r2_, 6, w.rows);
        ok &= cl_.set_arg(k_matmul_q6k_i8_t16_r2_, 7, bt);
        if (!ok) {
            if (err) *err = std::string("set_arg failed for ") + tag;
            return false;
        }
        const size_t subgs = (w.rows + 1u) / 2u;
        return cl_.launch(k_matmul_q6k_i8_t16_r2_, subgs_to_global64(subgs), 64u,
                          tag, static_cast<double>(w.vram_bytes), err);
    }
    if (w.type == GGMLType::Q4_K) {
        bool ok = true;
        ok &= cl_.set_arg(k_matmul_q4k_u4_h2_t16_r2_, 0, w.buf);
        ok &= cl_.set_arg(k_matmul_q4k_u4_h2_t16_r2_, 1, w.meta1);
        ok &= cl_.set_arg(k_matmul_q4k_u4_h2_t16_r2_, 2, x);
        ok &= cl_.set_arg(k_matmul_q4k_u4_h2_t16_r2_, 3, y);
        ok &= cl_.set_arg(k_matmul_q4k_u4_h2_t16_r2_, 4, w.cols);
        ok &= cl_.set_arg(k_matmul_q4k_u4_h2_t16_r2_, 5, w.rows);
        ok &= cl_.set_arg(k_matmul_q4k_u4_h2_t16_r2_, 6, bt);
        if (!ok) {
            if (err) *err = std::string("set_arg failed for ") + tag;
            return false;
        }
        const size_t subgs = (w.rows + 1u) / 2u;
        return cl_.launch(k_matmul_q4k_u4_h2_t16_r2_, subgs_to_global64(subgs), 64u,
                          tag, static_cast<double>(w.vram_bytes), err);
    }
    if (err) *err = std::string("Unsupported GPU matmul type for ") + tag;
    return false;
}

bool GpuEngine::forward_token(int32_t token_id, bool compute_logits, std::string* err) {
    if (pos_ >= max_ctx_) {
        if (err) *err = "Context limit exceeded (" + std::to_string(max_ctx_) + ")";
        return false;
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg_.n_vocab) {
        if (err) *err = "Token ID out of range: " + std::to_string(token_id);
        return false;
    }

    const uint32_t tid = static_cast<uint32_t>(token_id);
    const uint32_t E = cfg_.n_embd;
    const uint32_t qk_inter = cfg_.q_gate_interleaved ? 1u : 0u;
    const uint32_t neox = cfg_.rope_neox ? 1u : 0u;
    const uint32_t one = 1u;

    // 1. Embedding lookup directly from lossless repacked Q6_K i8 table
    {
        cl_.set_arg(k_embed_q6k_i8_, 0, tok_embd_.buf);
        cl_.set_arg(k_embed_q6k_i8_, 1, tok_embd_.meta1);
        cl_.set_arg(k_embed_q6k_i8_, 2, tok_embd_.meta2);
        cl_.set_arg(k_embed_q6k_i8_, 3, d_x_);
        cl_.set_arg(k_embed_q6k_i8_, 4, tid);
        cl_.set_arg(k_embed_q6k_i8_, 5, E);
        if (!cl_.launch(k_embed_q6k_i8_, round_up_64(E), 64u, "embed", 1096.0, err)) return false;
    }

    auto launch_rmsnorm = [&](cl_mem x, cl_mem w, cl_mem y, const char* tag) -> bool {
        cl_.set_arg(k_rmsnorm_, 0, x);
        cl_.set_arg(k_rmsnorm_, 1, w);
        cl_.set_arg(k_rmsnorm_, 2, y);
        cl_.set_arg(k_rmsnorm_, 3, E);
        cl_.set_arg(k_rmsnorm_, 4, cfg_.rms_eps);
        return cl_.launch(k_rmsnorm_, 256u, 256u, tag, static_cast<double>(E) * 12.0, err);
    };

    auto launch_res_rmsnorm = [&](cl_mem x, cl_mem delta, cl_mem w, cl_mem y, const char* tag) -> bool {
        cl_.set_arg(k_res_add_rmsnorm_, 0, x);
        cl_.set_arg(k_res_add_rmsnorm_, 1, delta);
        cl_.set_arg(k_res_add_rmsnorm_, 2, w);
        cl_.set_arg(k_res_add_rmsnorm_, 3, y);
        cl_.set_arg(k_res_add_rmsnorm_, 4, E);
        cl_.set_arg(k_res_add_rmsnorm_, 5, cfg_.rms_eps);
        return cl_.launch(k_res_add_rmsnorm_, 256u, 256u, tag, static_cast<double>(E) * 20.0, err);
    };

    // Layer 0 starts with rmsnorm; every subsequent norm fuses residual add + rmsnorm (saves 48 launches/tok).
    if (!launch_rmsnorm(d_x_, layers_[0].attn_norm, d_x_norm_, "rmsnorm")) return false;

    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const LayerGpu& lw = layers_[l];

        if (lw.is_full_attn) {
            if (!launch_matvec(lw.attn_q, d_x_norm_, d_q_full_, "attn_q", err)) return false;
            if (lw.attn_k.type == GGMLType::Q4_K && lw.attn_v.type == GGMLType::Q4_K) {
                cl_.set_arg(k_matvec_q4k_kv_h2_r8_, 0, lw.attn_k.buf);
                cl_.set_arg(k_matvec_q4k_kv_h2_r8_, 1, lw.attn_k.meta1);
                cl_.set_arg(k_matvec_q4k_kv_h2_r8_, 2, lw.attn_v.buf);
                cl_.set_arg(k_matvec_q4k_kv_h2_r8_, 3, lw.attn_v.meta1);
                cl_.set_arg(k_matvec_q4k_kv_h2_r8_, 4, d_x_norm_);
                cl_.set_arg(k_matvec_q4k_kv_h2_r8_, 5, d_k_cur_);
                cl_.set_arg(k_matvec_q4k_kv_h2_r8_, 6, d_v_cur_);
                cl_.set_arg(k_matvec_q4k_kv_h2_r8_, 7, lw.attn_k.cols);
                cl_.set_arg(k_matvec_q4k_kv_h2_r8_, 8, lw.attn_k.rows);
                const size_t k_groups = (lw.attn_k.rows + 7u) / 8u;
                if (!cl_.launch(k_matvec_q4k_kv_h2_r8_, subgs_to_global64(2u * k_groups), 64u,
                                "attn_kv", static_cast<double>(lw.attn_k.vram_bytes + lw.attn_v.vram_bytes), err)) {
                    return false;
                }
            } else {
                if (!launch_matvec(lw.attn_k, d_x_norm_, d_k_cur_, "attn_k", err)) return false;
                if (!launch_matvec(lw.attn_v, d_x_norm_, d_v_cur_, "attn_v", err)) return false;
            }

            cl_mem kk = kv_k_[lw.state_idx];
            cl_mem vv = kv_v_[lw.state_idx];
            cl_.set_arg(k_qk_norm_rope_kv_, 0, d_q_full_);
            cl_.set_arg(k_qk_norm_rope_kv_, 1, d_k_cur_);
            cl_.set_arg(k_qk_norm_rope_kv_, 2, d_v_cur_);
            cl_.set_arg(k_qk_norm_rope_kv_, 3, lw.attn_q_norm);
            cl_.set_arg(k_qk_norm_rope_kv_, 4, lw.attn_k_norm);
            cl_.set_arg(k_qk_norm_rope_kv_, 5, d_q_head_);
            cl_.set_arg(k_qk_norm_rope_kv_, 6, d_g_head_);
            cl_.set_arg(k_qk_norm_rope_kv_, 7, kk);
            cl_.set_arg(k_qk_norm_rope_kv_, 8, vv);
            cl_.set_arg(k_qk_norm_rope_kv_, 9, cfg_.n_heads);
            cl_.set_arg(k_qk_norm_rope_kv_, 10, cfg_.n_kv_heads);
            cl_.set_arg(k_qk_norm_rope_kv_, 11, cfg_.head_dim);
            cl_.set_arg(k_qk_norm_rope_kv_, 12, cfg_.rope_dim);
            cl_.set_arg(k_qk_norm_rope_kv_, 13, pos_);
            cl_.set_arg(k_qk_norm_rope_kv_, 14, cfg_.rope_freq_base);
            cl_.set_arg(k_qk_norm_rope_kv_, 15, cfg_.rms_eps);
            cl_.set_arg(k_qk_norm_rope_kv_, 16, qk_inter);
            cl_.set_arg(k_qk_norm_rope_kv_, 17, neox);
            if (!cl_.launch2d(k_qk_norm_rope_kv_,
                              static_cast<size_t>(cfg_.n_heads + cfg_.n_kv_heads) * 256u, 1u,
                              256u, 1u, "qk_norm_rope_kv", 0.0, err)) return false;

            cl_.set_arg(k_gqa_decode_w64_, 0, d_q_head_);
            cl_.set_arg(k_gqa_decode_w64_, 1, d_g_head_);
            cl_.set_arg(k_gqa_decode_w64_, 2, kk);
            cl_.set_arg(k_gqa_decode_w64_, 3, vv);
            cl_.set_arg(k_gqa_decode_w64_, 4, d_attn_out_);
            cl_.set_arg(k_gqa_decode_w64_, 5, cfg_.n_heads);
            cl_.set_arg(k_gqa_decode_w64_, 6, cfg_.n_kv_heads);
            cl_.set_arg(k_gqa_decode_w64_, 7, cfg_.head_dim);
            cl_.set_arg(k_gqa_decode_w64_, 8, pos_);
            const double kv_read = static_cast<double>(pos_ + 1u) * cfg_.kv_dim() * 4.0;
            if (!cl_.launch2d(k_gqa_decode_w64_, static_cast<size_t>(cfg_.n_heads) * 64u, 1u,
                              64u, 1u, "gqa_decode", kv_read, err)) return false;

            if (!launch_matvec(lw.attn_output, d_attn_out_, d_proj_out_, "attn_output", err)) return false;
        } else {
            const char* qkv_tag = (lw.attn_qkv.type == GGMLType::Q6_K) ? "ssm_qkv_q6k" : "ssm_qkv_q4k";
            if (!launch_matvec(lw.attn_qkv, d_x_norm_, d_qkv_, qkv_tag, err)) return false;
            if (!launch_matvec(lw.attn_gate, d_x_norm_, d_ssm_z_, "ssm_gate", err)) return false;

            // Fused alpha + beta (saves 18 launches/tok)
            cl_.set_arg(k_ssm_alpha_beta_batch_, 0, lw.ssm_alpha.buf);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 1, lw.ssm_beta.buf);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 2, d_x_norm_);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 3, d_ssm_alpha_);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 4, d_ssm_beta_);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 5, lw.ssm_alpha.cols);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 6, lw.ssm_alpha.rows);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 7, one);
            if (!cl_.launch(k_ssm_alpha_beta_batch_,
                            static_cast<size_t>(2u * lw.ssm_alpha.rows) * 64u, 64u,
                            "ssm_alpha_beta",
                            static_cast<double>(lw.ssm_alpha.vram_bytes + lw.ssm_beta.vram_bytes), err)) {
                return false;
            }

            cl_mem cbuf = ssm_conv_buf_[lw.state_idx];
            cl_mem sbuf = ssm_state_s_[lw.state_idx];

            cl_.set_arg(k_conv1d_silu_batch_, 0, d_qkv_);
            cl_.set_arg(k_conv1d_silu_batch_, 1, cbuf);
            cl_.set_arg(k_conv1d_silu_batch_, 2, lw.ssm_conv1d);
            cl_.set_arg(k_conv1d_silu_batch_, 3, d_qkv_conv_);
            cl_.set_arg(k_conv1d_silu_batch_, 4, cfg_.ssm_qkv_dim());
            cl_.set_arg(k_conv1d_silu_batch_, 5, cfg_.ssm_conv_kernel);
            cl_.set_arg(k_conv1d_silu_batch_, 6, one);
            if (!cl_.launch(k_conv1d_silu_batch_, round_up_64(cfg_.ssm_qkv_dim()), 64u,
                            "conv1d_silu", static_cast<double>(cfg_.ssm_qkv_dim()) * 40.0, err)) return false;

            cl_.set_arg(k_deltanet_chunk_, 0, sbuf);
            cl_.set_arg(k_deltanet_chunk_, 1, d_qkv_conv_);
            cl_.set_arg(k_deltanet_chunk_, 2, d_ssm_alpha_);
            cl_.set_arg(k_deltanet_chunk_, 3, d_ssm_beta_);
            cl_.set_arg(k_deltanet_chunk_, 4, lw.ssm_a);
            cl_.set_arg(k_deltanet_chunk_, 5, lw.ssm_dt_bias);
            cl_.set_arg(k_deltanet_chunk_, 6, d_ssm_y_);
            cl_.set_arg(k_deltanet_chunk_, 7, cfg_.ssm_group_count);
            cl_.set_arg(k_deltanet_chunk_, 8, cfg_.ssm_time_step_rank);
            cl_.set_arg(k_deltanet_chunk_, 9, cfg_.ssm_state_size);
            cl_.set_arg(k_deltanet_chunk_, 10, cfg_.ssm_state_size);
            cl_.set_arg(k_deltanet_chunk_, 11, cfg_.rms_eps);
            cl_.set_arg(k_deltanet_chunk_, 12, one);
            const double s_rw = static_cast<double>(cfg_.ssm_time_step_rank) *
                                cfg_.ssm_state_size * cfg_.ssm_state_size * 8.0;
            if (!cl_.launch2d(k_deltanet_chunk_, 512u, cfg_.ssm_time_step_rank, 256u, 1u,
                              "deltanet_step", s_rw, err)) return false;

            cl_.set_arg(k_ssm_norm_silu_gate_, 0, d_ssm_y_);
            cl_.set_arg(k_ssm_norm_silu_gate_, 1, d_ssm_z_);
            cl_.set_arg(k_ssm_norm_silu_gate_, 2, lw.ssm_norm);
            cl_.set_arg(k_ssm_norm_silu_gate_, 3, d_ssm_y_);
            cl_.set_arg(k_ssm_norm_silu_gate_, 4, cfg_.ssm_time_step_rank);
            cl_.set_arg(k_ssm_norm_silu_gate_, 5, cfg_.ssm_state_size);
            cl_.set_arg(k_ssm_norm_silu_gate_, 6, cfg_.rms_eps);
            if (!cl_.launch(k_ssm_norm_silu_gate_,
                            static_cast<size_t>(cfg_.ssm_time_step_rank) * cfg_.ssm_state_size,
                            cfg_.ssm_state_size, "ssm_norm_gate",
                            static_cast<double>(cfg_.ssm_v_dim()) * 12.0, err)) return false;

            const char* out_tag = (lw.ssm_out.type == GGMLType::Q6_K) ? "ssm_out_q6k" : "ssm_out_q4k";
            if (!launch_matvec(lw.ssm_out, d_ssm_y_, d_proj_out_, out_tag, err)) return false;
        }

        if (!launch_res_rmsnorm(d_x_, d_proj_out_, lw.post_attn_norm, d_x_norm_, "res_add_rmsnorm")) return false;

        if (lw.ffn_gate.type == GGMLType::Q4_K && lw.ffn_up.type == GGMLType::Q4_K) {
            cl_.set_arg(k_matvec_q4k_gate_up_swiglu_h2_r4_, 0, lw.ffn_gate.buf);
            cl_.set_arg(k_matvec_q4k_gate_up_swiglu_h2_r4_, 1, lw.ffn_gate.meta1);
            cl_.set_arg(k_matvec_q4k_gate_up_swiglu_h2_r4_, 2, lw.ffn_up.buf);
            cl_.set_arg(k_matvec_q4k_gate_up_swiglu_h2_r4_, 3, lw.ffn_up.meta1);
            cl_.set_arg(k_matvec_q4k_gate_up_swiglu_h2_r4_, 4, d_x_norm_);
            cl_.set_arg(k_matvec_q4k_gate_up_swiglu_h2_r4_, 5, d_ffn_act_);
            cl_.set_arg(k_matvec_q4k_gate_up_swiglu_h2_r4_, 6, lw.ffn_gate.cols);
            cl_.set_arg(k_matvec_q4k_gate_up_swiglu_h2_r4_, 7, lw.ffn_gate.rows);
            const size_t subgs = (lw.ffn_gate.rows + 3u) / 4u;
            if (!cl_.launch(k_matvec_q4k_gate_up_swiglu_h2_r4_, subgs_to_global64(subgs), 64u,
                            "ffn_gate_up_swiglu",
                            static_cast<double>(lw.ffn_gate.vram_bytes + lw.ffn_up.vram_bytes), err)) {
                return false;
            }
        } else {
            if (err) *err = "Non-Q4_K FFN gate/up fallback not implemented";
            return false;
        }

        const char* down_tag = (lw.ffn_down.type == GGMLType::Q6_K) ? "ffn_down_q6k" : "ffn_down_q4k";
        if (!launch_matvec(lw.ffn_down, d_ffn_act_, d_proj_out_, down_tag, err)) return false;

        cl_mem next_norm = (l + 1u < cfg_.n_layers) ? layers_[l + 1u].attn_norm : output_norm_;
        if (!launch_res_rmsnorm(d_x_, d_proj_out_, next_norm, d_x_norm_, "res_add_rmsnorm")) return false;
    }

    if (compute_logits) {
        if (!launch_matvec(output_w_, d_x_norm_, d_logits_, "lm_head_q6k", err)) return false;
        logits_valid_ = true;
        logits_synced_ = false;
    }
    ++pos_;
    return true;
}

bool GpuEngine::prefill_chunk(const int32_t* tokens, uint32_t bt, bool compute_last_logits, std::string* err) {
    const uint32_t E = cfg_.n_embd;
    const uint32_t qk_inter = cfg_.q_gate_interleaved ? 1u : 0u;
    const uint32_t neox = cfg_.rope_neox ? 1u : 0u;

    if (!cl_.write_buffer(d_tok_ids_, 0, static_cast<size_t>(bt) * sizeof(int32_t), tokens, true, err)) {
        return false;
    }

    cl_.set_arg(k_embed_q6k_i8_batch_, 0, tok_embd_.buf);
    cl_.set_arg(k_embed_q6k_i8_batch_, 1, tok_embd_.meta1);
    cl_.set_arg(k_embed_q6k_i8_batch_, 2, tok_embd_.meta2);
    cl_.set_arg(k_embed_q6k_i8_batch_, 3, d_tok_ids_);
    cl_.set_arg(k_embed_q6k_i8_batch_, 4, d_bx_);
    cl_.set_arg(k_embed_q6k_i8_batch_, 5, E);
    cl_.set_arg(k_embed_q6k_i8_batch_, 6, bt);
    if (!cl_.launch2d(k_embed_q6k_i8_batch_, round_up_64(E), bt, 64u, 1u,
                      "embed_batch", static_cast<double>(bt) * 1096.0, err)) return false;

    auto launch_rmsnorm_b = [&](cl_mem x, cl_mem w, cl_mem y) -> bool {
        cl_.set_arg(k_rmsnorm_, 0, x);
        cl_.set_arg(k_rmsnorm_, 1, w);
        cl_.set_arg(k_rmsnorm_, 2, y);
        cl_.set_arg(k_rmsnorm_, 3, E);
        cl_.set_arg(k_rmsnorm_, 4, cfg_.rms_eps);
        return cl_.launch(k_rmsnorm_, static_cast<size_t>(bt) * 256u, 256u,
                          "rmsnorm_b", static_cast<double>(bt) * E * 12.0, err);
    };
    auto launch_res_rmsnorm_b = [&](cl_mem x, cl_mem delta, cl_mem w, cl_mem y) -> bool {
        cl_.set_arg(k_res_add_rmsnorm_, 0, x);
        cl_.set_arg(k_res_add_rmsnorm_, 1, delta);
        cl_.set_arg(k_res_add_rmsnorm_, 2, w);
        cl_.set_arg(k_res_add_rmsnorm_, 3, y);
        cl_.set_arg(k_res_add_rmsnorm_, 4, E);
        cl_.set_arg(k_res_add_rmsnorm_, 5, cfg_.rms_eps);
        return cl_.launch(k_res_add_rmsnorm_, static_cast<size_t>(bt) * 256u, 256u,
                          "res_add_rmsnorm_b", static_cast<double>(bt) * E * 20.0, err);
    };

    if (!launch_rmsnorm_b(d_bx_, layers_[0].attn_norm, d_bx_norm_)) return false;

    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const LayerGpu& lw = layers_[l];
        if (lw.is_full_attn) {
            if (!launch_matmul(lw.attn_q, d_bx_norm_, d_bq_full_, bt, "attn_q_b", err)) return false;
            if (!launch_matmul(lw.attn_k, d_bx_norm_, d_bk_cur_, bt, "attn_k_b", err)) return false;
            if (!launch_matmul(lw.attn_v, d_bx_norm_, d_bv_cur_, bt, "attn_v_b", err)) return false;

            cl_mem kk = kv_k_[lw.state_idx];
            cl_mem vv = kv_v_[lw.state_idx];
            cl_.set_arg(k_qk_norm_rope_kv_, 0, d_bq_full_);
            cl_.set_arg(k_qk_norm_rope_kv_, 1, d_bk_cur_);
            cl_.set_arg(k_qk_norm_rope_kv_, 2, d_bv_cur_);
            cl_.set_arg(k_qk_norm_rope_kv_, 3, lw.attn_q_norm);
            cl_.set_arg(k_qk_norm_rope_kv_, 4, lw.attn_k_norm);
            cl_.set_arg(k_qk_norm_rope_kv_, 5, d_bq_head_);
            cl_.set_arg(k_qk_norm_rope_kv_, 6, d_bg_head_);
            cl_.set_arg(k_qk_norm_rope_kv_, 7, kk);
            cl_.set_arg(k_qk_norm_rope_kv_, 8, vv);
            cl_.set_arg(k_qk_norm_rope_kv_, 9, cfg_.n_heads);
            cl_.set_arg(k_qk_norm_rope_kv_, 10, cfg_.n_kv_heads);
            cl_.set_arg(k_qk_norm_rope_kv_, 11, cfg_.head_dim);
            cl_.set_arg(k_qk_norm_rope_kv_, 12, cfg_.rope_dim);
            cl_.set_arg(k_qk_norm_rope_kv_, 13, pos_);
            cl_.set_arg(k_qk_norm_rope_kv_, 14, cfg_.rope_freq_base);
            cl_.set_arg(k_qk_norm_rope_kv_, 15, cfg_.rms_eps);
            cl_.set_arg(k_qk_norm_rope_kv_, 16, qk_inter);
            cl_.set_arg(k_qk_norm_rope_kv_, 17, neox);
            if (!cl_.launch2d(k_qk_norm_rope_kv_,
                              static_cast<size_t>(cfg_.n_heads + cfg_.n_kv_heads) * 256u, bt,
                              256u, 1u, "qk_norm_rope_kv_b", 0.0, err)) return false;

            cl_.set_arg(k_gqa_decode_w64_, 0, d_bq_head_);
            cl_.set_arg(k_gqa_decode_w64_, 1, d_bg_head_);
            cl_.set_arg(k_gqa_decode_w64_, 2, kk);
            cl_.set_arg(k_gqa_decode_w64_, 3, vv);
            cl_.set_arg(k_gqa_decode_w64_, 4, d_battn_out_);
            cl_.set_arg(k_gqa_decode_w64_, 5, cfg_.n_heads);
            cl_.set_arg(k_gqa_decode_w64_, 6, cfg_.n_kv_heads);
            cl_.set_arg(k_gqa_decode_w64_, 7, cfg_.head_dim);
            cl_.set_arg(k_gqa_decode_w64_, 8, pos_);
            const double kv_read = static_cast<double>(pos_ + bt) * cfg_.kv_dim() * 4.0;
            if (!cl_.launch2d(k_gqa_decode_w64_, static_cast<size_t>(cfg_.n_heads) * 64u, bt,
                              64u, 1u, "gqa_prefill", kv_read, err)) return false;

            if (!launch_matmul(lw.attn_output, d_battn_out_, d_bproj_, bt, "attn_output_b", err)) return false;
        } else {
            const char* qkv_tag = (lw.attn_qkv.type == GGMLType::Q6_K) ? "ssm_qkv_q6k_b" : "ssm_qkv_q4k_b";
            if (!launch_matmul(lw.attn_qkv, d_bx_norm_, d_bqkv_, bt, qkv_tag, err)) return false;
            if (!launch_matmul(lw.attn_gate, d_bx_norm_, d_bssm_z_, bt, "ssm_gate_b", err)) return false;

            cl_.set_arg(k_ssm_alpha_beta_batch_, 0, lw.ssm_alpha.buf);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 1, lw.ssm_beta.buf);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 2, d_bx_norm_);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 3, d_bssm_alpha_);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 4, d_bssm_beta_);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 5, lw.ssm_alpha.cols);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 6, lw.ssm_alpha.rows);
            cl_.set_arg(k_ssm_alpha_beta_batch_, 7, bt);
            if (!cl_.launch(k_ssm_alpha_beta_batch_,
                            static_cast<size_t>(2u * lw.ssm_alpha.rows) * 64u, 64u,
                            "ssm_alpha_beta_b",
                            static_cast<double>(lw.ssm_alpha.vram_bytes + lw.ssm_beta.vram_bytes), err)) {
                return false;
            }

            cl_mem cbuf = ssm_conv_buf_[lw.state_idx];
            cl_mem sbuf = ssm_state_s_[lw.state_idx];

            cl_.set_arg(k_conv1d_silu_batch_, 0, d_bqkv_);
            cl_.set_arg(k_conv1d_silu_batch_, 1, cbuf);
            cl_.set_arg(k_conv1d_silu_batch_, 2, lw.ssm_conv1d);
            cl_.set_arg(k_conv1d_silu_batch_, 3, d_bqkv_conv_);
            cl_.set_arg(k_conv1d_silu_batch_, 4, cfg_.ssm_qkv_dim());
            cl_.set_arg(k_conv1d_silu_batch_, 5, cfg_.ssm_conv_kernel);
            cl_.set_arg(k_conv1d_silu_batch_, 6, bt);
            if (!cl_.launch(k_conv1d_silu_batch_, round_up_64(cfg_.ssm_qkv_dim()), 64u,
                            "conv1d_silu_b", static_cast<double>(bt) * cfg_.ssm_qkv_dim() * 12.0, err)) {
                return false;
            }

            cl_.set_arg(k_deltanet_chunk_, 0, sbuf);
            cl_.set_arg(k_deltanet_chunk_, 1, d_bqkv_conv_);
            cl_.set_arg(k_deltanet_chunk_, 2, d_bssm_alpha_);
            cl_.set_arg(k_deltanet_chunk_, 3, d_bssm_beta_);
            cl_.set_arg(k_deltanet_chunk_, 4, lw.ssm_a);
            cl_.set_arg(k_deltanet_chunk_, 5, lw.ssm_dt_bias);
            cl_.set_arg(k_deltanet_chunk_, 6, d_bssm_y_);
            cl_.set_arg(k_deltanet_chunk_, 7, cfg_.ssm_group_count);
            cl_.set_arg(k_deltanet_chunk_, 8, cfg_.ssm_time_step_rank);
            cl_.set_arg(k_deltanet_chunk_, 9, cfg_.ssm_state_size);
            cl_.set_arg(k_deltanet_chunk_, 10, cfg_.ssm_state_size);
            cl_.set_arg(k_deltanet_chunk_, 11, cfg_.rms_eps);
            cl_.set_arg(k_deltanet_chunk_, 12, bt);
            const double s_rw = static_cast<double>(cfg_.ssm_time_step_rank) *
                                cfg_.ssm_state_size * cfg_.ssm_state_size * 8.0;
            if (!cl_.launch2d(k_deltanet_chunk_, 512u, cfg_.ssm_time_step_rank, 256u, 1u,
                              "deltanet_chunk", s_rw, err)) return false;

            cl_.set_arg(k_ssm_norm_silu_gate_, 0, d_bssm_y_);
            cl_.set_arg(k_ssm_norm_silu_gate_, 1, d_bssm_z_);
            cl_.set_arg(k_ssm_norm_silu_gate_, 2, lw.ssm_norm);
            cl_.set_arg(k_ssm_norm_silu_gate_, 3, d_bssm_y_);
            cl_.set_arg(k_ssm_norm_silu_gate_, 4, cfg_.ssm_time_step_rank);
            cl_.set_arg(k_ssm_norm_silu_gate_, 5, cfg_.ssm_state_size);
            cl_.set_arg(k_ssm_norm_silu_gate_, 6, cfg_.rms_eps);
            if (!cl_.launch(k_ssm_norm_silu_gate_,
                            static_cast<size_t>(bt) * cfg_.ssm_time_step_rank * cfg_.ssm_state_size,
                            cfg_.ssm_state_size, "ssm_norm_gate_b",
                            static_cast<double>(bt) * cfg_.ssm_v_dim() * 12.0, err)) return false;

            const char* out_tag = (lw.ssm_out.type == GGMLType::Q6_K) ? "ssm_out_q6k_b" : "ssm_out_q4k_b";
            if (!launch_matmul(lw.ssm_out, d_bssm_y_, d_bproj_, bt, out_tag, err)) return false;
        }

        if (!launch_res_rmsnorm_b(d_bx_, d_bproj_, lw.post_attn_norm, d_bx_norm_)) return false;

        if (lw.ffn_gate.type == GGMLType::Q4_K && lw.ffn_up.type == GGMLType::Q4_K) {
            cl_.set_arg(k_matmul_q4k_gate_up_swiglu_t16_r1_, 0, lw.ffn_gate.buf);
            cl_.set_arg(k_matmul_q4k_gate_up_swiglu_t16_r1_, 1, lw.ffn_gate.meta1);
            cl_.set_arg(k_matmul_q4k_gate_up_swiglu_t16_r1_, 2, lw.ffn_up.buf);
            cl_.set_arg(k_matmul_q4k_gate_up_swiglu_t16_r1_, 3, lw.ffn_up.meta1);
            cl_.set_arg(k_matmul_q4k_gate_up_swiglu_t16_r1_, 4, d_bx_norm_);
            cl_.set_arg(k_matmul_q4k_gate_up_swiglu_t16_r1_, 5, d_bffn_act_);
            cl_.set_arg(k_matmul_q4k_gate_up_swiglu_t16_r1_, 6, lw.ffn_gate.cols);
            cl_.set_arg(k_matmul_q4k_gate_up_swiglu_t16_r1_, 7, lw.ffn_gate.rows);
            cl_.set_arg(k_matmul_q4k_gate_up_swiglu_t16_r1_, 8, bt);
            if (!cl_.launch(k_matmul_q4k_gate_up_swiglu_t16_r1_,
                            subgs_to_global64(lw.ffn_gate.rows), 64u, "ffn_gate_up_swiglu_b",
                            static_cast<double>(lw.ffn_gate.vram_bytes + lw.ffn_up.vram_bytes), err)) {
                return false;
            }
        } else {
            if (err) *err = "Non-Q4_K batched FFN gate/up fallback not implemented";
            return false;
        }

        const char* down_tag = (lw.ffn_down.type == GGMLType::Q6_K) ? "ffn_down_q6k_b" : "ffn_down_q4k_b";
        if (!launch_matmul(lw.ffn_down, d_bffn_act_, d_bproj_, bt, down_tag, err)) return false;

        cl_mem next_norm = (l + 1u < cfg_.n_layers) ? layers_[l + 1u].attn_norm : output_norm_;
        if (!launch_res_rmsnorm_b(d_bx_, d_bproj_, next_norm, d_bx_norm_)) return false;

        if (safety_.flush_per_layer) cl_.flush();
    }

    if (compute_last_logits) {
        const size_t src_off = static_cast<size_t>(bt - 1u) * E * sizeof(float);
        if (!cl_.copy_buffer(d_bx_norm_, d_x_norm_, src_off, 0, E * sizeof(float), err)) return false;
        if (!launch_matvec(output_w_, d_x_norm_, d_logits_, "lm_head_q6k", err)) return false;
        logits_valid_ = true;
        logits_synced_ = false;
    }

    pos_ += bt;
    return true;
}

bool GpuEngine::prefill(const std::vector<int32_t>& tokens, std::string* err) {
    if (tokens.empty()) return true;
    if (pos_ + tokens.size() > max_ctx_) {
        if (err) {
            *err = "Context limit exceeded (" + std::to_string(pos_ + tokens.size()) +
                   " > " + std::to_string(max_ctx_) + ")";
        }
        return false;
    }
    if (tokens.size() == 1) {
        return forward_token(tokens[0], true, err);
    }
    if (!ensure_batch_buffers(err)) return false;

    const uint32_t batch_cap = std::clamp<uint32_t>(safety_.prefill_batch, 1u, kMaxBatch);
    size_t offset = 0;
    while (offset < tokens.size()) {
        const uint32_t bt = static_cast<uint32_t>(
            std::min<size_t>(batch_cap, tokens.size() - offset));
        for (uint32_t i = 0; i < bt; ++i) {
            const int32_t tid = tokens[offset + i];
            if (tid < 0 || static_cast<uint32_t>(tid) >= cfg_.n_vocab) {
                if (err) *err = "Token ID out of range: " + std::to_string(tid);
                return false;
            }
        }
        const bool is_last = (offset + bt == tokens.size());
        if (!prefill_chunk(tokens.data() + offset, bt, is_last, err)) return false;
        offset += bt;

        // Cooperative display-driver pacing between prefill chunks so the desktop compositor never starves.
        if (!is_last) {
            if (safety_.yield_ms > 0) {
                if (!cl_.finish(err)) return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(safety_.yield_ms));
            } else if (safety_.flush_per_layer) {
                if (!cl_.flush(err)) return false;
            }
        }
    }
    if (cl_.profiling()) {
        if (!cl_.finish(err)) return false;
    }
    return true;
}

int32_t GpuEngine::forward_token_argmax(int32_t token_id, std::string* err) {
    if (!forward_token(token_id, true, err)) return -1;
    const uint32_t n_groups = 128u;
    const uint32_t lsz = 256u;
    cl_.set_arg(k_argmax1_, 0, d_logits_);
    cl_.set_arg(k_argmax1_, 1, d_argmax_val_);
    cl_.set_arg(k_argmax1_, 2, d_argmax_idx_);
    cl_.set_arg(k_argmax1_, 3, cfg_.n_vocab);
    if (!cl_.launch(k_argmax1_, n_groups * lsz, lsz, "argmax1",
                    static_cast<double>(cfg_.n_vocab) * 4.0, err)) return -1;

    cl_.set_arg(k_argmax2_, 0, d_argmax_val_);
    cl_.set_arg(k_argmax2_, 1, d_argmax_idx_);
    cl_.set_arg(k_argmax2_, 2, d_argmax_out_);
    cl_.set_arg(k_argmax2_, 3, n_groups);
    if (!cl_.launch(k_argmax2_, lsz, lsz, "argmax2", 2048.0, err)) return -1;

    int32_t best = -1;
    if (!cl_.read_buffer(d_argmax_out_, 0, sizeof(best), &best, true, err)) return -1;
    if (cl_.profiling()) cl_.finish(err);
    return best;
}

const float* GpuEngine::get_logits() {
    if (!logits_valid_) return nullptr;
    if (!logits_synced_) {
        if (!cl_.read_buffer(d_logits_, 0, static_cast<size_t>(cfg_.n_vocab) * sizeof(float),
                             logits_host_.data(), true)) {
            return nullptr;
        }
        if (cl_.profiling()) cl_.finish();
        logits_synced_ = true;
    }
    return logits_host_.data();
}

EngineStats GpuEngine::stats() const {
    EngineStats s;
    s.backend_name = "opencl-polaris-v2";
    s.device_name = cl_.device_info().name + " (" + cl_.device_info().platform_name + ")";
    s.weight_bytes = weight_bytes_;
    s.state_bytes = state_bytes_;
    s.kv_bytes = kv_bytes_;
    s.vram_used_bytes = cl_.allocated_bytes();
    s.vram_total_bytes = cl_.device_info().global_mem_bytes;
    s.vram_reserve_bytes = static_cast<uint64_t>(safety_.vram_reserve_mb) * 1024ull * 1024ull;
    s.display_safe = safety_.display_safe;
    s.max_ctx = max_ctx_;
    s.pos = pos_;
    for (const auto& kv : cl_.profiles()) {
        KernelProfile p;
        p.name = kv.first;
        p.calls = kv.second.calls;
        p.total_ms = kv.second.total_ms;
        p.max_ms = kv.second.max_ms;
        p.bytes_moved = kv.second.bytes_moved;
        s.profiles.push_back(std::move(p));
    }
    std::sort(s.profiles.begin(), s.profiles.end(),
              [](const KernelProfile& a, const KernelProfile& b) { return a.total_ms > b.total_ms; });
    return s;
}

} // namespace mp
