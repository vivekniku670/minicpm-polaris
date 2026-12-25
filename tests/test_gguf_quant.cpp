#include "core/gguf.hpp"
#include "core/quant.hpp"
#include "core/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace mp;

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg) << "\n"; \
        ++failures; \
    } \
} while (0)

static void test_fp16_roundtrip() {
    const float vals[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.14159f, 65504.0f, -0.00012207f, 1e-3f,
        // Regression values just below powers of 2 with odd FP16 exponents (mantissa rounding carry).
        0.00781059f, 0.00195301f, 0.4999f, 0.9999f, 1.9999f, 3.9995f, -1.9999f,
    };
    for (float v : vals) {
        uint16_t h = fp32_to_fp16(v);
        float back = fp16_to_fp32(h);
        float err = std::fabs(back - v);
        CHECK(err <= std::max(1e-4f, std::fabs(v) * 1e-3f),
              "FP16 roundtrip failed for " + std::to_string(v) + " got " + std::to_string(back));
    }
    std::cout << "[PASS] FP16 roundtrip\n";
}

static void test_q4k_dot_matches_dequant() {
    BlockQ4K blk[4];
    std::memset(blk, 0, sizeof(blk));
    for (int b = 0; b < 4; ++b) {
        blk[b].d = fp32_to_fp16(0.125f + 0.03f * b);
        blk[b].dmin = fp32_to_fp16(0.0625f + 0.01f * b);
        for (int i = 0; i < 12; ++i) blk[b].scales[i] = static_cast<uint8_t>((i * 19 + b * 7 + 3) & 0xFF);
        for (int i = 0; i < 128; ++i) blk[b].qs[i] = static_cast<uint8_t>((i * 37 + b * 13 + 5) & 0xFF);
    }
    std::vector<float> x(1024), dq(1024);
    for (int i = 0; i < 1024; ++i) x[i] = std::sin(0.13f * i) * 0.7f;

    dequant_row_q4_k(blk, dq.data(), 1024);
    float ref = 0.0f;
    for (int i = 0; i < 1024; ++i) ref += dq[i] * x[i];
    float fast = vec_dot_q4_k_f32(blk, x.data(), 1024);
    float diff = std::fabs(ref - fast);
    CHECK(diff < 1e-3f, "Q4_K dot mismatch: ref=" + std::to_string(ref) + " fast=" + std::to_string(fast));
    std::cout << "[PASS] Q4_K dequant vs vec_dot (diff=" << diff << ")\n";
}

static void test_q6k_dot_matches_dequant() {
    BlockQ6K blk[4];
    std::memset(blk, 0, sizeof(blk));
    for (int b = 0; b < 4; ++b) {
        blk[b].d = fp32_to_fp16(0.05f + 0.02f * b);
        for (int i = 0; i < 128; ++i) blk[b].ql[i] = static_cast<uint8_t>((i * 29 + b * 11) & 0xFF);
        for (int i = 0; i < 64; ++i) blk[b].qh[i] = static_cast<uint8_t>((i * 53 + b * 17) & 0xFF);
        for (int i = 0; i < 16; ++i) blk[b].scales[i] = static_cast<int8_t>((i * 7 + b * 3) - 24);
    }
    std::vector<float> x(1024), dq(1024);
    for (int i = 0; i < 1024; ++i) x[i] = std::cos(0.19f * i) * 0.6f;

    dequant_row_q6_k(blk, dq.data(), 1024);
    float ref = 0.0f;
    for (int i = 0; i < 1024; ++i) ref += dq[i] * x[i];
    float fast = vec_dot_q6_k_f32(blk, x.data(), 1024);
    float diff = std::fabs(ref - fast);
    CHECK(diff < 1e-3f, "Q6_K dot mismatch: ref=" + std::to_string(ref) + " fast=" + std::to_string(fast));
    std::cout << "[PASS] Q6_K dequant vs vec_dot (diff=" << diff << ")\n";
}

static void test_real_gguf_and_tokenizer(const std::string& path) {
    GGUFFile gguf;
    std::string err;
    if (!gguf.open(path, &err)) {
        std::cout << "[SKIP] Model not present (" << path << "): " << err << "\n";
        return;
    }
    ModelConfig cfg = gguf.parse_config();
    CHECK(gguf.version() == 3, "Expected GGUF v3");
    CHECK(cfg.n_layers == 24, "Expected 24 layers");
    CHECK(cfg.n_embd == 1024, "Expected n_embd=1024");
    CHECK(cfg.n_ff == 3584, "Expected n_ff=3584");
    CHECK(cfg.n_full_attn_layers() == 6, "Expected 6 full attn layers");
    CHECK(cfg.n_ssm_layers() == 18, "Expected 18 SSM layers");
    CHECK(cfg.tied_output, "Expected tied output");

    // Check dequantized rows of token_embd and blk.0.attn_qkv for NaN/Inf
    const auto& emb = gguf.require_tensor("token_embd.weight");
    std::vector<float> row(emb.cols());
    dequant_row(emb.data, emb.type, row.data(), emb.cols());
    bool finite = true;
    float max_abs = 0.0f;
    for (float v : row) {
        if (!std::isfinite(v)) finite = false;
        max_abs = std::max(max_abs, std::fabs(v));
    }
    CHECK(finite && max_abs > 1e-4f && max_abs < 10.0f, "Bad token_embd row 0");

    const auto& qkv = gguf.require_tensor("blk.0.attn_qkv.weight");
    row.resize(qkv.cols());
    dequant_row(qkv.data, qkv.type, row.data(), qkv.cols());
    finite = true;
    max_abs = 0.0f;
    for (float v : row) {
        if (!std::isfinite(v)) finite = false;
        max_abs = std::max(max_abs, std::fabs(v));
    }
    CHECK(finite && max_abs > 1e-4f && max_abs < 10.0f, "Bad blk.0.attn_qkv row 0");

    // Tokenizer round-trip + chat template
    Tokenizer tok;
    CHECK(tok.load_from_gguf(gguf, &err), "Tokenizer load failed: " + err);
    const std::string sample = "Hello, Polaris RX 550! 2+2=4. Café 日本語";
    auto ids = tok.encode(sample, true);
    auto back = tok.decode(ids);
    CHECK(!ids.empty(), "Encoded empty ids");
    CHECK(back == sample, "Tokenizer roundtrip mismatch: got '" + back + "'");

    std::string prompt = tok.apply_chat_template({{"user", "What is 2+2?"}}, false);
    auto pids = tok.encode(prompt, true);
    CHECK(tok.decode(pids) == prompt, "Chat template roundtrip mismatch");
    CHECK(std::find(pids.begin(), pids.end(), tok.im_start_id()) != pids.end(), "Missing <|im_start|> token");
    CHECK(std::find(pids.begin(), pids.end(), tok.im_end_id()) != pids.end(), "Missing <|im_end|> token");

    std::cout << "[PASS] Real GGUF + Tokenizer (" << gguf.tensors().size() << " tensors, "
              << tok.vocab_size() << " vocab, sample=" << ids.size() << " toks, prompt=" << pids.size() << " toks)\n";
}

int main(int argc, char** argv) {
    test_fp16_roundtrip();
    test_q4k_dot_matches_dequant();
    test_q6k_dot_matches_dequant();
    const std::string model = (argc > 1) ? argv[1] : "/home/vivekniku670/minicpm_wsp/minicpm_base_copy.gguf";
    test_real_gguf_and_tokenizer(model);
    if (failures > 0) {
        std::cerr << "FAILED: " << failures << " checks\n";
        return 1;
    }
    std::cout << "ALL TESTS PASSED\n";
    return 0;
}
