#pragma once

#include "core/config.hpp"

#include <cstdint>
#include <cstddef>

namespace mp {

static constexpr uint32_t QK_K = 256;

struct BlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K must be 144 bytes");

struct BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K must be 210 bytes");

float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

void dequant_row_q4_k(const void* src, float* dst, uint64_t k);
void dequant_row_q6_k(const void* src, float* dst, uint64_t k);
void dequant_row(const void* src, GGMLType type, float* dst, uint64_t k);

float vec_dot_q4_k_f32(const BlockQ4K* row, const float* x, uint64_t k);
float vec_dot_q6_k_f32(const BlockQ6K* row, const float* x, uint64_t k);

// y[r] = dot(W[r, :], x[:]), where W is [rows x cols] row-major (GGUF dims=[cols, rows]).
void matvec_cpu(const void* w, GGMLType type, uint64_t cols, uint64_t rows, const float* x, float* y);

} // namespace mp
