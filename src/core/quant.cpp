#include "core/quant.hpp"

#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace mp {

float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x1000u;
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

void dequant_row_q4_k(const void* src, float* dst, uint64_t k) {
    const auto* blocks = static_cast<const BlockQ4K*>(src);
    const uint64_t nb = k / QK_K;
    for (uint64_t b = 0; b < nb; ++b) {
        const BlockQ4K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const float min_v = fp16_to_fp32(blk.dmin);
        const uint8_t* q = blk.qs;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blk.scales, sc1, m1);
            get_scale_min_k4(is + 1, blk.scales, sc2, m2);
            const float d1 = d * sc1, dm1 = min_v * m1;
            const float d2 = d * sc2, dm2 = min_v * m2;
            for (int l = 0; l < 32; ++l) dst[l]      = d1 * static_cast<float>(q[l] & 0x0F) - dm1;
            for (int l = 0; l < 32; ++l) dst[l + 32] = d2 * static_cast<float>(q[l] >> 4)   - dm2;
            q += 32;
            dst += 64;
            is += 2;
        }
    }
}

void dequant_row_q6_k(const void* src, float* dst, uint64_t k) {
    const auto* blocks = static_cast<const BlockQ6K*>(src);
    const uint64_t nb = k / QK_K;
    for (uint64_t b = 0; b < nb; ++b) {
        const BlockQ6K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l + 0]  & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l + 0]  >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                dst[l + 0]  = d * sc[is + 0] * q1;
                dst[l + 32] = d * sc[is + 2] * q2;
                dst[l + 64] = d * sc[is + 4] * q3;
                dst[l + 96] = d * sc[is + 6] * q4;
            }
            dst += 128;
            ql  += 64;
            qh  += 32;
            sc  += 8;
        }
    }
}

void dequant_row(const void* src, GGMLType type, float* dst, uint64_t k) {
    if (type == GGMLType::F32) {
        std::memcpy(dst, src, k * sizeof(float));
    } else if (type == GGMLType::F16) {
        const auto* h = static_cast<const uint16_t*>(src);
        for (uint64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32(h[i]);
    } else if (type == GGMLType::Q4_K) {
        dequant_row_q4_k(src, dst, k);
    } else if (type == GGMLType::Q6_K) {
        dequant_row_q6_k(src, dst, k);
    } else {
        throw std::runtime_error("Unsupported CPU dequant type");
    }
}

float vec_dot_q4_k_f32(const BlockQ4K* row, const float* x, uint64_t k) {
    const uint64_t nb = k / QK_K;
    float sum = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        const BlockQ4K& blk = row[b];
        const float d = fp16_to_fp32(blk.d);
        const float min_v = fp16_to_fp32(blk.dmin);
        const uint8_t* q = blk.qs;
        const float* xp = x + b * QK_K;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blk.scales, sc1, m1);
            get_scale_min_k4(is + 1, blk.scales, sc2, m2);
            const float d1 = d * sc1, dm1 = min_v * m1;
            const float d2 = d * sc2, dm2 = min_v * m2;
            float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float x1 = xp[l];
                const float x2 = xp[l + 32];
                const uint8_t byte = q[l];
                s1 += static_cast<float>(byte & 0x0F) * x1;
                sx1 += x1;
                s2 += static_cast<float>(byte >> 4) * x2;
                sx2 += x2;
            }
            sum += d1 * s1 - dm1 * sx1 + d2 * s2 - dm2 * sx2;
            q += 32;
            xp += 64;
            is += 2;
        }
    }
    return sum;
}

float vec_dot_q6_k_f32(const BlockQ6K* row, const float* x, uint64_t k) {
    const uint64_t nb = k / QK_K;
    float sum = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        const BlockQ6K& blk = row[b];
        const float d = fp16_to_fp32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        const float* xp = x + b * QK_K;
        float bsum = 0.0f;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l + 0]  & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l + 0]  >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                bsum += sc[is + 0] * (q1 * xp[l + 0])
                      + sc[is + 2] * (q2 * xp[l + 32])
                      + sc[is + 4] * (q3 * xp[l + 64])
                      + sc[is + 6] * (q4 * xp[l + 96]);
            }
            xp += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += d * bsum;
    }
    return sum;
}

void matvec_cpu(const void* w, GGMLType type, uint64_t cols, uint64_t rows, const float* x, float* y) {
    const uint64_t n_threads = rows >= 512 ? std::min<uint64_t>(8, std::max(1u, std::thread::hardware_concurrency())) : 1;
    const auto* raw = static_cast<const uint8_t*>(w);
    const uint64_t row_bytes = (type == GGMLType::F32)  ? cols * 4
                             : (type == GGMLType::Q4_K) ? (cols / QK_K) * sizeof(BlockQ4K)
                             : (type == GGMLType::Q6_K) ? (cols / QK_K) * sizeof(BlockQ6K)
                             : 0;
    if (row_bytes == 0) throw std::runtime_error("Unsupported matvec_cpu type");

    auto worker = [&](uint64_t r0, uint64_t r1) {
        for (uint64_t r = r0; r < r1; ++r) {
            const uint8_t* rp = raw + r * row_bytes;
            if (type == GGMLType::Q4_K) {
                y[r] = vec_dot_q4_k_f32(reinterpret_cast<const BlockQ4K*>(rp), x, cols);
            } else if (type == GGMLType::Q6_K) {
                y[r] = vec_dot_q6_k_f32(reinterpret_cast<const BlockQ6K*>(rp), x, cols);
            } else {
                const float* fp = reinterpret_cast<const float*>(rp);
                float s = 0.0f;
                for (uint64_t c = 0; c < cols; ++c) s += fp[c] * x[c];
                y[r] = s;
            }
        }
    };

    if (n_threads <= 1) {
        worker(0, rows);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(static_cast<size_t>(n_threads));
    const uint64_t chunk = (rows + n_threads - 1) / n_threads;
    for (uint64_t t = 0; t < n_threads; ++t) {
        uint64_t r0 = t * chunk;
        uint64_t r1 = std::min(rows, r0 + chunk);
        if (r0 < r1) ts.emplace_back(worker, r0, r1);
    }
    for (auto& th : ts) th.join();
}

} // namespace mp
