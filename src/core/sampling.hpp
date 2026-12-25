#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace mp {

struct SamplerParams {
    float temperature = 0.0f; // 0 = greedy
    float top_p = 1.0f;
    int32_t top_k = 0;
    float repeat_penalty = 1.0f;
    uint32_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(const SamplerParams& p = {}) : params_(p), rng_(p.seed) {}

    int32_t sample(const float* logits, uint32_t n_vocab, const std::vector<int32_t>& recent = {}) {
        if (params_.temperature <= 1e-6f && params_.repeat_penalty <= 1.0001f) {
            uint32_t best = 0;
            float best_v = logits[0];
            for (uint32_t i = 1; i < n_vocab; ++i) {
                if (logits[i] > best_v) {
                    best_v = logits[i];
                    best = i;
                }
            }
            return static_cast<int32_t>(best);
        }

        std::vector<float> buf(logits, logits + n_vocab);
        if (params_.repeat_penalty > 1.0001f) {
            for (int32_t tok : recent) {
                if (tok >= 0 && static_cast<uint32_t>(tok) < n_vocab) {
                    float& v = buf[tok];
                    v = (v > 0.0f) ? (v / params_.repeat_penalty) : (v * params_.repeat_penalty);
                }
            }
        }

        if (params_.temperature <= 1e-6f) {
            return static_cast<int32_t>(std::max_element(buf.begin(), buf.end()) - buf.begin());
        }

        const float inv_t = 1.0f / params_.temperature;
        std::vector<std::pair<float, int32_t>> cands;
        cands.reserve(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            cands.emplace_back(buf[i] * inv_t, static_cast<int32_t>(i));
        }

        uint32_t k = (params_.top_k > 0 && static_cast<uint32_t>(params_.top_k) < n_vocab)
                     ? static_cast<uint32_t>(params_.top_k)
                     : std::min<uint32_t>(n_vocab, 256);
        std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize(k);

        float max_v = cands[0].first;
        float sum = 0.0f;
        for (auto& c : cands) {
            c.first = std::exp(c.first - max_v);
            sum += c.first;
        }
        for (auto& c : cands) c.first /= sum;

        if (params_.top_p < 0.9999f) {
            float cum = 0.0f;
            size_t cut = cands.size();
            for (size_t i = 0; i < cands.size(); ++i) {
                cum += cands[i].first;
                if (cum >= params_.top_p) { cut = i + 1; break; }
            }
            cands.resize(cut);
            float nsum = 0.0f;
            for (auto& c : cands) nsum += c.first;
            for (auto& c : cands) c.first /= nsum;
        }

        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng_);
        float acc = 0.0f;
        for (const auto& c : cands) {
            acc += c.first;
            if (r <= acc) return c.second;
        }
        return cands.back().second;
    }

private:
    SamplerParams params_;
    std::mt19937 rng_;
};

} // namespace mp
