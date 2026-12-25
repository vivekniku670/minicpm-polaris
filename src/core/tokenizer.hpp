#pragma once

#include "core/gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mp {

struct ChatMessage {
    std::string role;
    std::string content;
};

class Tokenizer {
public:
    bool load_from_gguf(const GGUFFile& gguf, std::string* err = nullptr);

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;

    // Applies MiniCPM-V 4.6 / Qwen3.5 chat template (think disabled by default for crisp answers).
    std::string apply_chat_template(const std::vector<ChatMessage>& msgs, bool enable_thinking = false) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_piece_.size()); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }

    bool is_stop_token(int32_t id) const {
        return id == eos_id_ || id == im_end_id_ || id == endo_id_;
    }

private:
    std::string bytes_to_unicode_str(const std::string& raw) const;
    std::string unicode_str_to_bytes(const std::string& piece) const;
    void encode_segment_bpe(const std::string& raw, std::vector<int32_t>& out) const;
    std::vector<std::string> pretokenize_qwen35(const std::string& s) const;

    std::vector<std::string> id_to_piece_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    std::string byte_encoder_[256];
    std::unordered_map<std::string, uint8_t> byte_decoder_;

    int32_t bos_id_ = 248045;
    int32_t eos_id_ = 248046;
    int32_t im_start_id_ = -1;
    int32_t im_end_id_ = -1;
    int32_t endo_id_ = -1;
};

} // namespace mp
