#include "core/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <sstream>

namespace mp {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

bool is_ascii_letter(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_digit(unsigned char c)  { return (c >= '0' && c <= '9'); }
bool is_ws_char(unsigned char c)      { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

size_t utf8_char_len(const std::string& s, size_t i) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) return 2;
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) return 3;
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) return 4;
    return 1;
}

bool match_ci_contraction(const std::string& s, size_t i, size_t& len) {
    if (s[i] != '\'') return false;
    auto eq = [&](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == b; };
    if (i + 3 <= s.size() && ((eq(s[i+1],'l') && eq(s[i+2],'l')) ||
                              (eq(s[i+1],'v') && eq(s[i+2],'e')) ||
                              (eq(s[i+1],'r') && eq(s[i+2],'e')))) {
        len = 3; return true;
    }
    if (i + 2 <= s.size() && (eq(s[i+1],'s') || eq(s[i+1],'t') || eq(s[i+1],'m') || eq(s[i+1],'d'))) {
        len = 2; return true;
    }
    return false;
}

} // namespace

bool Tokenizer::load_from_gguf(const GGUFFile& gguf, std::string* err) {
    // Build GPT-2 byte <-> unicode mapping
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        uint32_t cp = printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
        std::string u = codepoint_to_utf8(cp);
        byte_encoder_[b] = u;
        byte_decoder_[u] = static_cast<uint8_t>(b);
    }

    const auto& toks = gguf.vocab_tokens();
    if (toks.empty()) {
        if (err) *err = "GGUF contains no tokenizer.ggml.tokens";
        return false;
    }
    id_to_piece_ = toks;
    token_types_ = gguf.vocab_token_types();
    piece_to_id_.clear();
    piece_to_id_.reserve(toks.size());
    special_tokens_.clear();

    for (size_t i = 0; i < toks.size(); ++i) {
        piece_to_id_[toks[i]] = static_cast<int32_t>(i);
        // token_type 3 = control, 4 = user_defined (special tags like <|im_start|>)
        if (i < token_types_.size() && (token_types_[i] == 3 || token_types_[i] == 4)) {
            if (!toks[i].empty()) special_tokens_.emplace_back(toks[i], static_cast<int32_t>(i));
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    const auto& merges = gguf.vocab_merges();
    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_ranks_[merges[i]] = static_cast<int32_t>(i);
    }

    bos_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.bos_token_id", 248045));
    eos_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.eos_token_id", 248046));

    auto lookup = [&](const std::string& t) -> int32_t {
        auto it = piece_to_id_.find(t);
        return it == piece_to_id_.end() ? -1 : it->second;
    };
    im_start_id_ = lookup("<|im_start|>");
    im_end_id_   = lookup("<|im_end|>");
    endo_id_     = lookup("<|endoftext|>");
    return true;
}

std::string Tokenizer::bytes_to_unicode_str(const std::string& raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char b : raw) out += byte_encoder_[b];
    return out;
}

std::string Tokenizer::unicode_str_to_bytes(const std::string& piece) const {
    std::string out;
    out.reserve(piece.size());
    size_t i = 0;
    while (i < piece.size()) {
        size_t len = utf8_char_len(piece, i);
        std::string ch = piece.substr(i, len);
        auto it = byte_decoder_.find(ch);
        if (it != byte_decoder_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += ch;
        }
        i += len;
    }
    return out;
}

// Fast regex-free approximation of Qwen3.5 GPT-2 pretokenizer:
// contractions | [non-letter/digit/ws]?letters | single digits | [space]?punct+newlines | ws
std::vector<std::string> Tokenizer::pretokenize_qwen35(const std::string& s) const {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        size_t clen = 0;
        if (match_ci_contraction(s, i, clen)) {
            out.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }
        unsigned char c = static_cast<unsigned char>(s[i]);
        // Optional non-digit, non-ws, non-newline prefix + letters (ASCII or UTF-8 multibyte letters)
        if (is_ascii_letter(c) || c >= 0x80) {
            size_t start = i;
            while (i < n) {
                unsigned char cc = static_cast<unsigned char>(s[i]);
                if (is_ascii_letter(cc)) { ++i; continue; }
                if (cc >= 0x80) { i += utf8_char_len(s, i); continue; }
                break;
            }
            out.push_back(s.substr(start, i - start));
            continue;
        }
        if (is_ascii_digit(c)) {
            // Qwen3.5 splits numbers into single digits
            out.push_back(s.substr(i, 1));
            ++i;
            continue;
        }
        if (c == ' ' && i + 1 < n) {
            unsigned char nx = static_cast<unsigned char>(s[i + 1]);
            if (is_ascii_letter(nx) || nx >= 0x80) {
                size_t start = i++;
                while (i < n) {
                    unsigned char cc = static_cast<unsigned char>(s[i]);
                    if (is_ascii_letter(cc)) { ++i; continue; }
                    if (cc >= 0x80) { i += utf8_char_len(s, i); continue; }
                    break;
                }
                out.push_back(s.substr(start, i - start));
                continue;
            }
            if (!is_ws_char(nx) && !is_ascii_digit(nx)) {
                size_t start = i++;
                while (i < n) {
                    unsigned char cc = static_cast<unsigned char>(s[i]);
                    if (is_ws_char(cc) || is_ascii_letter(cc) || is_ascii_digit(cc) || cc >= 0x80) break;
                    ++i;
                }
                while (i < n && (s[i] == '\r' || s[i] == '\n')) ++i;
                out.push_back(s.substr(start, i - start));
                continue;
            }
        }
        if (c == '\r' || c == '\n') {
            size_t start = i;
            while (i < n && (s[i] == '\r' || s[i] == '\n')) ++i;
            out.push_back(s.substr(start, i - start));
            continue;
        }
        if (is_ws_char(c)) {
            size_t start = i;
            while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
            // Leave trailing single space attached to next word if present
            if (i - start > 1 && i < n && s[i] != '\r' && s[i] != '\n') --i;
            out.push_back(s.substr(start, i - start));
            continue;
        }
        // Punctuation/symbols run
        {
            size_t start = i;
            while (i < n) {
                unsigned char cc = static_cast<unsigned char>(s[i]);
                if (is_ws_char(cc) || is_ascii_letter(cc) || is_ascii_digit(cc) || cc >= 0x80) break;
                ++i;
            }
            while (i < n && (s[i] == '\r' || s[i] == '\n')) ++i;
            out.push_back(s.substr(start, i - start));
        }
    }
    return out;
}

void Tokenizer::encode_segment_bpe(const std::string& raw, std::vector<int32_t>& out) const {
    if (raw.empty()) return;
    std::string u = bytes_to_unicode_str(raw);

    // Split into UTF-8 single symbols
    std::vector<std::string> word;
    size_t pos = 0;
    while (pos < u.size()) {
        size_t len = utf8_char_len(u, pos);
        word.push_back(u.substr(pos, len));
        pos += len;
    }

    while (word.size() > 1) {
        int32_t best_rank = INT_MAX;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            std::string pair;
            pair.reserve(word[i].size() + 1 + word[i + 1].size());
            pair += word[i];
            pair.push_back(' ');
            pair += word[i + 1];
            auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == INT_MAX) break;
        word[best_idx] += word[best_idx + 1];
        word.erase(word.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (const auto& sym : word) {
        auto it = piece_to_id_.find(sym);
        if (it != piece_to_id_.end()) {
            out.push_back(it->second);
        } else {
            // Byte-level fallback
            std::string bytes = unicode_str_to_bytes(sym);
            for (unsigned char b : bytes) {
                auto bit = piece_to_id_.find(byte_encoder_[b]);
                if (bit != piece_to_id_.end()) out.push_back(bit->second);
            }
        }
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> ids;
    size_t i = 0;
    size_t plain_start = 0;

    auto flush_plain = [&](size_t end) {
        if (end <= plain_start) return;
        std::string seg = text.substr(plain_start, end - plain_start);
        for (const auto& piece : pretokenize_qwen35(seg)) {
            encode_segment_bpe(piece, ids);
        }
    };

    while (i < text.size()) {
        if (parse_special && text[i] == '<') {
            bool matched = false;
            for (const auto& [tok, id] : special_tokens_) {
                if (tok.size() <= text.size() - i && text.compare(i, tok.size(), tok) == 0) {
                    flush_plain(i);
                    ids.push_back(id);
                    i += tok.size();
                    plain_start = i;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }
        ++i;
    }
    flush_plain(text.size());
    return ids;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return "";
    if (static_cast<size_t>(id) < token_types_.size() &&
        (token_types_[id] == 3 || token_types_[id] == 4)) {
        return id_to_piece_[id];
    }
    return unicode_str_to_bytes(id_to_piece_[id]);
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& msgs, bool enable_thinking) const {
    std::ostringstream oss;
    for (const auto& m : msgs) {
        oss << "<|im_start|>" << m.role << "\n" << m.content << "<|im_end|>\n";
    }
    oss << "<|im_start|>assistant\n";
    if (enable_thinking) {
        oss << "<think>\n";
    } else {
        oss << "<think>\n\n</think>\n\n";
    }
    return oss.str();
}

} // namespace mp
