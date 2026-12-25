#include "server/http_server.hpp"

#include "core/sampling.hpp"
#include "server/web_ui.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

namespace mp {

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

bool parse_hex4(const std::string& s, size_t pos, uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        char c = s[pos + k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

bool parse_json_string(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= s.size()) return false;
            char e = s[i++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(s, i, cp)) return false;
                    i += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(s, i + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            i += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool skip_json_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    char c = s[i];
    if (c == '"') {
        std::string tmp;
        return parse_json_string(s, i, tmp);
    }
    if (c == '{') {
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == '}') { ++i; return true; }
        while (i < s.size()) {
            std::string k;
            if (!parse_json_string(s, i, k)) return false;
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') return false;
            ++i;
            if (!skip_json_value(s, i)) return false;
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        while (i < s.size()) {
            if (!skip_json_value(s, i)) return false;
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            return false;
        }
        return false;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
    return true;
}

std::string read_json_raw_token(const std::string& s, size_t& i) {
    skip_ws(s, i);
    size_t start = i;
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
    return s.substr(start, i - start);
}

struct ParsedChatReq {
    std::vector<ChatMessage> messages;
    std::string prompt;
    bool stream = false;
    bool think = false;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    int32_t max_tokens = 256;
    std::string model;
};

bool parse_request_json(const std::string& body, ParsedChatReq& req) {
    size_t i = 0;
    skip_ws(body, i);
    if (i >= body.size() || body[i] != '{') return false;
    ++i;
    skip_ws(body, i);
    if (i < body.size() && body[i] == '}') return true;

    while (i < body.size()) {
        std::string key;
        if (!parse_json_string(body, i, key)) return false;
        skip_ws(body, i);
        if (i >= body.size() || body[i] != ':') return false;
        ++i;
        skip_ws(body, i);

        if (key == "model") {
            if (!parse_json_string(body, i, req.model)) return false;
        } else if (key == "prompt") {
            if (!parse_json_string(body, i, req.prompt)) return false;
        } else if (key == "stream") {
            req.stream = (read_json_raw_token(body, i) == "true");
        } else if (key == "think") {
            req.think = (read_json_raw_token(body, i) == "true");
        } else if (key == "temperature") {
            req.temperature = std::strtof(read_json_raw_token(body, i).c_str(), nullptr);
        } else if (key == "top_p") {
            req.top_p = std::strtof(read_json_raw_token(body, i).c_str(), nullptr);
        } else if (key == "top_k") {
            req.top_k = std::atoi(read_json_raw_token(body, i).c_str());
        } else if (key == "max_tokens") {
            req.max_tokens = std::clamp(std::atoi(read_json_raw_token(body, i).c_str()), 1, 4096);
        } else if (key == "messages") {
            if (i >= body.size() || body[i] != '[') return false;
            ++i;
            skip_ws(body, i);
            while (i < body.size() && body[i] != ']') {
                if (body[i] != '{') return false;
                ++i;
                ChatMessage msg;
                skip_ws(body, i);
                while (i < body.size() && body[i] != '}') {
                    std::string mk;
                    if (!parse_json_string(body, i, mk)) return false;
                    skip_ws(body, i);
                    if (i >= body.size() || body[i] != ':') return false;
                    ++i;
                    skip_ws(body, i);
                    if (mk == "role") {
                        if (!parse_json_string(body, i, msg.role)) return false;
                    } else if (mk == "content") {
                        if (i < body.size() && body[i] == '"') {
                            if (!parse_json_string(body, i, msg.content)) return false;
                        } else {
                            if (!skip_json_value(body, i)) return false;
                        }
                    } else {
                        if (!skip_json_value(body, i)) return false;
                    }
                    skip_ws(body, i);
                    if (i < body.size() && body[i] == ',') ++i;
                }
                if (i >= body.size() || body[i] != '}') return false;
                ++i;
                req.messages.push_back(std::move(msg));
                skip_ws(body, i);
                if (i < body.size() && body[i] == ',') ++i;
                skip_ws(body, i);
            }
            if (i >= body.size() || body[i] != ']') return false;
            ++i;
        } else {
            if (!skip_json_value(body, i)) return false;
        }

        skip_ws(body, i);
        if (i < body.size() && body[i] == ',') { ++i; continue; }
        if (i < body.size() && body[i] == '}') return true;
        return false;
    }
    return false;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_http(int fd, int code, const char* status, const char* content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    send_str(fd, hdr);
    if (!body.empty()) send_str(fd, body);
}

void send_sse_headers(int fd) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_str(fd, hdr);
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > 1024 * 1024) return false;
    }

    std::string hdr = buf.substr(0, header_end);
    body = buf.substr(header_end + 4);

    size_t line_end = hdr.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr : hdr.substr(0, line_end);
    std::istringstream rl(req_line);
    if (!(rl >> method >> path)) return false;
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    size_t content_len = 0;
    size_t pos = (line_end == std::string::npos) ? hdr.size() : line_end + 2;
    while (pos < hdr.size()) {
        size_t next = hdr.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdr.substr(pos) : hdr.substr(pos, next - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower(line.substr(0, colon));
            if (k == "content-length") {
                std::string v = line.substr(colon + 1);
                content_len = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
            }
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    if (content_len > 8 * 1024 * 1024) return false;
    while (body.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_len - body.size()), 0);
        if (n <= 0) return false;
        body.append(tmp, static_cast<size_t>(n));
    }
    return true;
}

int64_t unix_now() {
    return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

} // namespace

HttpServer::HttpServer(IEngine& engine, const Tokenizer& tokenizer, ServerConfig cfg)
    : engine_(engine), tok_(tokenizer), cfg_(std::move(cfg)) {}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::stop() {
    stop_.store(true);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

std::string HttpServer::build_metrics_json() const {
    const EngineStats st = engine_.stats();
    constexpr double kMiB = 1024.0 * 1024.0;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{"
        << "\"backend\":\"" << json_escape(st.backend_name) << "\","
        << "\"device\":\"" << json_escape(st.device_name) << "\","
        << "\"model\":\"" << json_escape(cfg_.model_id) << "\","
        << "\"display_safe\":" << (st.display_safe ? "true" : "false") << ","
        << "\"pos\":" << st.pos << ","
        << "\"max_ctx\":" << st.max_ctx << ","
        << "\"weight_mb\":" << (st.weight_bytes / kMiB) << ","
        << "\"kv_mb\":" << (st.kv_bytes / kMiB) << ","
        << "\"state_mb\":" << (st.state_bytes / kMiB) << ","
        << "\"vram_used_mb\":" << (st.vram_used_bytes / kMiB) << ","
        << "\"vram_total_mb\":" << (st.vram_total_bytes / kMiB) << ","
        << "\"vram_reserve_mb\":" << (st.vram_reserve_bytes / kMiB) << ","
        << "\"last_prefill_ms\":" << st.last_prefill_ms << ","
        << "\"last_prefill_tokens\":" << st.last_prefill_tokens << ","
        << "\"last_decode_ms\":" << st.last_decode_ms << ","
        << "\"last_decode_tokens\":" << st.last_decode_tokens << ","
        << "\"prefill_tok_s\":" << st.prefill_tok_s() << ","
        << "\"decode_tok_s\":" << st.decode_tok_s() << ","
        << "\"effective_gbps\":" << st.effective_gbps() << ","
        << "\"roofline_gbps\":87.68,"
        << "\"ollama_baseline_tok_s\":47.2,"
        << "\"profiles\":[";
    auto profs = st.profiles;
    std::sort(profs.begin(), profs.end(), [](const auto& a, const auto& b) {
        return a.total_ms > b.total_ms;
    });
    for (size_t i = 0; i < profs.size(); ++i) {
        if (i) oss << ",";
        oss << "{\"name\":\"" << json_escape(profs[i].name) << "\","
            << "\"calls\":" << profs[i].calls << ","
            << "\"total_ms\":" << profs[i].total_ms << ","
            << "\"avg_us\":" << profs[i].avg_us() << ","
            << "\"max_ms\":" << profs[i].max_ms << ","
            << "\"eff_gbps\":" << profs[i].eff_gbps() << "}";
    }
    oss << "]}";
    return oss.str();
}

void HttpServer::handle_chat_completions(int fd, const std::string& body) {
    ParsedChatReq req;
    if (!parse_request_json(body, req) || req.messages.empty()) {
        send_http(fd, 400, "Bad Request", "application/json",
                  "{\"error\":{\"message\":\"Invalid chat completions request\"}}");
        return;
    }

    std::lock_guard<std::mutex> lock(engine_mu_);
    std::string prompt = tok_.apply_chat_template(req.messages, req.think);
    std::vector<int32_t> ids = tok_.encode(prompt, true);
    if (ids.empty()) {
        send_http(fd, 400, "Bad Request", "application/json",
                  "{\"error\":{\"message\":\"Empty prompt after tokenization\"}}");
        return;
    }
    if (ids.size() >= engine_.max_ctx()) {
        send_http(fd, 400, "Bad Request", "application/json",
                  "{\"error\":{\"message\":\"Prompt exceeds max_ctx\"}}");
        return;
    }

    engine_.reset();
    std::string err;
    if (!engine_.prefill(ids, &err)) {
        send_http(fd, 500, "Internal Server Error", "application/json",
                  "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
        return;
    }

    SamplerParams sp;
    sp.temperature = req.temperature;
    sp.top_p = req.top_p;
    sp.top_k = req.top_k;
    Sampler sampler(sp);
    const bool greedy = (sp.temperature <= 1e-6f && sp.repeat_penalty <= 1.0001f);
    const int64_t created = unix_now();
    const uint32_t max_gen = std::min<uint32_t>(
        static_cast<uint32_t>(req.max_tokens),
        engine_.max_ctx() > engine_.pos() ? (engine_.max_ctx() - engine_.pos()) : 0u);

    std::string full_text;
    std::vector<int32_t> recent;
    uint32_t generated = 0;

    if (req.stream) send_sse_headers(fd);

    int32_t next_tok = sampler.sample(engine_.get_logits(), engine_.config().n_vocab, recent);
    for (uint32_t i = 0; i < max_gen; ++i) {
        if (tok_.is_stop_token(next_tok)) break;
        std::string piece = tok_.decode_token(next_tok);
        full_text += piece;
        recent.push_back(next_tok);
        if (recent.size() > 64) recent.erase(recent.begin());
        ++generated;

        if (req.stream) {
            std::ostringstream ev;
            ev << "data: {\"id\":\"chatcmpl-polaris\",\"object\":\"chat.completion.chunk\","
               << "\"created\":" << created << ",\"model\":\"" << json_escape(cfg_.model_id) << "\","
               << "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(piece) << "\"},"
               << "\"finish_reason\":null}]}\n\n";
            if (!send_str(fd, ev.str())) break;
        }

        if (i + 1 >= max_gen) break;
        if (greedy) {
            next_tok = engine_.forward_token_argmax(next_tok, &err);
            if (next_tok < 0) break;
        } else {
            if (!engine_.forward_token(next_tok, true, &err)) break;
            next_tok = sampler.sample(engine_.get_logits(), engine_.config().n_vocab, recent);
        }
    }

    if (req.stream) {
        std::ostringstream fin;
        fin << "data: {\"id\":\"chatcmpl-polaris\",\"object\":\"chat.completion.chunk\","
            << "\"created\":" << created << ",\"model\":\"" << json_escape(cfg_.model_id) << "\","
            << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
            << "data: [DONE]\n\n";
        send_str(fd, fin.str());
        return;
    }

    std::ostringstream resp;
    resp << "{\"id\":\"chatcmpl-polaris\",\"object\":\"chat.completion\","
         << "\"created\":" << created << ",\"model\":\"" << json_escape(cfg_.model_id) << "\","
         << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
         << json_escape(full_text) << "\"},\"finish_reason\":\"stop\"}],"
         << "\"usage\":{\"prompt_tokens\":" << ids.size()
         << ",\"completion_tokens\":" << generated
         << ",\"total_tokens\":" << (ids.size() + generated) << "}}";
    send_http(fd, 200, "OK", "application/json", resp.str());
}

void HttpServer::handle_completions(int fd, const std::string& body) {
    ParsedChatReq req;
    if (!parse_request_json(body, req) || req.prompt.empty()) {
        send_http(fd, 400, "Bad Request", "application/json",
                  "{\"error\":{\"message\":\"Invalid completions request\"}}");
        return;
    }

    std::lock_guard<std::mutex> lock(engine_mu_);
    std::vector<int32_t> ids = tok_.encode(req.prompt, true);
    if (ids.empty() || ids.size() >= engine_.max_ctx()) {
        send_http(fd, 400, "Bad Request", "application/json",
                  "{\"error\":{\"message\":\"Invalid prompt length\"}}");
        return;
    }

    engine_.reset();
    std::string err;
    if (!engine_.prefill(ids, &err)) {
        send_http(fd, 500, "Internal Server Error", "application/json",
                  "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
        return;
    }

    SamplerParams sp;
    sp.temperature = req.temperature;
    sp.top_p = req.top_p;
    sp.top_k = req.top_k;
    Sampler sampler(sp);
    const bool greedy = (sp.temperature <= 1e-6f && sp.repeat_penalty <= 1.0001f);
    const int64_t created = unix_now();
    const uint32_t max_gen = std::min<uint32_t>(
        static_cast<uint32_t>(req.max_tokens),
        engine_.max_ctx() > engine_.pos() ? (engine_.max_ctx() - engine_.pos()) : 0u);

    std::string full_text;
    std::vector<int32_t> recent;
    uint32_t generated = 0;

    if (req.stream) send_sse_headers(fd);

    int32_t next_tok = sampler.sample(engine_.get_logits(), engine_.config().n_vocab, recent);
    for (uint32_t i = 0; i < max_gen; ++i) {
        if (tok_.is_stop_token(next_tok)) break;
        std::string piece = tok_.decode_token(next_tok);
        full_text += piece;
        recent.push_back(next_tok);
        if (recent.size() > 64) recent.erase(recent.begin());
        ++generated;

        if (req.stream) {
            std::ostringstream ev;
            ev << "data: {\"id\":\"cmpl-polaris\",\"object\":\"text_completion\","
               << "\"created\":" << created << ",\"model\":\"" << json_escape(cfg_.model_id) << "\","
               << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(piece) << "\",\"finish_reason\":null}]}\n\n";
            if (!send_str(fd, ev.str())) break;
        }

        if (i + 1 >= max_gen) break;
        if (greedy) {
            next_tok = engine_.forward_token_argmax(next_tok, &err);
            if (next_tok < 0) break;
        } else {
            if (!engine_.forward_token(next_tok, true, &err)) break;
            next_tok = sampler.sample(engine_.get_logits(), engine_.config().n_vocab, recent);
        }
    }

    if (req.stream) {
        send_str(fd, "data: [DONE]\n\n");
        return;
    }

    std::ostringstream resp;
    resp << "{\"id\":\"cmpl-polaris\",\"object\":\"text_completion\","
         << "\"created\":" << created << ",\"model\":\"" << json_escape(cfg_.model_id) << "\","
         << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(full_text) << "\",\"finish_reason\":\"stop\"}],"
         << "\"usage\":{\"prompt_tokens\":" << ids.size()
         << ",\"completion_tokens\":" << generated
         << ",\"total_tokens\":" << (ids.size() + generated) << "}}";
    send_http(fd, 200, "OK", "application/json", resp.str());
}

void HttpServer::handle_client(int fd) {
    std::string method, path, body;
    if (read_http_request(fd, method, path, body)) {
        if (method == "OPTIONS") {
            std::string hdr =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            send_str(fd, hdr);
        } else if (method == "GET" && (path == "/" || path == "/index.html")) {
            send_http(fd, 200, "OK", "text/html; charset=utf-8", kWebUiHtml);
        } else if (method == "GET" && path == "/health") {
            send_http(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}");
        } else if (method == "GET" && path == "/api/metrics") {
            std::lock_guard<std::mutex> lock(engine_mu_);
            send_http(fd, 200, "OK", "application/json", build_metrics_json());
        } else if (method == "GET" && path == "/v1/models") {
            std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
                               json_escape(cfg_.model_id) +
                               "\",\"object\":\"model\",\"owned_by\":\"minicpm-polaris\"}]}";
            send_http(fd, 200, "OK", "application/json", resp);
        } else if (method == "POST" && path == "/v1/chat/completions") {
            handle_chat_completions(fd, body);
        } else if (method == "POST" && path == "/v1/completions") {
            handle_completions(fd, body);
        } else {
            send_http(fd, 404, "Not Found", "application/json",
                      "{\"error\":{\"message\":\"Not found\"}}");
        }
    }
    ::close(fd);
}

bool HttpServer::run(std::string* err) {
    stop_.store(false);
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        if (err) *err = "socket() failed";
        return false;
    }
    int yes = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (cfg_.host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        if (err) *err = "Invalid host IP: " + cfg_.host;
        return false;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (err) *err = "bind() failed on " + cfg_.host + ":" + std::to_string(cfg_.port);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 16) != 0) {
        if (err) *err = "listen() failed";
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    std::cout << "minicpm-polaris server listening at http://" << cfg_.host << ":" << cfg_.port
              << " (UI: /, API: /v1/chat/completions, /api/metrics)\n" << std::flush;

    while (!stop_.load()) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cfd < 0) {
            if (stop_.load()) break;
            continue;
        }
        std::thread(&HttpServer::handle_client, this, cfd).detach();
    }

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    return true;
}

} // namespace mp
