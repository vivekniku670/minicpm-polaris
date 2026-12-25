#pragma once

#include "core/tokenizer.hpp"
#include "engine/engine.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace mp {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string model_id = "minicpm-v-4.6";
};

class HttpServer {
public:
    HttpServer(IEngine& engine, const Tokenizer& tokenizer, ServerConfig cfg = {});
    ~HttpServer();

    bool run(std::string* err = nullptr);
    void stop();

private:
    void handle_client(int client_fd);
    void handle_chat_completions(int fd, const std::string& body);
    void handle_completions(int fd, const std::string& body);
    std::string build_metrics_json() const;

    IEngine& engine_;
    const Tokenizer& tok_;
    ServerConfig cfg_;
    std::mutex engine_mu_;
    std::atomic<bool> stop_{false};
    int listen_fd_ = -1;
};

} // namespace mp
