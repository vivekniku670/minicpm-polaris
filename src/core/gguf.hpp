#pragma once

#include "core/config.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace mp {

struct GGUFTensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // GGUF order: dims[0] is contiguous (ne0 / cols)
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0;        // Relative to tensor data start
    uint64_t byte_size = 0;
    const uint8_t* data = nullptr;

    uint64_t nelements() const {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return n;
    }
    uint64_t cols() const { return dims.empty() ? 0 : dims[0]; }
    uint64_t rows() const { return dims.size() < 2 ? 1 : dims[1]; }
};

using GGUFMetaValue = std::variant<
    uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t,
    float, bool, std::string, uint64_t, int64_t, double,
    std::vector<std::string>, std::vector<int32_t>, std::vector<uint32_t>,
    std::vector<float>
>;

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();

    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;
    GGUFFile(GGUFFile&& other) noexcept;
    GGUFFile& operator=(GGUFFile&& other) noexcept;

    bool open(const std::string& path, std::string* err = nullptr);
    void close();

    bool is_open() const { return mapped_ != nullptr; }
    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    size_t file_size() const { return file_size_; }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t total_tensor_bytes() const { return total_tensor_bytes_; }

    const GGUFTensorInfo* find_tensor(const std::string& name) const;
    const GGUFTensorInfo& require_tensor(const std::string& name) const;
    const std::vector<GGUFTensorInfo>& tensors() const { return tensors_; }

    const GGUFMetaValue* find_meta(const std::string& key) const;
    std::string get_string(const std::string& key, const std::string& def = "") const;
    uint32_t get_u32(const std::string& key, uint32_t def = 0) const;
    int32_t get_i32(const std::string& key, int32_t def = 0) const;
    float get_f32(const std::string& key, float def = 0.0f) const;

    const std::vector<std::string>& vocab_tokens() const { return vocab_tokens_; }
    const std::vector<int32_t>& vocab_token_types() const { return vocab_token_types_; }
    const std::vector<std::string>& vocab_merges() const { return vocab_merges_; }

    ModelConfig parse_config() const;

private:
    std::string path_;
    int fd_ = -1;
    uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    uint32_t version_ = 0;
    uint64_t data_offset_ = 0;
    uint64_t total_tensor_bytes_ = 0;

    std::unordered_map<std::string, GGUFMetaValue> meta_;
    std::vector<std::string> vocab_tokens_;
    std::vector<int32_t> vocab_token_types_;
    std::vector<std::string> vocab_merges_;

    std::vector<GGUFTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

uint64_t ggml_tensor_bytes(GGMLType type, uint64_t nelements);
const char* ggml_type_name(GGMLType type);

} // namespace mp
