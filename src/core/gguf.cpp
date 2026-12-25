#include "core/gguf.hpp"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mp {

namespace {

class BufReader {
public:
    BufReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    size_t pos() const { return pos_; }

    void skip(size_t n) {
        if (pos_ + n > size_) throw std::runtime_error("GGUF truncated while skipping");
        pos_ += n;
    }

    template <typename T>
    T read() {
        if (pos_ + sizeof(T) > size_) throw std::runtime_error("GGUF truncated while reading scalar");
        T v;
        std::memcpy(&v, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (pos_ + len > size_) throw std::runtime_error("GGUF truncated while reading string");
        std::string s(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return s;
    }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: throw std::runtime_error("Unsupported GGUF scalar type: " + std::to_string(t));
    }
}

void skip_value(BufReader& r, uint32_t t) {
    if (t == 8) {
        uint64_t len = r.read<uint64_t>();
        r.skip(static_cast<size_t>(len));
        return;
    }
    if (t == 9) {
        uint32_t et = r.read<uint32_t>();
        uint64_t cnt = r.read<uint64_t>();
        if (et == 8) {
            for (uint64_t i = 0; i < cnt; ++i) {
                uint64_t len = r.read<uint64_t>();
                r.skip(static_cast<size_t>(len));
            }
        } else if (et == 9) {
            for (uint64_t i = 0; i < cnt; ++i) skip_value(r, et);
        } else {
            r.skip(static_cast<size_t>(cnt) * scalar_size(et));
        }
        return;
    }
    r.skip(scalar_size(t));
}

} // namespace

uint64_t ggml_tensor_bytes(GGMLType type, uint64_t n) {
    switch (type) {
        case GGMLType::F32:  return n * 4;
        case GGMLType::F16:  return n * 2;
        case GGMLType::BF16: return n * 2;
        case GGMLType::Q4_0: return (n / 32) * 18;
        case GGMLType::Q4_1: return (n / 32) * 20;
        case GGMLType::Q8_0: return (n / 32) * 34;
        case GGMLType::Q4_K: return (n / 256) * 144;
        case GGMLType::Q5_K: return (n / 256) * 176;
        case GGMLType::Q6_K: return (n / 256) * 210;
        default:
            throw std::runtime_error("Unsupported GGML type id: " + std::to_string(static_cast<uint32_t>(type)));
    }
}

const char* ggml_type_name(GGMLType type) {
    switch (type) {
        case GGMLType::F32:  return "F32";
        case GGMLType::F16:  return "F16";
        case GGMLType::BF16: return "BF16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q4_1: return "Q4_1";
        case GGMLType::Q8_0: return "Q8_0";
        case GGMLType::Q4_K: return "Q4_K";
        case GGMLType::Q5_K: return "Q5_K";
        case GGMLType::Q6_K: return "Q6_K";
        default: return "UNKNOWN";
    }
}

GGUFFile::~GGUFFile() { close(); }

GGUFFile::GGUFFile(GGUFFile&& o) noexcept {
    *this = std::move(o);
}

GGUFFile& GGUFFile::operator=(GGUFFile&& o) noexcept {
    if (this != &o) {
        close();
        path_ = std::move(o.path_);
        fd_ = o.fd_; o.fd_ = -1;
        mapped_ = o.mapped_; o.mapped_ = nullptr;
        file_size_ = o.file_size_; o.file_size_ = 0;
        version_ = o.version_; o.version_ = 0;
        data_offset_ = o.data_offset_; o.data_offset_ = 0;
        total_tensor_bytes_ = o.total_tensor_bytes_; o.total_tensor_bytes_ = 0;
        meta_ = std::move(o.meta_);
        vocab_tokens_ = std::move(o.vocab_tokens_);
        vocab_token_types_ = std::move(o.vocab_token_types_);
        vocab_merges_ = std::move(o.vocab_merges_);
        tensors_ = std::move(o.tensors_);
        tensor_index_ = std::move(o.tensor_index_);
    }
    return *this;
}

void GGUFFile::close() {
    if (mapped_) {
        munmap(mapped_, file_size_);
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    tensors_.clear();
    tensor_index_.clear();
    meta_.clear();
    vocab_tokens_.clear();
    vocab_token_types_.clear();
    vocab_merges_.clear();
}

bool GGUFFile::open(const std::string& path, std::string* err) {
    close();
    path_ = path;

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (err) *err = "Failed to open GGUF file: " + path;
        return false;
    }

    struct stat st {};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
        if (err) *err = "Invalid GGUF file size: " + path;
        close();
        return false;
    }

    file_size_ = static_cast<size_t>(st.st_size);
    void* ptr = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        if (err) *err = "mmap failed for: " + path;
        close();
        return false;
    }
    mapped_ = static_cast<uint8_t*>(ptr);

    try {
        BufReader r(mapped_, file_size_);
        char magic[4];
        for (int i = 0; i < 4; ++i) magic[i] = static_cast<char>(r.read<uint8_t>());
        if (std::memcmp(magic, "GGUF", 4) != 0) {
            throw std::runtime_error("Bad GGUF magic header");
        }
        version_ = r.read<uint32_t>();
        if (version_ < 2 || version_ > 3) {
            throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version_));
        }
        uint64_t n_tensors = r.read<uint64_t>();
        uint64_t n_kv = r.read<uint64_t>();

        uint64_t alignment = 32;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = r.read_str();
            uint32_t t = r.read<uint32_t>();

            if (key == "tokenizer.ggml.tokens" && t == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                if (et != 8) throw std::runtime_error("Expected string array for tokens");
                vocab_tokens_.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) vocab_tokens_.push_back(r.read_str());
                continue;
            }
            if (key == "tokenizer.ggml.token_type" && t == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                if (et != 5) throw std::runtime_error("Expected int32 array for token_type");
                vocab_token_types_.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) vocab_token_types_.push_back(r.read<int32_t>());
                continue;
            }
            if (key == "tokenizer.ggml.merges" && t == 9) {
                uint32_t et = r.read<uint32_t>();
                uint64_t cnt = r.read<uint64_t>();
                if (et != 8) throw std::runtime_error("Expected string array for merges");
                vocab_merges_.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) vocab_merges_.push_back(r.read_str());
                continue;
            }

            switch (t) {
                case 0: meta_[key] = r.read<uint8_t>(); break;
                case 1: meta_[key] = r.read<int8_t>(); break;
                case 2: meta_[key] = r.read<uint16_t>(); break;
                case 3: meta_[key] = r.read<int16_t>(); break;
                case 4: {
                    uint32_t v = r.read<uint32_t>();
                    if (key == "general.alignment" && v > 0) alignment = v;
                    meta_[key] = v;
                    break;
                }
                case 5: meta_[key] = r.read<int32_t>(); break;
                case 6: meta_[key] = r.read<float>(); break;
                case 7: meta_[key] = static_cast<bool>(r.read<uint8_t>() != 0); break;
                case 8: meta_[key] = r.read_str(); break;
                case 10: meta_[key] = r.read<uint64_t>(); break;
                case 11: meta_[key] = r.read<int64_t>(); break;
                case 12: meta_[key] = r.read<double>(); break;
                case 9: {
                    uint32_t et = r.read<uint32_t>();
                    uint64_t cnt = r.read<uint64_t>();
                    if (cnt <= 64 && (et == 4 || et == 5 || et == 6)) {
                        if (et == 4) {
                            std::vector<uint32_t> arr(static_cast<size_t>(cnt));
                            for (auto& x : arr) x = r.read<uint32_t>();
                            meta_[key] = std::move(arr);
                        } else if (et == 5) {
                            std::vector<int32_t> arr(static_cast<size_t>(cnt));
                            for (auto& x : arr) x = r.read<int32_t>();
                            meta_[key] = std::move(arr);
                        } else {
                            std::vector<float> arr(static_cast<size_t>(cnt));
                            for (auto& x : arr) x = r.read<float>();
                            meta_[key] = std::move(arr);
                        }
                    } else {
                        if (et == 8) {
                            for (uint64_t j = 0; j < cnt; ++j) r.skip(static_cast<size_t>(r.read<uint64_t>()));
                        } else if (et == 9) {
                            for (uint64_t j = 0; j < cnt; ++j) skip_value(r, et);
                        } else {
                            r.skip(static_cast<size_t>(cnt) * scalar_size(et));
                        }
                    }
                    break;
                }
                default:
                    throw std::runtime_error("Unknown GGUF metadata type: " + std::to_string(t));
            }
        }

        tensors_.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GGUFTensorInfo info;
            info.name = r.read_str();
            uint32_t nd = r.read<uint32_t>();
            info.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) info.dims[d] = r.read<uint64_t>();
            info.type = static_cast<GGMLType>(r.read<uint32_t>());
            info.offset = r.read<uint64_t>();
            info.byte_size = ggml_tensor_bytes(info.type, info.nelements());
            tensor_index_[info.name] = tensors_.size();
            tensors_.push_back(std::move(info));
        }

        size_t pos = r.pos();
        data_offset_ = ((pos + alignment - 1) / alignment) * alignment;
        if (data_offset_ > file_size_) {
            throw std::runtime_error("GGUF data offset exceeds file size");
        }
        total_tensor_bytes_ = 0;
        for (auto& t : tensors_) {
            if (data_offset_ + t.offset + t.byte_size > file_size_) {
                throw std::runtime_error("Tensor exceeds GGUF file size: " + t.name);
            }
            t.data = mapped_ + data_offset_ + t.offset;
            total_tensor_bytes_ += t.byte_size;
        }
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        close();
        return false;
    }
    return true;
}

const GGUFTensorInfo* GGUFFile::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

const GGUFTensorInfo& GGUFFile::require_tensor(const std::string& name) const {
    const GGUFTensorInfo* t = find_tensor(name);
    if (!t) throw std::runtime_error("Missing required tensor: " + name);
    return *t;
}

const GGUFMetaValue* GGUFFile::find_meta(const std::string& key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? nullptr : &it->second;
}

std::string GGUFFile::get_string(const std::string& key, const std::string& def) const {
    if (auto* v = find_meta(key)) {
        if (auto* s = std::get_if<std::string>(v)) return *s;
    }
    return def;
}

uint32_t GGUFFile::get_u32(const std::string& key, uint32_t def) const {
    if (auto* v = find_meta(key)) {
        if (auto* x = std::get_if<uint32_t>(v)) return *x;
        if (auto* x = std::get_if<int32_t>(v)) return static_cast<uint32_t>(*x);
        if (auto* x = std::get_if<uint64_t>(v)) return static_cast<uint32_t>(*x);
    }
    return def;
}

int32_t GGUFFile::get_i32(const std::string& key, int32_t def) const {
    if (auto* v = find_meta(key)) {
        if (auto* x = std::get_if<int32_t>(v)) return *x;
        if (auto* x = std::get_if<uint32_t>(v)) return static_cast<int32_t>(*x);
    }
    return def;
}

float GGUFFile::get_f32(const std::string& key, float def) const {
    if (auto* v = find_meta(key)) {
        if (auto* x = std::get_if<float>(v)) return *x;
        if (auto* x = std::get_if<double>(v)) return static_cast<float>(*x);
    }
    return def;
}

ModelConfig GGUFFile::parse_config() const {
    ModelConfig c;
    c.arch = get_string("general.architecture", "qwen35");
    c.name = get_string("general.name", "MiniCPM-V 4.6");
    std::string p = c.arch + ".";

    c.n_layers = get_u32(p + "block_count", 24);
    c.n_ctx_train = get_u32(p + "context_length", 262144);
    c.n_embd = get_u32(p + "embedding_length", 1024);
    c.n_ff = get_u32(p + "feed_forward_length", 3584);
    c.n_heads = get_u32(p + "attention.head_count", 8);
    c.n_kv_heads = get_u32(p + "attention.head_count_kv", 2);
    c.head_dim = get_u32(p + "attention.key_length", 256);
    c.rope_dim = get_u32(p + "rope.dimension_count", 64);
    c.rope_freq_base = get_f32(p + "rope.freq_base", 10000000.0f);
    c.rms_eps = get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    c.full_attn_interval = get_u32(p + "full_attention_interval", 4);

    c.ssm_conv_kernel = get_u32(p + "ssm.conv_kernel", 4);
    c.ssm_state_size = get_u32(p + "ssm.state_size", 128);
    c.ssm_group_count = get_u32(p + "ssm.group_count", 16);
    c.ssm_time_step_rank = get_u32(p + "ssm.time_step_rank", 16);
    c.ssm_inner_size = get_u32(p + "ssm.inner_size", 2048);

    c.n_vocab = vocab_tokens_.empty() ? 248094u : static_cast<uint32_t>(vocab_tokens_.size());
    c.bos_token_id = get_u32("tokenizer.ggml.bos_token_id", 248045);
    c.eos_token_id = get_u32("tokenizer.ggml.eos_token_id", 248046);
    c.pad_token_id = get_u32("tokenizer.ggml.padding_token_id", 248044);

    c.default_temp = get_f32("general.sampling.temp", 0.7f);
    c.default_top_p = get_f32("general.sampling.top_p", 1.0f);
    c.default_top_k = get_i32("general.sampling.top_k", 0);

    c.tied_output = (find_tensor("output.weight") == nullptr);
    return c;
}

} // namespace mp
