#pragma once

#include "gpu/cl_abi.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mp {

struct CLDeviceInfo {
    std::string platform_name;
    std::string platform_version;
    std::string name;
    std::string vendor;
    std::string version;
    std::string extensions;
    uint32_t compute_units = 0;
    size_t max_wg_size = 0;
    uint32_t max_clock_mhz = 0;
    uint64_t global_mem_bytes = 0;
    uint64_t max_alloc_bytes = 0;
    uint64_t local_mem_bytes = 0;
    bool has_subgroup_shuffle = false;
    bool has_fp16 = false;
    bool has_int_dot = false;
};

struct CLProfileEntry {
    uint64_t calls = 0;
    double total_ms = 0.0;
    double max_ms = 0.0;
    double bytes_moved = 0.0;
};

class CLRuntime {
public:
    CLRuntime() = default;
    ~CLRuntime();

    CLRuntime(const CLRuntime&) = delete;
    CLRuntime& operator=(const CLRuntime&) = delete;

    bool init(std::string* err = nullptr, bool prefer_discrete_amd = true);
    void shutdown();

    bool is_ready() const { return ctx_ != nullptr && queue_ != nullptr; }
    const CLDeviceInfo& device_info() const { return info_; }
    const CLFunctions& fn() const { return fn_; }
    cl_context context() const { return ctx_; }
    cl_device_id device() const { return device_; }
    cl_command_queue queue() const { return queue_; }

    cl_mem alloc_buffer(size_t bytes, cl_mem_flags flags, const void* host_ptr = nullptr, std::string* err = nullptr);
    void free_buffer(cl_mem buf);

    bool write_buffer(cl_mem buf, size_t offset, size_t bytes, const void* src, bool blocking = true, std::string* err = nullptr);
    bool read_buffer(cl_mem buf, size_t offset, size_t bytes, void* dst, bool blocking = true, std::string* err = nullptr);
    bool copy_buffer(cl_mem src, cl_mem dst, size_t src_offset, size_t dst_offset, size_t bytes, std::string* err = nullptr);
    bool zero_buffer(cl_mem buf, size_t offset, size_t bytes, std::string* err = nullptr);

    cl_program build_program_from_file(const std::string& path, const std::string& build_opts, std::string* err = nullptr);
    cl_program build_program_from_source(const std::string& source, const std::string& build_opts, std::string* err = nullptr);
    cl_kernel create_kernel(cl_program prog, const char* name, std::string* err = nullptr);

    template <typename T>
    bool set_arg(cl_kernel k, cl_uint idx, const T& val) const {
        return fn_.SetKernelArg(k, idx, sizeof(T), &val) == CL_SUCCESS;
    }

    bool set_local_arg(cl_kernel k, cl_uint idx, size_t bytes) const {
        return fn_.SetKernelArg(k, idx, bytes, nullptr) == CL_SUCCESS;
    }

    bool launch(cl_kernel k, size_t global_x, size_t local_x,
                const char* profile_tag = nullptr, double bytes_moved = 0.0,
                std::string* err = nullptr);
    bool launch2d(cl_kernel k, size_t global_x, size_t global_y,
                  size_t local_x, size_t local_y,
                  const char* profile_tag = nullptr, double bytes_moved = 0.0,
                  std::string* err = nullptr);

    bool flush(std::string* err = nullptr);
    bool finish(std::string* err = nullptr);

    void set_profiling(bool enabled);
    bool profiling() const { return profiling_; }
    void reset_profiles() { profiles_.clear(); }
    const std::unordered_map<std::string, CLProfileEntry>& profiles() const { return profiles_; }

    // Allocates/tracks total allocated bytes for VRAM telemetry
    uint64_t allocated_bytes() const { return allocated_bytes_; }

private:
    bool load_symbols(std::string* err);
    void drain_pending_events();

    struct PendingEvent {
        cl_event ev;
        std::string tag;
        double bytes_moved;
    };

    void* lib_ = nullptr;
    CLFunctions fn_;
    cl_platform_id platform_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_command_queue default_queue_ = nullptr;
    cl_command_queue prof_queue_ = nullptr;
    CLDeviceInfo info_;

    bool profiling_ = false;
    std::unordered_map<std::string, CLProfileEntry> profiles_;
    std::vector<PendingEvent> pending_events_;
    std::unordered_map<cl_mem, size_t> buf_sizes_;
    uint64_t allocated_bytes_ = 0;
};

} // namespace mp
