#include "gpu/cl_runtime.hpp"

#include <dlfcn.h>

#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

namespace mp {

namespace {

template <typename Fn>
bool load_sym(void* lib, const char* name, Fn& out, std::string* err) {
    void* p = dlsym(lib, name);
    if (!p) {
        if (err) *err = std::string("Missing OpenCL symbol: ") + name;
        return false;
    }
    std::memcpy(&out, &p, sizeof(out));
    return true;
}

std::string get_platform_str(const CLFunctions& fn, cl_platform_id pid, cl_platform_info info) {
    size_t sz = 0;
    if (fn.GetPlatformInfo(pid, info, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return "";
    std::string s(sz, '\0');
    fn.GetPlatformInfo(pid, info, sz, s.data(), nullptr);
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::string get_device_str(const CLFunctions& fn, cl_device_id did, cl_device_info info) {
    size_t sz = 0;
    if (fn.GetDeviceInfo(did, info, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return "";
    std::string s(sz, '\0');
    fn.GetDeviceInfo(did, info, sz, s.data(), nullptr);
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

} // namespace

CLRuntime::~CLRuntime() {
    shutdown();
}

bool CLRuntime::load_symbols(std::string* err) {
    lib_ = dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_) lib_ = dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_) {
        if (err) *err = std::string("Failed to load libOpenCL.so.1: ") + dlerror();
        return false;
    }
    bool ok = true;
    ok &= load_sym(lib_, "clGetPlatformIDs", fn_.GetPlatformIDs, err);
    ok &= load_sym(lib_, "clGetPlatformInfo", fn_.GetPlatformInfo, err);
    ok &= load_sym(lib_, "clGetDeviceIDs", fn_.GetDeviceIDs, err);
    ok &= load_sym(lib_, "clGetDeviceInfo", fn_.GetDeviceInfo, err);
    ok &= load_sym(lib_, "clCreateContext", fn_.CreateContext, err);
    ok &= load_sym(lib_, "clReleaseContext", fn_.ReleaseContext, err);
    ok &= load_sym(lib_, "clCreateCommandQueue", fn_.CreateCommandQueue, err);
    ok &= load_sym(lib_, "clReleaseCommandQueue", fn_.ReleaseCommandQueue, err);
    ok &= load_sym(lib_, "clFinish", fn_.Finish, err);
    ok &= load_sym(lib_, "clFlush", fn_.Flush, err);
    ok &= load_sym(lib_, "clCreateBuffer", fn_.CreateBuffer, err);
    ok &= load_sym(lib_, "clReleaseMemObject", fn_.ReleaseMemObject, err);
    ok &= load_sym(lib_, "clCreateProgramWithSource", fn_.CreateProgramWithSource, err);
    ok &= load_sym(lib_, "clBuildProgram", fn_.BuildProgram, err);
    ok &= load_sym(lib_, "clGetProgramBuildInfo", fn_.GetProgramBuildInfo, err);
    ok &= load_sym(lib_, "clReleaseProgram", fn_.ReleaseProgram, err);
    ok &= load_sym(lib_, "clCreateKernel", fn_.CreateKernel, err);
    ok &= load_sym(lib_, "clSetKernelArg", fn_.SetKernelArg, err);
    ok &= load_sym(lib_, "clReleaseKernel", fn_.ReleaseKernel, err);
    ok &= load_sym(lib_, "clEnqueueNDRangeKernel", fn_.EnqueueNDRangeKernel, err);
    ok &= load_sym(lib_, "clEnqueueReadBuffer", fn_.EnqueueReadBuffer, err);
    ok &= load_sym(lib_, "clEnqueueWriteBuffer", fn_.EnqueueWriteBuffer, err);
    ok &= load_sym(lib_, "clEnqueueCopyBuffer", fn_.EnqueueCopyBuffer, err);
    ok &= load_sym(lib_, "clEnqueueFillBuffer", fn_.EnqueueFillBuffer, err);
    ok &= load_sym(lib_, "clEnqueueMapBuffer", fn_.EnqueueMapBuffer, err);
    ok &= load_sym(lib_, "clEnqueueUnmapMemObject", fn_.EnqueueUnmapMemObject, err);
    ok &= load_sym(lib_, "clWaitForEvents", fn_.WaitForEvents, err);
    ok &= load_sym(lib_, "clReleaseEvent", fn_.ReleaseEvent, err);
    ok &= load_sym(lib_, "clGetEventProfilingInfo", fn_.GetEventProfilingInfo, err);
    return ok;
}

bool CLRuntime::init(std::string* err, bool prefer_discrete_amd) {
    shutdown();
    if (!load_symbols(err)) return false;

    cl_uint n_plat = 0;
    if (fn_.GetPlatformIDs(0, nullptr, &n_plat) != CL_SUCCESS || n_plat == 0) {
        if (err) *err = "No OpenCL platforms found (check RUSTICL_ENABLE=radeonsi if using Mesa rusticl)";
        return false;
    }
    std::vector<cl_platform_id> plats(n_plat);
    fn_.GetPlatformIDs(n_plat, plats.data(), nullptr);

    int best_score = -1;
    cl_platform_id best_p = nullptr;
    cl_device_id best_d = nullptr;

    for (cl_platform_id p : plats) {
        cl_uint n_dev = 0;
        if (fn_.GetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &n_dev) != CL_SUCCESS || n_dev == 0) {
            if (fn_.GetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &n_dev) != CL_SUCCESS || n_dev == 0) continue;
        }
        std::vector<cl_device_id> devs(n_dev);
        if (fn_.GetDeviceIDs(p, CL_DEVICE_TYPE_GPU, n_dev, devs.data(), nullptr) != CL_SUCCESS) {
            fn_.GetDeviceIDs(p, CL_DEVICE_TYPE_ALL, n_dev, devs.data(), nullptr);
        }
        const std::string pname = get_platform_str(fn_, p, CL_PLATFORM_NAME);
        for (cl_device_id d : devs) {
            cl_device_type dtype = 0;
            fn_.GetDeviceInfo(d, CL_DEVICE_TYPE, sizeof(dtype), &dtype, nullptr);
            const std::string dname = get_device_str(fn_, d, CL_DEVICE_NAME);
            const std::string dvendor = get_device_str(fn_, d, CL_DEVICE_VENDOR);
            int score = 0;
            if (dtype & CL_DEVICE_TYPE_GPU) score += 100;
            if (prefer_discrete_amd && (dvendor.find("AMD") != std::string::npos ||
                                        dname.find("RX 550") != std::string::npos ||
                                        dname.find("POLARIS") != std::string::npos ||
                                        pname.find("rusticl") != std::string::npos)) {
                score += 50;
            }
            if (score > best_score) {
                best_score = score;
                best_p = p;
                best_d = d;
            }
        }
    }

    if (!best_d) {
        if (err) *err = "No OpenCL compute devices available";
        return false;
    }

    platform_ = best_p;
    device_ = best_d;

    info_.platform_name = get_platform_str(fn_, platform_, CL_PLATFORM_NAME);
    info_.platform_version = get_platform_str(fn_, platform_, CL_PLATFORM_VERSION);
    info_.name = get_device_str(fn_, device_, CL_DEVICE_NAME);
    info_.vendor = get_device_str(fn_, device_, CL_DEVICE_VENDOR);
    info_.version = get_device_str(fn_, device_, CL_DEVICE_VERSION);
    info_.extensions = get_device_str(fn_, device_, CL_DEVICE_EXTENSIONS);

    fn_.GetDeviceInfo(device_, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(info_.compute_units), &info_.compute_units, nullptr);
    fn_.GetDeviceInfo(device_, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(info_.max_wg_size), &info_.max_wg_size, nullptr);
    fn_.GetDeviceInfo(device_, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(info_.max_clock_mhz), &info_.max_clock_mhz, nullptr);
    fn_.GetDeviceInfo(device_, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(info_.global_mem_bytes), &info_.global_mem_bytes, nullptr);
    fn_.GetDeviceInfo(device_, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(info_.max_alloc_bytes), &info_.max_alloc_bytes, nullptr);
    fn_.GetDeviceInfo(device_, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(info_.local_mem_bytes), &info_.local_mem_bytes, nullptr);

    info_.has_subgroup_shuffle = info_.extensions.find("cl_khr_subgroup_shuffle") != std::string::npos;
    info_.has_fp16 = info_.extensions.find("cl_khr_fp16") != std::string::npos;
    info_.has_int_dot = info_.extensions.find("cl_khr_integer_dot_product") != std::string::npos;

    cl_int status = CL_SUCCESS;
    ctx_ = fn_.CreateContext(nullptr, 1, &device_, nullptr, nullptr, &status);
    if (!ctx_ || status != CL_SUCCESS) {
        if (err) *err = "clCreateContext failed with status " + std::to_string(status);
        return false;
    }

    // Default queue has NO CL_QUEUE_PROFILING_ENABLE (avoids ~0.19 ms/launch driver overhead on rusticl).
    default_queue_ = fn_.CreateCommandQueue(ctx_, device_, 0, &status);
    if (!default_queue_ || status != CL_SUCCESS) {
        if (err) *err = "clCreateCommandQueue failed with status " + std::to_string(status);
        return false;
    }
    queue_ = default_queue_;
    return true;
}

void CLRuntime::set_profiling(bool enabled) {
    if (enabled == profiling_) return;
    if (profiling_) {
        drain_pending_events();
    } else if (queue_) {
        fn_.Finish(queue_);
    }
    if (enabled) {
        if (!prof_queue_ && ctx_ && device_) {
            cl_int status = CL_SUCCESS;
            prof_queue_ = fn_.CreateCommandQueue(ctx_, device_, CL_QUEUE_PROFILING_ENABLE, &status);
            if (status != CL_SUCCESS) prof_queue_ = nullptr;
        }
        if (prof_queue_) {
            queue_ = prof_queue_;
            profiling_ = true;
        } else {
            profiling_ = false;
        }
    } else {
        queue_ = default_queue_;
        profiling_ = false;
    }
}

void CLRuntime::shutdown() {
    drain_pending_events();
    queue_ = nullptr;
    if (prof_queue_) { fn_.ReleaseCommandQueue(prof_queue_); prof_queue_ = nullptr; }
    if (default_queue_) { fn_.ReleaseCommandQueue(default_queue_); default_queue_ = nullptr; }
    if (ctx_) { fn_.ReleaseContext(ctx_); ctx_ = nullptr; }
    profiling_ = false;
    buf_sizes_.clear();
    allocated_bytes_ = 0;
    if (lib_) { dlclose(lib_); lib_ = nullptr; }
}

cl_mem CLRuntime::alloc_buffer(size_t bytes, cl_mem_flags flags, const void* host_ptr, std::string* err) {
    if (bytes == 0) bytes = 4;
    cl_int status = CL_SUCCESS;
    cl_mem buf = fn_.CreateBuffer(ctx_, flags, bytes, const_cast<void*>(host_ptr), &status);
    if (!buf || status != CL_SUCCESS) {
        if (err) *err = "clCreateBuffer(" + std::to_string(bytes) + ") failed: " + std::to_string(status);
        return nullptr;
    }
    buf_sizes_[buf] = bytes;
    allocated_bytes_ += bytes;
    return buf;
}

void CLRuntime::free_buffer(cl_mem buf) {
    if (!buf) return;
    auto it = buf_sizes_.find(buf);
    if (it != buf_sizes_.end()) {
        allocated_bytes_ -= it->second;
        buf_sizes_.erase(it);
    }
    fn_.ReleaseMemObject(buf);
}

bool CLRuntime::write_buffer(cl_mem buf, size_t offset, size_t bytes, const void* src, bool blocking, std::string* err) {
    cl_int st = fn_.EnqueueWriteBuffer(queue_, buf, blocking ? CL_TRUE : CL_FALSE, offset, bytes, src, 0, nullptr, nullptr);
    if (st != CL_SUCCESS) {
        if (err) *err = "clEnqueueWriteBuffer failed: " + std::to_string(st);
        return false;
    }
    return true;
}

bool CLRuntime::read_buffer(cl_mem buf, size_t offset, size_t bytes, void* dst, bool blocking, std::string* err) {
    cl_int st = fn_.EnqueueReadBuffer(queue_, buf, blocking ? CL_TRUE : CL_FALSE, offset, bytes, dst, 0, nullptr, nullptr);
    if (st != CL_SUCCESS) {
        if (err) *err = "clEnqueueReadBuffer failed: " + std::to_string(st);
        return false;
    }
    return true;
}

bool CLRuntime::zero_buffer(cl_mem buf, size_t offset, size_t bytes, std::string* err) {
    uint32_t zero = 0;
    cl_int st = fn_.EnqueueFillBuffer(queue_, buf, &zero, sizeof(zero), offset, bytes, 0, nullptr, nullptr);
    if (st != CL_SUCCESS) {
        if (err) *err = "clEnqueueFillBuffer failed: " + std::to_string(st);
        return false;
    }
    return true;
}

cl_program CLRuntime::build_program_from_file(const std::string& path, const std::string& build_opts, std::string* err) {
    std::ifstream in(path);
    if (!in) {
        if (err) *err = "Cannot open OpenCL kernel file: " + path;
        return nullptr;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return build_program_from_source(ss.str(), build_opts, err);
}

cl_program CLRuntime::build_program_from_source(const std::string& source, const std::string& build_opts, std::string* err) {
    const char* ptr = source.c_str();
    const size_t len = source.size();
    cl_int st = CL_SUCCESS;
    cl_program prog = fn_.CreateProgramWithSource(ctx_, 1, &ptr, &len, &st);
    if (!prog || st != CL_SUCCESS) {
        if (err) *err = "clCreateProgramWithSource failed: " + std::to_string(st);
        return nullptr;
    }
    st = fn_.BuildProgram(prog, 1, &device_, build_opts.c_str(), nullptr, nullptr);
    if (st != CL_SUCCESS) {
        size_t log_sz = 0;
        fn_.GetProgramBuildInfo(prog, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz, '\0');
        if (log_sz > 0) fn_.GetProgramBuildInfo(prog, device_, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        fn_.ReleaseProgram(prog);
        if (err) *err = "OpenCL build failed (" + std::to_string(st) + "):\n" + log;
        return nullptr;
    }
    return prog;
}

cl_kernel CLRuntime::create_kernel(cl_program prog, const char* name, std::string* err) {
    cl_int st = CL_SUCCESS;
    cl_kernel k = fn_.CreateKernel(prog, name, &st);
    if (!k || st != CL_SUCCESS) {
        if (err) *err = std::string("clCreateKernel(") + name + ") failed: " + std::to_string(st);
        return nullptr;
    }
    return k;
}

void CLRuntime::drain_pending_events() {
    if (pending_events_.empty()) return;
    fn_.Finish(queue_);
    for (auto& pe : pending_events_) {
        cl_ulong t0 = 0, t1 = 0;
        if (fn_.GetEventProfilingInfo(pe.ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr) == CL_SUCCESS &&
            fn_.GetEventProfilingInfo(pe.ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr) == CL_SUCCESS &&
            t1 >= t0) {
            auto& entry = profiles_[pe.tag];
            const double dur_ms = static_cast<double>(t1 - t0) * 1e-6;
            entry.calls += 1;
            entry.total_ms += dur_ms;
            if (dur_ms > entry.max_ms) entry.max_ms = dur_ms;
            entry.bytes_moved += pe.bytes_moved;
        }
        fn_.ReleaseEvent(pe.ev);
    }
    pending_events_.clear();
}

bool CLRuntime::launch(cl_kernel k, size_t global_x, size_t local_x,
                       const char* profile_tag, double bytes_moved, std::string* err) {
    cl_event ev = nullptr;
    const size_t* lptr = (local_x > 0) ? &local_x : nullptr;
    cl_int st = fn_.EnqueueNDRangeKernel(queue_, k, 1, nullptr, &global_x, lptr, 0, nullptr,
                                         (profiling_ && profile_tag) ? &ev : nullptr);
    if (st != CL_SUCCESS) {
        if (err) *err = std::string("clEnqueueNDRangeKernel(") + (profile_tag ? profile_tag : "?") +
                        ") failed: " + std::to_string(st);
        return false;
    }
    if (ev) pending_events_.push_back({ev, profile_tag, bytes_moved});
    return true;
}

bool CLRuntime::launch2d(cl_kernel k, size_t global_x, size_t global_y,
                         size_t local_x, size_t local_y,
                         const char* profile_tag, double bytes_moved, std::string* err) {
    size_t g[2] = {global_x, global_y};
    size_t l[2] = {local_x, local_y};
    cl_event ev = nullptr;
    const size_t* lptr = (local_x > 0 && local_y > 0) ? l : nullptr;
    cl_int st = fn_.EnqueueNDRangeKernel(queue_, k, 2, nullptr, g, lptr, 0, nullptr,
                                         (profiling_ && profile_tag) ? &ev : nullptr);
    if (st != CL_SUCCESS) {
        if (err) *err = std::string("clEnqueueNDRangeKernel2D(") + (profile_tag ? profile_tag : "?") +
                        ") failed: " + std::to_string(st);
        return false;
    }
    if (ev) pending_events_.push_back({ev, profile_tag, bytes_moved});
    return true;
}

bool CLRuntime::copy_buffer(cl_mem src, cl_mem dst, size_t src_offset, size_t dst_offset,
                            size_t bytes, std::string* err) {
    cl_int st = fn_.EnqueueCopyBuffer(queue_, src, dst, src_offset, dst_offset, bytes, 0, nullptr, nullptr);
    if (st != CL_SUCCESS) {
        if (err) *err = "clEnqueueCopyBuffer failed: " + std::to_string(st);
        return false;
    }
    return true;
}

bool CLRuntime::flush(std::string* err) {
    cl_int st = fn_.Flush(queue_);
    if (st != CL_SUCCESS) {
        if (err) *err = "clFlush failed: " + std::to_string(st);
        return false;
    }
    return true;
}

bool CLRuntime::finish(std::string* err) {
    if (profiling_ && !pending_events_.empty()) {
        drain_pending_events();
        return true;
    }
    cl_int st = fn_.Finish(queue_);
    if (st != CL_SUCCESS) {
        if (err) *err = "clFinish failed: " + std::to_string(st);
        return false;
    }
    return true;
}

} // namespace mp
