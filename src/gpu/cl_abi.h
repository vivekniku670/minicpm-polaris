#pragma once

// Minimal self-contained OpenCL 1.2/3.0 C ABI for zero-header dynamic loading via dlopen("libOpenCL.so.1").
// Matches Khronos OpenCL standard ABI on LP64 / LLP64 platforms.

#include <cstddef>
#include <cstdint>

extern "C" {

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint32_t cl_bool;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef uint32_t cl_platform_info;
typedef uint32_t cl_device_info;
typedef intptr_t cl_context_properties;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_bitfield cl_mem_flags;
typedef uint32_t cl_program_build_info;
typedef uint32_t cl_profiling_info;
typedef cl_bitfield cl_map_flags;

typedef struct _cl_platform_id*   cl_platform_id;
typedef struct _cl_device_id*     cl_device_id;
typedef struct _cl_context*       cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem*           cl_mem;
typedef struct _cl_program*       cl_program;
typedef struct _cl_kernel*        cl_kernel;
typedef struct _cl_event*         cl_event;

enum {
    CL_SUCCESS = 0,
    CL_FALSE = 0,
    CL_TRUE = 1,

    CL_DEVICE_TYPE_DEFAULT     = (1u << 0),
    CL_DEVICE_TYPE_CPU         = (1u << 1),
    CL_DEVICE_TYPE_GPU         = (1u << 2),
    CL_DEVICE_TYPE_ALL         = 0xFFFFFFFFu,

    CL_PLATFORM_VERSION        = 0x0901,
    CL_PLATFORM_NAME           = 0x0902,
    CL_PLATFORM_VENDOR         = 0x0903,

    CL_DEVICE_TYPE             = 0x1000,
    CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002,
    CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004,
    CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C,
    CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010,
    CL_DEVICE_GLOBAL_MEM_SIZE  = 0x101F,
    CL_DEVICE_LOCAL_MEM_SIZE   = 0x1023,
    CL_DEVICE_NAME             = 0x102B,
    CL_DEVICE_VENDOR           = 0x102C,
    CL_DEVICE_VERSION          = 0x102F,
    CL_DEVICE_EXTENSIONS       = 0x1030,

    CL_QUEUE_PROFILING_ENABLE  = (1u << 1),

    CL_MEM_READ_WRITE          = (1u << 0),
    CL_MEM_WRITE_ONLY          = (1u << 1),
    CL_MEM_READ_ONLY           = (1u << 2),
    CL_MEM_COPY_HOST_PTR       = (1u << 5),

    CL_PROGRAM_BUILD_LOG       = 0x1183,

    CL_PROFILING_COMMAND_START = 0x1282,
    CL_PROFILING_COMMAND_END   = 0x1283,

    CL_MAP_READ                = (1u << 0),
    CL_MAP_WRITE               = (1u << 1),
};

struct CLFunctions {
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*GetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void*, size_t*) = nullptr;
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (*GetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*) = nullptr;

    cl_context (*CreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                void (*)(const char*, const void*, size_t, void*), void*, cl_int*) = nullptr;
    cl_int (*ReleaseContext)(cl_context) = nullptr;

    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*) = nullptr;
    cl_int (*ReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (*Finish)(cl_command_queue) = nullptr;
    cl_int (*Flush)(cl_command_queue) = nullptr;

    cl_mem (*CreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (*ReleaseMemObject)(cl_mem) = nullptr;

    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*,
                           void (*)(cl_program, void*), void*) = nullptr;
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*) = nullptr;
    cl_int (*ReleaseProgram)(cl_program) = nullptr;

    cl_kernel (*CreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (*ReleaseKernel)(cl_kernel) = nullptr;

    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*,
                                   const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*,
                                cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*,
                                 cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*EnqueueCopyBuffer)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t,
                                cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*EnqueueFillBuffer)(cl_command_queue, cl_mem, const void*, size_t, size_t, size_t,
                                cl_uint, const cl_event*, cl_event*) = nullptr;
    void*  (*EnqueueMapBuffer)(cl_command_queue, cl_mem, cl_bool, cl_map_flags, size_t, size_t,
                               cl_uint, const cl_event*, cl_event*, cl_int*) = nullptr;
    cl_int (*EnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*,
                                    cl_uint, const cl_event*, cl_event*) = nullptr;

    cl_int (*WaitForEvents)(cl_uint, const cl_event*) = nullptr;
    cl_int (*ReleaseEvent)(cl_event) = nullptr;
    cl_int (*GetEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void*, size_t*) = nullptr;
};

} // extern "C"
