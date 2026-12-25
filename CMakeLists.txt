cmake_minimum_required(VERSION 3.16)
project(minicpm_polaris VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(MINICPM_ENABLE_OPENCL "Enable OpenCL C (Polaris/rusticl) GPU backend" ON)
option(MINICPM_BUILD_TESTS "Build unit tests" ON)
option(MINICPM_MARCH_NATIVE "Compile with -march=native" ON)

add_compile_options(-Wall -Wextra -Wpedantic)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-O3)
    if(MINICPM_MARCH_NATIVE)
        add_compile_options(-march=native)
    endif()
endif()

find_package(Threads REQUIRED)

add_library(minicpm_core STATIC
    src/core/gguf.cpp
    src/core/quant.cpp
    src/core/tokenizer.cpp
    src/engine/cpu_engine.cpp
)
target_include_directories(minicpm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(minicpm_core PUBLIC Threads::Threads)

if(MINICPM_ENABLE_OPENCL)
    target_sources(minicpm_core PRIVATE
        src/gpu/cl_runtime.cpp
        src/engine/gpu_engine.cpp
    )
    target_compile_definitions(minicpm_core PUBLIC MINICPM_HAS_OPENCL=1)
    target_link_libraries(minicpm_core PUBLIC ${CMAKE_DL_LIBS})
endif()

# Embed kernel directory default path for convenient dev/bench runs
target_compile_definitions(minicpm_core PUBLIC
    MINICPM_KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/kernels"
)

add_executable(minicpm-polaris
    src/main.cpp
    src/server/http_server.cpp
)
target_link_libraries(minicpm-polaris PRIVATE minicpm_core)

if(MINICPM_BUILD_TESTS)
    enable_testing()
    add_executable(test_gguf_quant tests/test_gguf_quant.cpp)
    target_link_libraries(test_gguf_quant PRIVATE minicpm_core)
    add_test(NAME test_gguf_quant COMMAND test_gguf_quant)

    if(MINICPM_ENABLE_OPENCL)
        add_executable(test_parity tests/test_parity.cpp)
        target_link_libraries(test_parity PRIVATE minicpm_core)
        add_test(NAME test_parity COMMAND test_parity)
    endif()
endif()
