

#pragma once
#include <nvtx3/nvtx3.hpp>
#include <cstdint>

// Simple macros for clean usage
#define NVTX_CONCAT_IMPL(a, b) a##b
#define NVTX_CONCAT(a, b) NVTX_CONCAT_IMPL(a, b)

#define NVTX_RANGE(name) nvtx3::scoped_range NVTX_CONCAT(nvtx_range_, __LINE__){name};

// Optional color support (helps visually in Nsight Systems)
#define NVTX_RANGE_COLOR(name, argb) \
    nvtx3::scoped_range NVTX_CONCAT(nvtx_range_, __LINE__){ \
        nvtx3::color{argb}, name \
    };

// Color definitions (ARGB format)
constexpr uint32_t NVTX_COLOR_GREEN  = 0xFF00FF00; // Preprocessing
constexpr uint32_t NVTX_COLOR_RED    = 0xFFFF0000; // Hot kernels