cmake_minimum_required(VERSION 3.24)
project(MatXtract LANGUAGES CXX CUDA)

# RTX 4050 = Ada Lovelace = sm_89
set(CMAKE_CUDA_ARCHITECTURES "89" CACHE STRING "CUDA SM target")

# Compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo --generate-line-info")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 --use_fast_math")
set(CMAKE_CUDA_FLAGS_DEBUG   "-G -g")
set(CMAKE_CXX_FLAGS_RELEASE  "/O2")

# ---- MatXtract tuning options ----
option(MATXTRACT_ENABLE_KERNEL_FUSION "Enable fused hot-path kernels" OFF)
set(MATXTRACT_SHARED_MEM_LAYOUT "default" CACHE STRING "Shared memory layout variant")
set(MATXTRACT_TC_BLOCK_HEIGHT 64 CACHE STRING "Tensor Core block height")
set(MATXTRACT_PRECISION_PATH "fp16" CACHE STRING "Precision path: fp16/fp8/fp4")
set(MATXTRACT_MAXRREGCOUNT 0 CACHE STRING "Optional max register count")

# Find NVTX (ships with CUDA Toolkit on Windows)
find_path(NVTX3_INCLUDE nvtx3/nvtx3.hpp
    PATHS
        "$ENV{CUDA_PATH}/include"
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0/include"
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/include"
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/include"
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.7/include"
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/include"
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.5/include"
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/include"
    REQUIRED)

add_executable(matxtract
    src/main.cu
    src/kernels/extract.cu
    src/kernels/transform.cu
)

target_include_directories(matxtract PRIVATE
    include/
    ${NVTX3_INCLUDE}
)

target_link_libraries(matxtract PRIVATE cudart cublas)

# Compile-time tuning switches used by the CUDA/C++ sources
target_compile_definitions(matxtract PRIVATE
    $<$<BOOL:${MATXTRACT_ENABLE_KERNEL_FUSION}>:MATXTRACT_ENABLE_KERNEL_FUSION=1>
    $<$<NOT:$<BOOL:${MATXTRACT_ENABLE_KERNEL_FUSION}>>:MATXTRACT_ENABLE_KERNEL_FUSION=0>
    MATXTRACT_TC_BLOCK_HEIGHT=${MATXTRACT_TC_BLOCK_HEIGHT}
    MATXTRACT_MAXRREGCOUNT=${MATXTRACT_MAXRREGCOUNT}
)

if(MATXTRACT_SHARED_MEM_LAYOUT STREQUAL "relayout_v2")
    target_compile_definitions(matxtract PRIVATE MATXTRACT_SHARED_MEM_LAYOUT_RELAYOUT_V2=1)
else()
    target_compile_definitions(matxtract PRIVATE MATXTRACT_SHARED_MEM_LAYOUT_DEFAULT=1)
endif()

if(MATXTRACT_PRECISION_PATH STREQUAL "fp8")
    target_compile_definitions(matxtract PRIVATE MATXTRACT_PRECISION_PATH_FP8=1)
elseif(MATXTRACT_PRECISION_PATH STREQUAL "fp4")
    target_compile_definitions(matxtract PRIVATE MATXTRACT_PRECISION_PATH_FP4=1)
else()
    target_compile_definitions(matxtract PRIVATE MATXTRACT_PRECISION_PATH_FP16=1)
endif()

if(MATXTRACT_MAXRREGCOUNT GREATER 0)
    target_compile_options(matxtract PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-maxrregcount=${MATXTRACT_MAXRREGCOUNT}>)
endif()

set_target_properties(matxtract PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    # Keep runtime output inside the active build tree.
    # Example (VS multi-config): build/unprofiled/Release/matxtract.exe
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
