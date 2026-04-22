#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="C:/Users/NITHISH SRIRAM SRINI/MatXtract"
BUILD_ROOT="$PROJECT_ROOT/build-profiles"
mkdir -p "$BUILD_ROOT"

echo "Configuring baseline_sm89"
mkdir -p "$BUILD_ROOT/baseline_sm89"
cmake -S "$PROJECT_ROOT" -B "$BUILD_ROOT/baseline_sm89" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$BUILD_ROOT/baseline_sm89"

echo "Configuring fused_kernels"
mkdir -p "$BUILD_ROOT/fused_kernels"
cmake -S "$PROJECT_ROOT" -B "$BUILD_ROOT/fused_kernels" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=ON -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$BUILD_ROOT/fused_kernels"

echo "Configuring register_limited_64"
mkdir -p "$BUILD_ROOT/register_limited_64"
cmake -S "$PROJECT_ROOT" -B "$BUILD_ROOT/register_limited_64" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_FLAGS=-maxrregcount=64
cmake --build "$BUILD_ROOT/register_limited_64"

echo "Configuring sharedmem_relayout"
mkdir -p "$BUILD_ROOT/sharedmem_relayout"
cmake -S "$PROJECT_ROOT" -B "$BUILD_ROOT/sharedmem_relayout" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=relayout_v2 -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$BUILD_ROOT/sharedmem_relayout"

echo "Configuring tc_block_optimized"
mkdir -p "$BUILD_ROOT/tc_block_optimized"
cmake -S "$PROJECT_ROOT" -B "$BUILD_ROOT/tc_block_optimized" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=128 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$BUILD_ROOT/tc_block_optimized"

echo "Configuring blackwell_fp8"
mkdir -p "$BUILD_ROOT/blackwell_fp8"
cmake -S "$PROJECT_ROOT" -B "$BUILD_ROOT/blackwell_fp8" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp8 -DCMAKE_CUDA_ARCHITECTURES=100
cmake --build "$BUILD_ROOT/blackwell_fp8"

echo "Configuring blackwell_fp4"
mkdir -p "$BUILD_ROOT/blackwell_fp4"
cmake -S "$PROJECT_ROOT" -B "$BUILD_ROOT/blackwell_fp4" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp4 -DCMAKE_CUDA_ARCHITECTURES=100
cmake --build "$BUILD_ROOT/blackwell_fp4"

echo "Configuring blackwell_fused_fp8_tuned"
mkdir -p "$BUILD_ROOT/blackwell_fused_fp8_tuned"
cmake -S "$PROJECT_ROOT" -B "$BUILD_ROOT/blackwell_fused_fp8_tuned" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=ON -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=128 -DMATXTRACT_PRECISION_PATH=fp8 -DCMAKE_CUDA_ARCHITECTURES=100
cmake --build "$BUILD_ROOT/blackwell_fused_fp8_tuned"
