$ErrorActionPreference = "Stop"
$ProjectRoot = "C:\Users\NITHISH SRIRAM SRINI\MatXtract"
$BuildRoot = Join-Path $ProjectRoot "build-profiles"
New-Item -ItemType Directory -Force -Path $BuildRoot | Out-Null

Write-Host "Configuring baseline_sm89"
$Dir = Join-Path $BuildRoot "baseline_sm89"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
cmake -S $ProjectRoot -B $Dir -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build $Dir

Write-Host "Configuring fused_kernels"
$Dir = Join-Path $BuildRoot "fused_kernels"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
cmake -S $ProjectRoot -B $Dir -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=ON -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build $Dir

Write-Host "Configuring register_limited_64"
$Dir = Join-Path $BuildRoot "register_limited_64"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
cmake -S $ProjectRoot -B $Dir -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_FLAGS=-maxrregcount=64
cmake --build $Dir

Write-Host "Configuring sharedmem_relayout"
$Dir = Join-Path $BuildRoot "sharedmem_relayout"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
cmake -S $ProjectRoot -B $Dir -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=relayout_v2 -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build $Dir

Write-Host "Configuring tc_block_optimized"
$Dir = Join-Path $BuildRoot "tc_block_optimized"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
cmake -S $ProjectRoot -B $Dir -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=128 -DMATXTRACT_PRECISION_PATH=fp16 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build $Dir

Write-Host "Configuring blackwell_fp8"
$Dir = Join-Path $BuildRoot "blackwell_fp8"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
cmake -S $ProjectRoot -B $Dir -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp8 -DCMAKE_CUDA_ARCHITECTURES=100
cmake --build $Dir

Write-Host "Configuring blackwell_fp4"
$Dir = Join-Path $BuildRoot "blackwell_fp4"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
cmake -S $ProjectRoot -B $Dir -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=OFF -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=64 -DMATXTRACT_PRECISION_PATH=fp4 -DCMAKE_CUDA_ARCHITECTURES=100
cmake --build $Dir

Write-Host "Configuring blackwell_fused_fp8_tuned"
$Dir = Join-Path $BuildRoot "blackwell_fused_fp8_tuned"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
cmake -S $ProjectRoot -B $Dir -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATXTRACT_ENABLE_KERNEL_FUSION=ON -DMATXTRACT_SHARED_MEM_LAYOUT=default -DMATXTRACT_TC_BLOCK_HEIGHT=128 -DMATXTRACT_PRECISION_PATH=fp8 -DCMAKE_CUDA_ARCHITECTURES=100
cmake --build $Dir
