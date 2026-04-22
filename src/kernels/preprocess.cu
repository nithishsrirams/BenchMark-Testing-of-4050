#include "profiling/matxtract_tuning.h"
#include <cuda_runtime.h>

__global__ void preprocess_step1(float *x, int n) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n)
    x[tid] *= 2.0f;
}

__global__ void preprocess_step2(float *x, int n) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n)
    x[tid] += 1.0f;
}

void run_preprocessing(float *d_x, int n) {
  int block = 256;
  int grid = (n + block - 1) / block;

#if MATXTRACT_ENABLE_KERNEL_FUSION
  // Placeholder for fused preprocessing kernel
  preprocess_step1<<<grid, block>>>(d_x, n);
#else
  preprocess_step1<<<grid, block>>>(d_x, n);
  preprocess_step2<<<grid, block>>>(d_x, n);
#endif

  cudaDeviceSynchronize();
}