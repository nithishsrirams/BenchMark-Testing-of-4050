#include "profiling/matxtract_tuning.h"
#include <cstdio>
#include <cuda_runtime.h>

__global__ void hot_kernel_fp16(const float *a, const float *b, float *c,
                                int n) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n)
    c[tid] = a[tid] + b[tid];
}

__global__ void hot_kernel_fused(const float *a, const float *b, float *c,
                                 int n) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n) {
    float x = a[tid];
    float y = b[tid];
    // Example: fused operation placeholder
    c[tid] = (x + y) * 0.5f;
  }
}

template <int BLOCK_H>
void launch_hot(const float *d_a, const float *d_b, float *d_c, int n) {
  int block = BLOCK_H;
  int grid = (n + block - 1) / block;

#if MATXTRACT_ENABLE_KERNEL_FUSION
  hot_kernel_fused<<<grid, block>>>(d_a, d_b, d_c, n);
#else
  hot_kernel_fp16<<<grid, block>>>(d_a, d_b, d_c, n);
#endif
}

void run_hot_phase(const float *d_a, const float *d_b, float *d_c, int n) {
#if MATXTRACT_PRECISION_PATH_FP8
  printf("Using FP8 path\n");
#elif MATXTRACT_PRECISION_PATH_FP4
  printf("Using FP4 path\n");
#else
  printf("Using FP16 path\n");
#endif

#if MATXTRACT_SHARED_MEM_LAYOUT_RELAYOUT_V2
  printf("Using shared-memory relayout v2\n");
#else
  printf("Using default shared-memory layout\n");
#endif

  if constexpr (MATXTRACT_TC_BLOCK_HEIGHT == 128) {
    launch_hot<128>(d_a, d_b, d_c, n);
  } else if constexpr (MATXTRACT_TC_BLOCK_HEIGHT == 256) {
    launch_hot<256>(d_a, d_b, d_c, n);
  } else {
    launch_hot<64>(d_a, d_b, d_c, n);
  }

  cudaDeviceSynchronize();
}