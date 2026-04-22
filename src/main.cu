#include <cstdio>
#include <cuda_runtime.h>
#include <nvtx3/nvtx3.hpp>

// ----------------------------
// NVTX Colors
// ----------------------------
constexpr uint32_t NVTX_COLOR_GREEN = 0xFF00FF00;
constexpr uint32_t NVTX_COLOR_RED = 0xFFFF0000;

// ----------------------------
// Preprocessing Kernel
// ----------------------------
__global__ void preprocess_kernel(float *x, int n) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n) {
    x[tid] = 1.0f; // simple initialization
  }
}

// ----------------------------
// Hot Kernel (compute-heavy)
// ----------------------------
__global__ void hot_kernel(const float *a, const float *b, float *c, int n) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n) {
    // Simple computation (placeholder for Tensor Core workload)
    c[tid] = a[tid] + b[tid];
  }
}

// ----------------------------
// Preprocessing Phase
// ----------------------------
void run_preprocessing(float *d_x, int n) {
  nvtx3::scoped_range range{nvtx3::color{NVTX_COLOR_GREEN}, "Preprocessing"};

  int block = 256;
  int grid = (n + block - 1) / block;

  preprocess_kernel<<<grid, block>>>(d_x, n);
  cudaDeviceSynchronize();
}

// ----------------------------
// Hot Phase
// ----------------------------
void run_hot_phase(const float *d_a, const float *d_b, float *d_c, int n) {
  nvtx3::scoped_range range{nvtx3::color{NVTX_COLOR_RED},
                            "Hot Tensor Core Kernels"};

  int block = 256;
  int grid = (n + block - 1) / block;

  hot_kernel<<<grid, block>>>(d_a, d_b, d_c, n);
  cudaDeviceSynchronize();
}

// ----------------------------
// Main
// ----------------------------
int main() {
  int n = 1 << 20; // ~1M elements
  size_t bytes = n * sizeof(float);

  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;

  // Allocate GPU memory
  cudaMalloc(&d_a, bytes);
  cudaMalloc(&d_b, bytes);
  cudaMalloc(&d_c, bytes);

  // Run preprocessing (fills d_a)
  run_preprocessing(d_a, n);

  // Copy d_a → d_b (so both inputs exist)
  cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice);

  // Run compute phase
  run_hot_phase(d_a, d_b, d_c, n);

  // Cleanup
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  printf("Done\n");
  return 0;
}