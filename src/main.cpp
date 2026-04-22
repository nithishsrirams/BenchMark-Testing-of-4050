#include <cstdio>
#include <cuda_runtime.h>
#include "profiling/nvtx_helpers.h"

// Simple hot kernel (represents Tensor Core workload)
__global__ void hot_kernel(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        // Simple compute (replace later with real Tensor Core ops)
        C[idx] = A[idx] + B[idx];
    }
}

// ----------------------
// Preprocessing Phase
// ----------------------
void preprocessing(float** d_A, float** d_B, float** d_C, int N) {
    NVTX_RANGE_COLOR("Preprocessing", NVTX_COLOR_GREEN);

    size_t size = N * sizeof(float);

    // Allocate host memory
    float* h_A = (float*)malloc(size);
    float* h_B = (float*)malloc(size);

    // Initialize data
    for (int i = 0; i < N; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    // Allocate device memory
    cudaMalloc((void**)d_A, size);
    cudaMalloc((void**)d_B, size);
    cudaMalloc((void**)d_C, size);

    // Copy data to GPU (important part of preprocessing)
    cudaMemcpy(*d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(*d_B, h_B, size, cudaMemcpyHostToDevice);

    // Free host memory
    free(h_A);
    free(h_B);
}

// ----------------------
// Hot Tensor Core Phase
// ----------------------
void hot_phase(float* d_A, float* d_B, float* d_C, int N) {
    NVTX_RANGE_COLOR("Hot Tensor Core Kernels", NVTX_COLOR_RED);

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    // Launch kernel
    hot_kernel<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);

    // Wait for GPU to finish
    cudaDeviceSynchronize();
}

// ----------------------
// Main
// ----------------------
int main() {
    int N = 1 << 20; // ~1 million elements

    float *d_A, *d_B, *d_C;

    // Run preprocessing
    preprocessing(&d_A, &d_B, &d_C, N);

    // Run hot kernel phase
    hot_phase(d_A, d_B, d_C, N);

    // Cleanup
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    printf("[CPU] Execution complete\n");
    return 0;
}