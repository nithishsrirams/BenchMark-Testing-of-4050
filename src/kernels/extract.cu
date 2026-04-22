#include <cuda_runtime.h>

__global__ void extractKernel(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = static_cast<float>(idx & 255) / 255.0f;
    }
}

cudaError_t runExtract(float* dData, int n) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    extractKernel<<<blocks, threads>>>(dData, n);
    return cudaGetLastError();
}

