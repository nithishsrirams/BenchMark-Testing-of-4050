#include <cuda_runtime.h>

__global__ void transformKernel(float* data, int n, float gain) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] *= gain;
    }
}

cudaError_t runTransform(float* dData, int n, float gain) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    transformKernel<<<blocks, threads>>>(dData, n, gain);
    return cudaGetLastError();
}

