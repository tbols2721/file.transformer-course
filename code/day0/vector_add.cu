#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status, const char *expression) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", expression, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CUDA(call) check((call), #call)

__global__ void vector_add(const float *x, const float *y, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + y[i];
}

int main() {
    constexpr int n = 1000;
    constexpr int block = 256;
    constexpr int grid = (n + block - 1) / block;
    const size_t bytes = n * sizeof(float);
    float x[n], y[n], out[n];
    for (int i = 0; i < n; ++i) { x[i] = float(i); y[i] = 2.0f; }
    float *dx = nullptr, *dy = nullptr, *dout = nullptr;
    CUDA(cudaMalloc(reinterpret_cast<void **>(&dx), bytes));
    CUDA(cudaMalloc(reinterpret_cast<void **>(&dy), bytes));
    CUDA(cudaMalloc(reinterpret_cast<void **>(&dout), bytes));
    CUDA(cudaMemcpy(dx, x, bytes, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(dy, y, bytes, cudaMemcpyHostToDevice));
    vector_add<<<grid, block>>>(dx, dy, dout, n);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaMemcpy(out, dout, bytes, cudaMemcpyDeviceToHost));
    int wrong = 0;
    for (int i = 0; i < n; ++i) if (out[i] != x[i] + y[i]) ++wrong;
    CUDA(cudaFree(dx)); CUDA(cudaFree(dy)); CUDA(cudaFree(dout));
    std::printf("vector_add: n=%d grid=%d block=%d wrong=%d first=%.1f last=%.1f\n",
                n, grid, block, wrong, out[0], out[n-1]);
    return wrong ? 1 : 0;
}
