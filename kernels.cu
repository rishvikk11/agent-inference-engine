// Stage 3: the GPU math, in CUDA.
//
// Build (needs an NVIDIA GPU machine): nvcc -O2 -arch=sm_75 kernels.cu -o kernels
// Step 1, add two lists on the GPU:    ./kernels

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Most CUDA calls return an error code and carry on. Stop at the first failure instead.
void check(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(error));
    std::exit(1);
}

// The residual connection: x = x + change. __global__ means it runs on the GPU and is started from
// the CPU. Every thread runs this same function once, and works out which number is its own.
__global__ void add_kernel(float* x, const float* change, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // my block x threads per block + my place in it
    if (i < count) x[i] += change[i];  // the last block usually has more threads than numbers left
}

// x and change must be addresses in GPU memory.
void add(float* x, const float* change, int count) {
    const int THREADS = 256;                          // per block
    int blocks = (count + THREADS - 1) / THREADS;     // rounded up, so the last few numbers get a block
    add_kernel<<<blocks, THREADS>>>(x, change, count);
    check(cudaGetLastError(), "add");
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    const int count = 50'000'000;
    const size_t bytes = count * sizeof(float);
    std::vector<float> x(count), change(count, 0.5f), result(count);
    for (int i = 0; i < count; i++) x[i] = i % 1000;

    float *gpu_x, *gpu_change;  // addresses in GPU memory; the CPU can't read them directly
    check(cudaMalloc(&gpu_x, bytes), "cudaMalloc");
    check(cudaMalloc(&gpu_change, bytes), "cudaMalloc");
    check(cudaMemcpy(gpu_change, change.data(), bytes, cudaMemcpyHostToDevice), "copy to GPU");

    const int runs = 5;
    std::vector<double> to_gpu, math, from_gpu, cpu;
    for (int r = 0; r < runs; r++) {
        double start = now_ms();
        check(cudaMemcpy(gpu_x, x.data(), bytes, cudaMemcpyHostToDevice), "copy to GPU");
        check(cudaDeviceSynchronize(), "wait");
        double copied = now_ms();
        add(gpu_x, gpu_change, count);
        check(cudaDeviceSynchronize(), "wait");  // a launch returns at once; wait for the GPU to finish
        double added = now_ms();
        check(cudaMemcpy(result.data(), gpu_x, bytes, cudaMemcpyDeviceToHost), "copy from GPU");
        double done = now_ms();
        to_gpu.push_back(copied - start);
        math.push_back(added - copied);
        from_gpu.push_back(done - added);
    }

    int wrong = 0;
    for (int i = 0; i < count; i++) wrong += result[i] != i % 1000 + 0.5f;

    for (int r = 0; r < runs; r++) {  // the same addition on the CPU, one thread
        result = x;
        double start = now_ms();
        for (int i = 0; i < count; i++) result[i] += change[i];
        cpu.push_back(now_ms() - start);
    }
    for (int i = 0; i < count; i++) wrong += result[i] != i % 1000 + 0.5f;

    cudaDeviceProp gpu;
    check(cudaGetDeviceProperties(&gpu, 0), "cudaGetDeviceProperties");
    std::printf("%s, %d numbers (%.0f MB), median of %d runs\n", gpu.name, count, bytes / 1e6, runs);
    std::printf("wrong answers: %d\n", wrong);
    std::printf("copy to the GPU:   %7.2f ms\n", median(to_gpu));
    std::printf("add on the GPU:    %7.2f ms\n", median(math));
    std::printf("copy back:         %7.2f ms\n", median(from_gpu));
    std::printf("add on the CPU:    %7.2f ms (one thread)\n", median(cpu));

    cudaFree(gpu_x);
    cudaFree(gpu_change);
    return wrong != 0;
}
