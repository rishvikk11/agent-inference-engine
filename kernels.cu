// Stage 3: the GPU math, in CUDA. engine.cpp calls these functions.
//
// Build (needs an NVIDIA GPU machine): nvcc -O2 -arch=sm_75 -DGPU engine.cpp kernels.cu -o engine

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>

// Most CUDA calls return an error code and carry on. Stop at the first failure instead.
void check(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(error));
    std::exit(1);
}

// ---- Memory. A float* from gpu_alloc is an address in GPU memory; the CPU can't read it directly.

float* gpu_alloc(size_t count) {
    float* address;
    check(cudaMalloc(&address, count * sizeof(float)), "gpu_alloc");
    return address;
}

void gpu_free(float* address) { check(cudaFree(address), "gpu_free"); }

void gpu_upload(float* gpu, const float* cpu, size_t count) {
    check(cudaMemcpy(gpu, cpu, count * sizeof(float), cudaMemcpyHostToDevice), "gpu_upload");
}

void gpu_download(float* cpu, const float* gpu, size_t count) {
    check(cudaMemcpy(cpu, gpu, count * sizeof(float), cudaMemcpyDeviceToHost), "gpu_download");
}

// A kernel launch returns at once. This waits until the GPU has finished.
void gpu_wait() { check(cudaDeviceSynchronize(), "gpu_wait"); }

std::string gpu_name() {
    cudaDeviceProp gpu;
    check(cudaGetDeviceProperties(&gpu, 0), "gpu_name");
    return gpu.name;
}

// ---- Kernels. __global__ means the function runs on the GPU. Every thread runs it once and works
// out which piece of the job is its own: my block x threads per block + my place in the block.

const int THREADS = 256;  // per block

// Enough blocks for one thread per item, rounded up. The last block can have threads to spare.
int blocks_for(int items) { return (items + THREADS - 1) / THREADS; }

// The residual connection: x = x + change.
__global__ void add_kernel(float* x, const float* change, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] += change[i];
}

void gpu_add(float* x, const float* change, int count) {
    add_kernel<<<blocks_for(count), THREADS>>>(x, change, count);
    check(cudaGetLastError(), "gpu_add");
}

// Matrix multiply. x is [len, input], out is [len, output].
// One thread per output number. The loops over tokens and outputs became threads; only the loop
// over the inputs is left.
//
// The weights are stored flipped, as [input, output]. 32 threads (a warp) run in step, and memory
// arrives in pieces of 8 floats. At each k, neighbouring threads want outputs o, o+1, o+2, ... so
// those numbers have to be neighbours in memory for every piece to be fully used.
__global__ void matmul_kernel(float* out, const float* x, const float* w, int len, int input, int output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len * output) return;
    int t = i / output;  // my token: a row of x
    int o = i % output;  // my output: a column of w
    float sum = 0;
    for (int k = 0; k < input; k++) sum += x[t * input + k] * w[k * output + o];
    out[i] = sum;
}

void gpu_matmul(float* out, const float* x, const float* w, int len, int input, int output) {
    matmul_kernel<<<blocks_for(len * output), THREADS>>>(out, x, w, len, input, output);
    check(cudaGetLastError(), "gpu_matmul");
}

// The same with weights as the file stores them, [output, input]. Neighbouring threads read
// `input` numbers apart. Only here to measure what that costs.
__global__ void matmul_by_row_kernel(float* out, const float* x, const float* w, int len, int input, int output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len * output) return;
    int t = i / output;
    int o = i % output;
    float sum = 0;
    for (int k = 0; k < input; k++) sum += x[t * input + k] * w[o * input + k];
    out[i] = sum;
}

void gpu_matmul_by_row(float* out, const float* x, const float* w, int len, int input, int output) {
    matmul_by_row_kernel<<<blocks_for(len * output), THREADS>>>(out, x, w, len, input, output);
    check(cudaGetLastError(), "gpu_matmul_by_row");
}
