// Stage 3: the GPU math, in CUDA. engine.cpp calls these functions.
//
// Build (needs an NVIDIA GPU machine): nvcc -O2 -arch=sm_75 -DGPU engine.cpp kernels.cu -o engine

#include <cuda_runtime.h>

#include <cmath>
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

// ---- Attention: score each query against the keys, softmax, and blend the values.

const int HEAD = 64;      // numbers per head, the same as in engine.cpp
const int HEADS = 14;     // query heads
const int KV_HEADS = 2;   // key/value heads, each shared by 7 query heads
const int KV_SIZE = KV_HEADS * HEAD;
const int MAX_TOKENS = 12000;  // `percent` below must fit in the 48 KB of shared memory a block can use

// q is [len, 14 * 64] for the new tokens. k and v are [total, 2 * 64]: the cached tokens, then the
// new ones. blend is [len, 14 * 64].
//
// One block per token and head, with 64 threads that work together. They split the job twice:
// by token while scoring (thread 0 takes tokens 0, 64, 128, ...), then by result number while
// blending (thread 0 makes number 0 of the 64).
__global__ void attend_kernel(float* blend, const float* q, const float* k, const float* v, int first_position) {
    // __shared__ memory is a small, fast scratchpad that every thread in the block can use.
    extern __shared__ float percent[];  // one per token this query can see; sized at launch
    __shared__ float everyone[HEAD];    // one slot per thread, for combining their results
    int me = threadIdx.x;
    int t = blockIdx.x / HEADS;         // which new token
    int h = blockIdx.x % HEADS;         // which query head
    int shared = h / (HEADS / KV_HEADS);  // heads 0-6 use key/value head 0, heads 7-13 use 1
    int position = first_position + t;  // look at tokens 0..position, never the future
    const float* query = q + (t * HEADS + h) * HEAD;

    // 1. Score my share of the tokens, and remember the largest score I saw.
    float largest = -INFINITY;
    for (int j = me; j <= position; j += HEAD) {
        const float* key = k + j * KV_SIZE + shared * HEAD;
        float score = 0;
        for (int i = 0; i < HEAD; i++) score += query[i] * key[i];
        percent[j] = score / 8;  // 8 = sqrt(64)
        largest = fmaxf(largest, percent[j]);
    }
    everyone[me] = largest;
    __syncthreads();  // wait until every thread has written its slot
    for (int i = 0; i < HEAD; i++) largest = fmaxf(largest, everyone[i]);
    __syncthreads();  // wait until every thread has read the slots, because they are reused below

    // 2. Softmax: exponentials of my share, then the total over everyone's.
    float sum = 0;
    for (int j = me; j <= position; j += HEAD) sum += percent[j] = expf(percent[j] - largest);
    everyone[me] = sum;
    __syncthreads();  // after this, every percent[j] and every slot is ready
    float total = 0;
    for (int i = 0; i < HEAD; i++) total += everyone[i];

    // 3. Blend: I make one of the 64 result numbers, from every token's value.
    float result = 0;
    for (int j = 0; j <= position; j++) result += percent[j] * v[j * KV_SIZE + shared * HEAD + me];
    blend[(t * HEADS + h) * HEAD + me] = result / total;
}

void gpu_attend(float* blend, const float* q, const float* k, const float* v, int len, int first_position) {
    int total = first_position + len;
    if (total > MAX_TOKENS) {
        std::fprintf(stderr, "gpu_attend: %d tokens is over the limit of %d\n", total, MAX_TOKENS);
        std::exit(1);
    }
    // The third number in <<< >>> is the size of `percent` in bytes.
    attend_kernel<<<len * HEADS, HEAD, total * sizeof(float)>>>(blend, q, k, v, first_position);
    check(cudaGetLastError(), "gpu_attend");
}
