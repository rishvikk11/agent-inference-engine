// Stage 3: the GPU math, in CUDA. engine.cpp calls these functions.
//
// Build (needs an NVIDIA GPU machine): nvcc -O2 -arch=sm_75 -DGPU engine.cpp kernels.cu -o engine

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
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

// The big weights and the KV cache are stored as 2-byte numbers (fp16): half the memory, and half as
// much to fetch. Kernels widen each one to a 4-byte float as they read it, so all the math is done in
// float. __half is CUDA's name for the type; engine.cpp only sees 2 bytes, uint16_t.
uint16_t* gpu_alloc_half(size_t count) {
    uint16_t* address;
    check(cudaMalloc(&address, count * sizeof(uint16_t)), "gpu_alloc_half");
    return address;
}

const __half* as_half(const uint16_t* address) { return reinterpret_cast<const __half*>(address); }

// Whole numbers, for the lists that say whose row is whose.
int* gpu_alloc_ints(size_t count) {
    int* address;
    check(cudaMalloc(&address, count * sizeof(int)), "gpu_alloc_ints");
    return address;
}

void gpu_upload_ints(int* gpu, const int* cpu, size_t count) {
    check(cudaMemcpy(gpu, cpu, count * sizeof(int), cudaMemcpyHostToDevice), "gpu_upload_ints");
}

void gpu_free(void* address) { check(cudaFree(address), "gpu_free"); }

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

// Copy numbers from 4 bytes to 2, rounding each to the nearest fp16, and back.
__global__ void to_half_kernel(__half* out, const float* x, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2half(x[i]);
}

void gpu_to_half(uint16_t* out, const float* x, int count) {
    to_half_kernel<<<blocks_for(count), THREADS>>>(reinterpret_cast<__half*>(out), x, count);
    check(cudaGetLastError(), "gpu_to_half");
}

__global__ void to_float_kernel(float* out, const __half* x, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __half2float(x[i]);
}

void gpu_to_float(float* out, const uint16_t* x, int count) {
    to_float_kernel<<<blocks_for(count), THREADS>>>(out, as_half(x), count);
    check(cudaGetLastError(), "gpu_to_float");
}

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
//
// The weights are stored flipped, as [input, output]. 32 threads (a warp) run in step, and memory
// arrives in pieces of 32 bytes. At each k, neighbouring threads want outputs o, o+1, o+2, ... so
// those numbers have to be neighbours in memory for every piece to be fully used.
//
// The split version, for one or a few tokens. With one thread per output, a single token gives the
// GPU too few threads to keep it busy, and each one has a long sum to do by itself. Here 16 helpers
// share each output's sum. A block is 16 outputs x 16 helpers.
const int SPLIT_OUTPUTS = 16, HELPERS = 16;
const int SPLIT_THREADS = SPLIT_OUTPUTS * HELPERS;

__global__ void matmul_split_kernel(float* out, const float* x, const __half* w, int len, int input, int output) {
    __shared__ float partial[SPLIT_THREADS];  // [helper, output]
    int column = threadIdx.x % SPLIT_OUTPUTS, helper = threadIdx.x / SPLIT_OUTPUTS;
    int i = blockIdx.x * SPLIT_OUTPUTS + column;  // which output number I help with
    bool real = i < len * output;                 // the last block can have outputs to spare
    int t = i / output;  // its token: a row of x
    int o = i % output;  // its output: a column of w
    float sum = 0;
    if (real)
        for (int k = helper; k < input; k += HELPERS) sum += x[t * input + k] * __half2float(w[k * output + o]);
    partial[threadIdx.x] = sum;
    __syncthreads();  // wait until every helper has written its part
    if (helper == 0 && real) {
        float total = 0;
        for (int h = 0; h < HELPERS; h++) total += partial[h * SPLIT_OUTPUTS + column];
        out[i] = total;
    }
}

void gpu_matmul_split(float* out, const float* x, const uint16_t* w, int len, int input, int output) {
    int blocks = (len * output + SPLIT_OUTPUTS - 1) / SPLIT_OUTPUTS;
    matmul_split_kernel<<<blocks, SPLIT_THREADS>>>(out, x, as_half(w), len, input, output);
    check(cudaGetLastError(), "gpu_matmul_split");
}

// The tiled version, for many tokens. Tokens share the same weights, so a block fetches a piece of
// them once and uses it for 32 tokens. Each block makes a tile of the answer: 32 tokens x 64 outputs.
//
// Each thread makes 16 of those numbers, for 4 tokens x 4 outputs. That way it reads 4 numbers of x
// and 4 weights from shared memory and gets 16 multiplications out of them, instead of 1 out of 2.
const int TILE_TOKENS = 32, TILE_OUTPUTS = 64;
const int PIECE = 16;             // inputs fetched at a time
const int ROWS = TILE_TOKENS / 4;   // the threads stand in a grid of 8 rows
const int COLS = TILE_OUTPUTS / 4;  // and 16 columns
const int TILE_THREADS = ROWS * COLS;

__global__ void matmul_tiled_kernel(float* out, const float* x, const __half* w, int len, int input, int output) {
    __shared__ float x_piece[TILE_TOKENS][PIECE];
    __shared__ float w_piece[PIECE][TILE_OUTPUTS];
    int me = threadIdx.x;
    int tiles_across = (output + TILE_OUTPUTS - 1) / TILE_OUTPUTS;
    int first_t = blockIdx.x / tiles_across * TILE_TOKENS;   // the tile's first token
    int first_o = blockIdx.x % tiles_across * TILE_OUTPUTS;  // and first output
    // My tokens are row, row + 8, row + 16, row + 24, and my outputs are col, col + 16, ... so that
    // neighbouring threads read neighbouring numbers, which shared memory serves all at once.
    int row = me / COLS, col = me % COLS;
    float sum[4][4] = {};  // [my token, my output]

    for (int first_k = 0; first_k < input; first_k += PIECE) {
        // Fetch the next pieces together: every thread brings a few numbers. Zero past the edges.
        for (int i = me; i < TILE_TOKENS * PIECE; i += TILE_THREADS) {
            int t = first_t + i / PIECE, k = first_k + i % PIECE;
            x_piece[i / PIECE][i % PIECE] = t < len && k < input ? x[t * input + k] : 0;
        }
        for (int i = me; i < PIECE * TILE_OUTPUTS; i += TILE_THREADS) {
            int k = first_k + i / TILE_OUTPUTS, o = first_o + i % TILE_OUTPUTS;
            w_piece[i / TILE_OUTPUTS][i % TILE_OUTPUTS] = k < input && o < output ? __half2float(w[k * output + o]) : 0;
        }
        __syncthreads();  // wait until both pieces are complete
        for (int k = 0; k < PIECE; k++) {
            float xs[4], ws[4];
            for (int a = 0; a < 4; a++) xs[a] = x_piece[row + a * ROWS][k];
            for (int b = 0; b < 4; b++) ws[b] = w_piece[k][col + b * COLS];
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++) sum[a][b] += xs[a] * ws[b];
        }
        __syncthreads();  // wait until everyone is done with them, before they are replaced
    }
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) {
            int t = first_t + row + a * ROWS, o = first_o + col + b * COLS;
            if (t < len && o < output) out[t * output + o] = sum[a][b];
        }
}

void gpu_matmul_tiled(float* out, const float* x, const uint16_t* w, int len, int input, int output) {
    int tiles = ((len + TILE_TOKENS - 1) / TILE_TOKENS) * ((output + TILE_OUTPUTS - 1) / TILE_OUTPUTS);
    matmul_tiled_kernel<<<tiles, TILE_THREADS>>>(out, x, as_half(w), len, input, output);
    check(cudaGetLastError(), "gpu_matmul_tiled");
}

const int TILED_FROM = 8;  // with fewer tokens than this, most of a tile would be wasted

void gpu_matmul(float* out, const float* x, const uint16_t* w, int len, int input, int output) {
    if (len < TILED_FROM) gpu_matmul_split(out, x, w, len, input, output);
    else gpu_matmul_tiled(out, x, w, len, input, output);
}

// Add a learned bias to every row: x is [len, cols], bias is [cols].
__global__ void add_bias_kernel(float* x, const float* bias, int count, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] += bias[i % cols];
}

void gpu_add_bias(float* x, const float* bias, int len, int cols) {
    add_bias_kernel<<<blocks_for(len * cols), THREADS>>>(x, bias, len * cols, cols);
    check(cudaGetLastError(), "gpu_add_bias");
}

// The middle of feed-forward: up = up * silu(gate).
__global__ void gate_kernel(float* up, const float* gate, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) up[i] *= gate[i] / (1 + expf(-gate[i]));
}

void gpu_gate(float* up, const float* gate, int count) {
    gate_kernel<<<blocks_for(count), THREADS>>>(up, gate, count);
    check(cudaGetLastError(), "gpu_gate");
}

// RMSNorm: out and x are [len, 896], weight is [896]. One block per token, whose threads share the
// work of adding up the squares, then each rescale their own numbers.
const int HIDDEN = 896;
const int NORM_THREADS = 128;  // so each thread has 896 / 128 = 7 numbers

__global__ void norm_kernel(float* out, const float* x, const float* weight) {
    __shared__ float everyone[NORM_THREADS];
    const float* token = x + blockIdx.x * HIDDEN;
    float sum = 0;
    for (int i = threadIdx.x; i < HIDDEN; i += NORM_THREADS) sum += token[i] * token[i];
    everyone[threadIdx.x] = sum;
    __syncthreads();  // wait until every thread has written its slot
    float total = 0;
    for (int i = 0; i < NORM_THREADS; i++) total += everyone[i];
    float scale = 1 / sqrtf(total / HIDDEN + 1e-6f);
    for (int i = threadIdx.x; i < HIDDEN; i += NORM_THREADS) out[blockIdx.x * HIDDEN + i] = token[i] * scale * weight[i];
}

void gpu_norm(float* out, const float* x, const float* weight, int len) {
    norm_kernel<<<len, NORM_THREADS>>>(out, x, weight);
    check(cudaGetLastError(), "gpu_norm");
}

const int LAYERS = 24;    // these are the same as in engine.cpp
const int HEAD = 64;      // numbers per head
const int HEADS = 14;     // query heads
const int KV_HEADS = 2;   // key/value heads, each shared by 7 query heads
const int KV_SIZE = KV_HEADS * HEAD;

// ---- The KV cache, in blocks of 16 tokens that can be anywhere in the cache memory.

const int BLOCK_TOKENS = 16;
const size_t BLOCK_NUMBERS = size_t(BLOCK_TOKENS) * LAYERS * 2 * KV_SIZE;

// The rows of a batch can belong to different agents. Two lists have one entry per row:
//   positions: where the row's token is in its own agent's text
//   starts:    where its agent's list of blocks starts in `blocks`, which holds all the lists end to end

// Where a token's 128 numbers are: the same rule as cache_row in engine.cpp. `cache` already points at
// one layer's keys (or values) in block 0, and they are in the same place inside every block.
// `blocks` is one agent's list. __device__ means that kernels can call this.
__device__ size_t token_row(const int* blocks, int token) {
    return blocks[token / BLOCK_TOKENS] * BLOCK_NUMBERS + token % BLOCK_TOKENS * KV_SIZE;
}

// Save new keys (or values) as 2-byte numbers, each row in its own agent's blocks. rows is [len, 128].
__global__ void save_rows_kernel(__half* cache, const float* rows, const int* blocks, const int* starts,
                                 const int* positions, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int t = i / KV_SIZE;  // which row
    cache[token_row(blocks + starts[t], positions[t]) + i % KV_SIZE] = __float2half(rows[i]);
}

void gpu_save_rows(uint16_t* cache, const float* rows, const int* blocks, const int* starts, const int* positions, int len) {
    int count = len * KV_SIZE;
    save_rows_kernel<<<blocks_for(count), THREADS>>>(reinterpret_cast<__half*>(cache), rows, blocks, starts, positions, count);
    check(cudaGetLastError(), "gpu_save_rows");
}

// ---- Attention: score each query against the keys, softmax, and blend the values.

const int MAX_TOKENS = 12000;  // `percent` below must fit in the 48 KB of shared memory a block can use

// q is [len, 14 * 64] for the new tokens. k and v are one layer's keys and values in the cache memory,
// where `blocks` says which block holds which tokens. blend is [len, 14 * 64].
//
// The simple version, for a few new tokens, or for rows that belong to different agents.
// One block per token and head, with 256 threads that work together. They split the job twice:
// by token while scoring (thread 0 takes tokens 0, 256, 512, ...), then by result number while
// blending: 4 helpers share each of the 64 numbers, taking every 4th token each.
const int ATTEND_THREADS = 256;
const int BLEND_HELPERS = ATTEND_THREADS / HEAD;

__global__ void attend_kernel(float* blend, const float* q, const __half* k, const __half* v,
                              const int* blocks, const int* starts, const int* positions) {
    // __shared__ memory is a small, fast scratchpad that every thread in the block can use.
    extern __shared__ float percent[];  // one per token this query can see; sized at launch
    __shared__ float everyone[ATTEND_THREADS];  // one slot per thread, for combining their results
    int me = threadIdx.x;
    int t = blockIdx.x / HEADS;         // which new token
    int h = blockIdx.x % HEADS;         // which query head
    int shared = h / (HEADS / KV_HEADS);  // heads 0-6 use key/value head 0, heads 7-13 use 1
    int position = positions[t];        // look at tokens 0..position, never the future
    const int* mine = blocks + starts[t];  // and only at this row's own agent
    const float* query = q + (t * HEADS + h) * HEAD;

    // 1. Score my share of the tokens, and remember the largest score I saw.
    float largest = -INFINITY;
    for (int j = me; j <= position; j += ATTEND_THREADS) {
        const __half* key = k + token_row(mine, j) + shared * HEAD;
        float score = 0;
        for (int i = 0; i < HEAD; i++) score += query[i] * __half2float(key[i]);
        percent[j] = score / 8;  // 8 = sqrt(64)
        largest = fmaxf(largest, percent[j]);
    }
    everyone[me] = largest;
    __syncthreads();  // wait until every thread has written its slot
    for (int i = 0; i < ATTEND_THREADS; i++) largest = fmaxf(largest, everyone[i]);
    __syncthreads();  // wait until every thread has read the slots, because they are reused below

    // 2. Softmax: exponentials of my share, then the total over everyone's.
    float sum = 0;
    for (int j = me; j <= position; j += ATTEND_THREADS) sum += percent[j] = expf(percent[j] - largest);
    everyone[me] = sum;
    __syncthreads();  // after this, every percent[j] and every slot is ready
    float total = 0;
    for (int i = 0; i < ATTEND_THREADS; i++) total += everyone[i];
    __syncthreads();  // wait until every thread has read the slots, because they are reused below

    // 3. Blend: I help with one of the 64 result numbers, using every 4th token's value.
    int number = me % HEAD, helper = me / HEAD;
    float result = 0;
    for (int j = helper; j <= position; j += BLEND_HELPERS)
        result += percent[j] * __half2float(v[token_row(mine, j) + shared * HEAD + number]);
    everyone[me] = result;
    __syncthreads();  // wait until every helper has written its part
    if (helper == 0) {
        for (int i = 1; i < BLEND_HELPERS; i++) result += everyone[i * HEAD + number];
        blend[(t * HEADS + h) * HEAD + number] = result / total;
    }
}

// total is the most tokens that any row looks at.
void gpu_attend_simple(float* blend, const float* q, const uint16_t* k, const uint16_t* v, const int* blocks,
                       const int* starts, const int* positions, int len, int total) {
    if (total > MAX_TOKENS) {
        std::fprintf(stderr, "gpu_attend_simple: %d tokens is over the limit of %d\n", total, MAX_TOKENS);
        std::exit(1);
    }
    // The third number in <<< >>> is the size of `percent` in bytes.
    attend_kernel<<<len * HEADS, ATTEND_THREADS, total * sizeof(float)>>>(blend, q, as_half(k), as_half(v), blocks,
                                                                          starts, positions);
    check(cudaGetLastError(), "gpu_attend_simple");
}

// The tiled version, for many new tokens of one agent, in order. `blocks` is that agent's list. One block answers 32 tokens' queries for one head, so
// each key and value it fetches is used 32 times. The threads stand in the same 8 x 16 grid as in
// the tiled multiply.
//
// The scores for all keys don't fit in shared memory, so it takes 32 keys at a time and keeps a
// running answer: the largest score so far, and the total and blend so far. When a new largest
// score turns up, what we have so far is shrunk to match it.
const int KEYS = 32;    // keys taken at a time
const int PADDED = 33;  // rows of 33 instead of 32: see below

__global__ void attend_tiled_kernel(float* blend, const float* q, const __half* k, const __half* v,
                                    const int* blocks, int len, int first_position) {
    // Shared memory has 32 banks, and each can serve one number at a time. With rows of 32, a whole
    // column would sit in one bank and threads would queue for it. The spare number spreads it out.
    __shared__ float queries[HEAD * PADDED];  // [number, token]
    __shared__ float piece[HEAD * PADDED];    // keys as [number, key], later values as [key, number]
    __shared__ float shares[KEYS * PADDED];   // [key, token]: first scores, then e^(score - largest)
    int me = threadIdx.x;
    int row = me / COLS, col = me % COLS;     // my tokens: row + 8a. My keys: col + 16b
    int h = blockIdx.x % HEADS;               // which query head
    int shared = h / (HEADS / KV_HEADS);      // heads 0-6 use key/value head 0, heads 7-13 use 1
    int first_t = blockIdx.x / HEADS * TILE_TOKENS;  // this block's first new token
    int total = first_position + len;
    int end = min(first_position + first_t + TILE_TOKENS, total);  // no token here sees keys past this

    for (int i = me; i < TILE_TOKENS * HEAD; i += TILE_THREADS) {
        int token = i / HEAD, number = i % HEAD, t = first_t + token;
        queries[number * PADDED + token] = t < len ? q[(t * HEADS + h) * HEAD + number] : 0;
    }
    float largest[4], sum[4] = {}, result[4][4] = {};  // for my 4 tokens; result also for 4 of the 64 numbers
    for (int a = 0; a < 4; a++) largest[a] = -INFINITY;

    for (int first_j = 0; first_j < end; first_j += KEYS) {
        // 1. Fetch the next keys.
        for (int i = me; i < KEYS * HEAD; i += TILE_THREADS) {
            int key = i / HEAD, number = i % HEAD, j = first_j + key;
            piece[number * PADDED + key] = j < total ? __half2float(k[token_row(blocks, j) + shared * HEAD + number]) : 0;
        }
        __syncthreads();

        // 2. Score my 4 tokens against my 2 keys. The future gets minus infinity, so its share is 0.
        float score[4][2] = {};
        for (int i = 0; i < HEAD; i++) {
            float qs[4], ks[2];
            for (int a = 0; a < 4; a++) qs[a] = queries[i * PADDED + row + a * ROWS];
            for (int b = 0; b < 2; b++) ks[b] = piece[i * PADDED + col + b * COLS];
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 2; b++) score[a][b] += qs[a] * ks[b];
        }
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 2; b++) {
                int token = row + a * ROWS, key = col + b * COLS;
                bool future = first_j + key > first_position + first_t + token;
                score[a][b] = future ? -INFINITY : score[a][b] / 8;  // 8 = sqrt(64)
                shares[key * PADDED + token] = score[a][b];
            }
        __syncthreads();

        // 3. Find the new largest score of my tokens, and shrink the answer so far to match it.
        for (int a = 0; a < 4; a++) {
            float newest = largest[a];
            for (int j = 0; j < KEYS; j++) newest = fmaxf(newest, shares[j * PADDED + row + a * ROWS]);
            float shrink = expf(largest[a] - newest);  // 1 if nothing changed
            sum[a] *= shrink;
            for (int b = 0; b < 4; b++) result[a][b] *= shrink;
            largest[a] = newest;
        }
        // The keys are finished with, so fetch the values into the same space.
        for (int i = me; i < KEYS * HEAD; i += TILE_THREADS) {
            int j = first_j + i / HEAD;
            piece[i] = j < total ? __half2float(v[token_row(blocks, j) + shared * HEAD + i % HEAD]) : 0;
        }
        __syncthreads();

        // 4. Turn my scores into shares.
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 2; b++)
                shares[(col + b * COLS) * PADDED + row + a * ROWS] = expf(score[a][b] - largest[a]);
        __syncthreads();

        // 5. Add this piece to the running total and blend.
        for (int j = 0; j < KEYS; j++) {
            float share[4], value[4];
            for (int a = 0; a < 4; a++) sum[a] += share[a] = shares[j * PADDED + row + a * ROWS];
            for (int b = 0; b < 4; b++) value[b] = piece[j * HEAD + col + b * COLS];
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++) result[a][b] += share[a] * value[b];
        }
        __syncthreads();  // everyone is done with this piece
    }
    for (int a = 0; a < 4; a++) {
        int t = first_t + row + a * ROWS;
        if (t >= len) continue;
        for (int b = 0; b < 4; b++) blend[(t * HEADS + h) * HEAD + col + b * COLS] = result[a][b] / sum[a];
    }
}

void gpu_attend_tiled(float* blend, const float* q, const uint16_t* k, const uint16_t* v, const int* blocks,
                      int len, int first_position) {
    int tiles = (len + TILE_TOKENS - 1) / TILE_TOKENS * HEADS;
    attend_tiled_kernel<<<tiles, TILE_THREADS>>>(blend, q, as_half(k), as_half(v), blocks, len, first_position);
    check(cudaGetLastError(), "gpu_attend_tiled");
}

// RoPE, one thread per pair of numbers. x is [len, heads * 64]; row t is the token at
// positions[t]. speeds holds the 32 turning speeds.
__global__ void rotate_kernel(float* x, const float* speeds, const int* positions, int pairs, int heads) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int HALF = HEAD / 2;
    int pair = i % HALF;
    int t = i / (heads * HALF);
    float* head = x + i / HALF * HEAD;  // the 64 numbers my pair belongs to
    float angle = positions[t] * speeds[pair];
    float a = head[pair], b = head[pair + HALF];
    head[pair] = a * cosf(angle) - b * sinf(angle);
    head[pair + HALF] = b * cosf(angle) + a * sinf(angle);
}

void gpu_rotate(float* x, const float* speeds, const int* positions, int len, int heads) {
    int pairs = len * heads * HEAD / 2;
    rotate_kernel<<<blocks_for(pairs), THREADS>>>(x, speeds, positions, pairs, heads);
    check(cudaGetLastError(), "gpu_rotate");
}
