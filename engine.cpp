// The same model as prototype.py, in C++ with no PyTorch. Stage 2 runs it on the CPU.
//
// Build: c++ -std=c++17 -O2 -Wall -Wextra engine.cpp -o engine
// Step 1, load the weights and print a few: ./engine weights
// Step 2, time matrix multiply:             ./engine matmul
// Step 3, check the pieces of one layer:    ./engine layer   (after: prototype.py export)
//         check all 24 layers and scores:   ./engine model
// Step 4, write full answers and check them: ./engine generate
//         time them:                         ./engine benchmark
//
// Stage 3 moves the math to the GPU, using kernels.cu. On a machine with an NVIDIA GPU:
// Build: nvcc -O2 -arch=sm_75 -DGPU engine.cpp kernels.cu -o engine
// Step 2, matrix multiply on the GPU:        ./engine gpu_matmul
// Step 3, the middle of attention on the GPU: ./engine gpu_attend
// Step 4, a whole layer on the GPU:          ./engine gpu_layer
// Step 5, write full answers on the GPU:     ./engine gpu_generate
//         time them:                         ./engine gpu_benchmark
//
// Stage 4 shares the GPU between many agents.
// Step 1, hand out blocks of cache memory:   ./engine blocks   (no GPU needed)
// Step 2, the GPU reads and saves its cache through a list of blocks: the gpu_ commands above.
// Step 3, several agents in one GPU step:    ./engine gpu_batch
//         time them:                         ./engine gpu_batch_benchmark

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

const int LAYERS = 24;
const int HIDDEN = 896;       // numbers per token between layers
const int FF_HIDDEN = 4864;   // numbers per token inside the feed-forward part
const int HEAD = 64;          // numbers per head
const int HEADS = 14;         // query heads
const int KV_HEADS = 2;       // key/value heads, each shared by 7 query heads
const int KV_SIZE = KV_HEADS * HEAD;
const int VOCAB = 151936;
const int MAX_NEW_TOKENS = 64;
const int END_TOKENS[] = {151645, 151643};  // <|im_end|> and <|endoftext|>

// A grid of numbers. Memory is one long line, so the grid is stored row after row:
// row r, column c is at data[r * cols + c].
struct Tensor {
    int64_t rows, cols;  // a plain list of numbers, like a bias, has rows = 1
    std::vector<float> data;
};

using Weights = std::map<std::string, Tensor>;

// The KV cache of one layer: a row of 2 x 64 numbers per token, for the keys and for the values.
struct LayerCache {
    Tensor k{0, KV_SIZE, {}}, v{0, KV_SIZE, {}};  // [tokens so far, 128] each
    bool two_byte = false;  // round what we save as the GPU's 2-byte cache does, to compare with it
};

// The KV cache of one agent.
struct Cache {
    LayerCache layers[LAYERS];
};

// The file stores bfloat16: the top 2 bytes of a 4-byte float. Put them back on top, zeros below.
float bf16_to_float(uint16_t half) {
    uint32_t bits = uint32_t(half) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof value);  // reuse the same bits as a float, no conversion
    return value;
}

// File layout: [8 bytes: index length] [index, as JSON text] [every tensor's numbers]
// One index entry: "name":{"dtype":"BF16","shape":[151936,896],"data_offsets":[start,end]}
Tensor load_tensor(std::ifstream& file, const std::string& index, const std::string& name,
                   int64_t rows, int64_t cols) {
    size_t at = index.find("\"" + name + "\":{");
    if (at == std::string::npos) throw std::runtime_error("not in the file: " + name);
    std::string entry = index.substr(at, index.find('}', at) - at);

    // Insist on the type and shape we expect, so a wrong file fails here and not as bad output.
    std::string shape = rows == 1 ? "[" + std::to_string(cols) + "]"
                                  : "[" + std::to_string(rows) + "," + std::to_string(cols) + "]";
    if (entry.find("\"dtype\":\"BF16\"") == std::string::npos ||
        entry.find("\"shape\":" + shape) == std::string::npos)
        throw std::runtime_error("unexpected type or shape: " + entry);

    const std::string key = "\"data_offsets\":[";
    size_t offsets = entry.find(key);
    if (offsets == std::string::npos) throw std::runtime_error("no offsets: " + entry);
    int64_t start = 0, end = 0;
    if (std::sscanf(entry.c_str() + offsets + key.size(), "%lld,%lld",
                    (long long*)&start, (long long*)&end) != 2 || end - start != rows * cols * 2)
        throw std::runtime_error("bad offsets: " + entry);

    std::vector<uint16_t> halves(rows * cols);
    file.seekg(8 + int64_t(index.size()) + start);  // offsets count from the end of the index
    file.read(reinterpret_cast<char*>(halves.data()), end - start);
    if (!file) throw std::runtime_error("file ended early: " + name);

    Tensor t{rows, cols, std::vector<float>(rows * cols)};
    for (size_t i = 0; i < halves.size(); i++) t.data[i] = bf16_to_float(halves[i]);
    return t;
}

Weights load_weights(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    uint64_t index_size = 0;
    file.read(reinterpret_cast<char*>(&index_size), 8);
    if (!file || index_size > 100'000'000) throw std::runtime_error("not a safetensors file: " + path);
    std::string index(index_size, ' ');
    file.read(index.data(), index_size);

    Weights w;
    auto load = [&](const std::string& name, int64_t rows, int64_t cols) {
        w[name] = load_tensor(file, index, name, rows, cols);
    };
    load("model.embed_tokens.weight", VOCAB, HIDDEN);
    load("model.norm.weight", 1, HIDDEN);
    for (int n = 0; n < LAYERS; n++) {
        std::string layer = "model.layers." + std::to_string(n) + ".";
        load(layer + "input_layernorm.weight", 1, HIDDEN);
        load(layer + "self_attn.q_proj.weight", HIDDEN, HIDDEN);  // [output, input], as in Python
        load(layer + "self_attn.q_proj.bias", 1, HIDDEN);
        load(layer + "self_attn.k_proj.weight", KV_SIZE, HIDDEN);
        load(layer + "self_attn.k_proj.bias", 1, KV_SIZE);
        load(layer + "self_attn.v_proj.weight", KV_SIZE, HIDDEN);
        load(layer + "self_attn.v_proj.bias", 1, KV_SIZE);
        load(layer + "self_attn.o_proj.weight", HIDDEN, HIDDEN);
        load(layer + "post_attention_layernorm.weight", 1, HIDDEN);
        load(layer + "mlp.gate_proj.weight", FF_HIDDEN, HIDDEN);
        load(layer + "mlp.up_proj.weight", FF_HIDDEN, HIDDEN);
        load(layer + "mlp.down_proj.weight", HIDDEN, FF_HIDDEN);
    }
    return w;
}

// Multiply two lists of numbers in pairs and add up the results.
// One running sum would make every addition wait for the one before it. 16 separate sums don't
// depend on each other, so the chip can work on them together, 4 numbers per instruction.
float dot(const float* a, const float* b, int64_t n) {
    const int SUMS = 16;
    float sums[SUMS] = {};
    int64_t i = 0;
    for (; i + SUMS <= n; i += SUMS)
        for (int j = 0; j < SUMS; j++) sums[j] += a[i + j] * b[i + j];
    float total = 0;
    for (int j = 0; j < SUMS; j++) total += sums[j];
    for (; i < n; i++) total += a[i] * b[i];  // what is left when n doesn't divide by 16
    return total;
}

// x @ w.T: every token's numbers times every row of weights. Weights are stored [output, input].
// x is [len, input], w is [output, input], the result is [len, output].
Tensor matmul(const Tensor& x, const Tensor& w) {
    if (x.cols != w.cols) throw std::runtime_error("matmul: sizes do not line up");
    Tensor out{x.rows, w.rows, std::vector<float>(x.rows * w.rows)};
    for (int64_t t = 0; t < x.rows; t++)
        for (int64_t o = 0; o < w.rows; o++)
            out.data[t * out.cols + o] = dot(&x.data[t * x.cols], &w.data[o * w.cols], w.cols);
    return out;
}

// The same with one running sum. Only here to measure what the 16 sums gain.
Tensor matmul_simple(const Tensor& x, const Tensor& w) {
    Tensor out{x.rows, w.rows, std::vector<float>(x.rows * w.rows)};
    for (int64_t t = 0; t < x.rows; t++)
        for (int64_t o = 0; o < w.rows; o++) {
            float sum = 0;
            for (int64_t i = 0; i < w.cols; i++) sum += x.data[t * x.cols + i] * w.data[o * w.cols + i];
            out.data[t * out.cols + o] = sum;
        }
    return out;
}

// Rows first..first+count-1 of a tensor, copied into a new one.
Tensor take_rows(const Tensor& t, int64_t first, int64_t count) {
    auto start = t.data.begin() + first * t.cols;
    return {count, t.cols, std::vector<float>(start, start + count * t.cols)};
}

// Look up each token's row in the embedding table.
Tensor embed(const std::vector<int>& ids, const Tensor& table) {
    Tensor x{int64_t(ids.size()), table.cols, std::vector<float>(ids.size() * table.cols)};  // [len, 896]
    for (size_t t = 0; t < ids.size(); t++)
        std::copy_n(&table.data[ids[t] * table.cols], table.cols, &x.data[t * table.cols]);
    return x;
}

// Rescale each token's numbers to a typical size of 1, then apply the learned weights.
Tensor rms_norm(const Tensor& x, const Tensor& weight) {
    Tensor out = x;  // [len, 896], a copy
    for (int64_t t = 0; t < x.rows; t++) {
        float* token = &out.data[t * x.cols];
        float mean_square = dot(token, token, x.cols) / x.cols;
        float scale = 1 / std::sqrt(mean_square + 1e-6f);  // 1e-6 is rms_norm_eps from the config
        for (int64_t i = 0; i < x.cols; i++) token[i] *= scale * weight.data[i];
    }
    return out;
}

// Large positive numbers pass through almost unchanged; large negatives go to about 0.
float silu(float x) { return x / (1 + std::exp(-x)); }

// Process each token on its own: widen, gate, shrink.
Tensor feed_forward(const Tensor& x, const Weights& w, const std::string& prefix) {
    Tensor gate = matmul(x, w.at(prefix + "gate_proj.weight"));  // [len, 896] -> [len, 4864]
    Tensor up = matmul(x, w.at(prefix + "up_proj.weight"));      // [len, 896] -> [len, 4864]
    for (size_t i = 0; i < up.data.size(); i++) up.data[i] *= silu(gate.data[i]);
    return matmul(up, w.at(prefix + "down_proj.weight"));        // [len, 4864] -> [len, 896]
}

// Matrix multiply plus a learned bias.
Tensor project(const Tensor& x, const Weights& w, const std::string& name) {
    Tensor out = matmul(x, w.at(name + ".weight"));  // [len, 896] -> [len, output]
    const Tensor& bias = w.at(name + ".bias");
    for (int64_t t = 0; t < out.rows; t++)
        for (int64_t i = 0; i < out.cols; i++) out.data[t * out.cols + i] += bias.data[i];
    return out;
}

// How far pair i of a head turns per position: from 1 radian down to almost nothing.
float rope_speed(int i) { return 1 / std::pow(1'000'000.0f, 2.0f * i / HEAD); }  // 1e6 is rope_theta

// RoPE: turn each pair of numbers by an angle that grows with the token's position.
// Changes x in place. Row t is the token at position first_position + t.
void rotate(Tensor& x, int first_position) {
    const int PAIRS = HEAD / 2;
    for (int64_t t = 0; t < x.rows; t++) {
        float cos[PAIRS], sin[PAIRS];  // the same for every head of this token
        for (int i = 0; i < PAIRS; i++) {
            float angle = (first_position + t) * rope_speed(i);
            cos[i] = std::cos(angle);
            sin[i] = std::sin(angle);
        }
        for (int64_t h = 0; h < x.cols / HEAD; h++) {
            float* head = &x.data[t * x.cols + h * HEAD];
            for (int i = 0; i < PAIRS; i++) {  // pair i is (head[i], head[i + 32])
                float a = head[i], b = head[i + PAIRS];
                head[i] = a * cos[i] - b * sin[i];
                head[i + PAIRS] = b * cos[i] + a * sin[i];
            }
        }
    }
}

// Turn scores into percentages that add up to 1.
void softmax(std::vector<float>& scores) {
    float largest = *std::max_element(scores.begin(), scores.end());
    float sum = 0;
    for (float& s : scores) sum += s = std::exp(s - largest);  // subtracting keeps exp from overflowing
    for (float& s : scores) s /= sum;
}

// Memory is one long line, row after row, so new rows simply go on the end.
void append(Tensor& saved, const Tensor& rows) {
    saved.data.insert(saved.data.end(), rows.data.begin(), rows.data.end());
    saved.rows += rows.rows;  // [cached, 128] -> [cached + len, 128]
}

// Score each query against the keys, softmax, and blend the values. q is [len, 14 * 64] for the new
// tokens. k and v are [total, 2 * 64]: the cached tokens, then the new ones. Returns [len, 14 * 64].
Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v, int first_position) {
    // Head h of token t is the 64 numbers at row t, starting at column h * 64.
    Tensor blend{q.rows, HIDDEN, std::vector<float>(q.rows * HIDDEN)};  // [len, 14 * 64], all zeros
    for (int64_t t = 0; t < q.rows; t++)
        for (int h = 0; h < HEADS; h++) {
            int shared = h / (HEADS / KV_HEADS);  // heads 0-6 use key/value head 0, heads 7-13 use 1
            const float* query = &q.data[t * q.cols + h * HEAD];
            float* result = &blend.data[t * blend.cols + h * HEAD];

            int64_t position = first_position + t;
            std::vector<float> percent(position + 1);  // only tokens 0..position, never the future
            for (int64_t j = 0; j <= position; j++)
                percent[j] = dot(query, &k.data[j * k.cols + shared * HEAD], HEAD) / 8;  // 8 = sqrt(64)
            softmax(percent);
            for (int64_t j = 0; j <= position; j++) {
                const float* value = &v.data[j * v.cols + shared * HEAD];
                for (int i = 0; i < HEAD; i++) result[i] += percent[j] * value[i];
            }
        }
    return blend;
}

// Round every number to the nearest one that a 2-byte float (fp16) can hold: 11 significant bits.
void round_to_half(Tensor& t) {
    for (float& x : t.data) {
        int exponent;
        std::frexp(x, &exponent);  // |x| is between 2^(exponent - 1) and 2^exponent
        float step = std::ldexp(1.0f, std::max(exponent - 11, -24));  // the gap between neighbours there
        x = std::nearbyint(x / step) * step;
    }
}

// x holds only the new tokens. Everything before them is already in the cache.
Tensor attention(const Tensor& x, const Weights& w, const std::string& prefix, LayerCache& cache) {
    int first_position = int(cache.k.rows);  // if 39 tokens are cached, the next one is at position 39
    Tensor q = project(x, w, prefix + "q_proj");  // [len, 896] -> [len, 14 * 64]
    Tensor new_k = project(x, w, prefix + "k_proj");  // [len, 896] -> [len, 2 * 64]
    rotate(q, first_position);
    rotate(new_k, first_position);
    Tensor new_v = project(x, w, prefix + "v_proj");  // [len, 896] -> [len, 2 * 64]
    if (cache.two_byte) {
        round_to_half(new_k);
        round_to_half(new_v);
    }
    append(cache.k, new_k);  // saved already rotated, so a key never changes again
    append(cache.v, new_v);
    Tensor blend = attend(q, cache.k, cache.v, first_position);  // [len, 14 * 64]
    return matmul(blend, w.at(prefix + "o_proj.weight"));  // [len, 896] -> [len, 896], mixes the heads
}

void add(Tensor& x, const Tensor& change) {
    for (size_t i = 0; i < x.data.size(); i++) x.data[i] += change.data[i];
}

// One full layer. Each part's result is added to x, not swapped in for it.
void run_layer(Tensor& x, const Weights& w, int n, Cache& cache) {
    const std::string layer = "model.layers." + std::to_string(n) + ".";
    add(x, attention(rms_norm(x, w.at(layer + "input_layernorm.weight")), w, layer + "self_attn.", cache.layers[n]));
    add(x, feed_forward(rms_norm(x, w.at(layer + "post_attention_layernorm.weight")), w, layer + "mlp."));
}

// Turn each token's 896 numbers into a score for every vocabulary entry.
Tensor score(const Tensor& x, const Weights& w) {
    // The embedding table is used at both ends: [len, 896] x [151936, 896] -> [len, 151936]
    return matmul(rms_norm(x, w.at("model.norm.weight")), w.at("model.embed_tokens.weight"));
}

// New token IDs in, scores for the token that comes after the last one out: [1, 151936].
// Their keys and values are added to the cache.
Tensor run_model(const std::vector<int>& ids, const Weights& w, Cache& cache) {
    Tensor x = embed(ids, w.at("model.embed_tokens.weight"));  // [len, 896]
    for (int n = 0; n < LAYERS; n++) run_layer(x, w, n, cache);
    return score(take_rows(x, x.rows - 1, 1), w);  // [len, 896] -> [1, 896] -> [1, 151936]
}

// The column with the highest score in one row.
int best(const Tensor& scores, int64_t row) {
    auto start = scores.data.begin() + row * scores.cols;
    return int(std::max_element(start, start + scores.cols) - start);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Greedy generation. With the cache, each step runs only the newest token. Without it, each step
// starts from an empty cache and runs the whole sequence again.
std::vector<int> generate(const std::vector<int>& prompt, const Weights& w, bool use_cache,
                          std::vector<double>* step_ms = nullptr) {
    Cache cache;
    std::vector<int> sequence = prompt, to_run = prompt, output;
    while (int(output.size()) < MAX_NEW_TOKENS) {
        double start = now_ms();
        int next = best(run_model(to_run, w, cache), 0);
        if (step_ms) step_ms->push_back(now_ms() - start);
        output.push_back(next);
        sequence.push_back(next);
        if (next == END_TOKENS[0] || next == END_TOKENS[1]) break;
        if (use_cache) {
            to_run = {next};
        } else {
            cache = Cache{};
            to_run = sequence;
        }
    }
    return output;
}

// Where Hugging Face saved the model, at the same pinned revision as prototype.py.
std::string model_path() {
    const char *home = std::getenv("HOME"), *hf_home = std::getenv("HF_HOME");
    std::string folder = hf_home ? hf_home : std::string(home ? home : ".") + "/.cache/huggingface";
    return folder +
           "/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/"
           "7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors";
}

void show_weights() {
    Weights w = load_weights(model_path());
    int64_t total = 0;
    for (auto& [name, t] : w) total += t.data.size();
    std::printf("%zu tensors, %lld numbers\n", w.size(), (long long)total);

    // The same numbers can be printed from Python to compare.
    auto show = [&](const std::string& name, int64_t row) {
        const Tensor& t = w.at(name);
        const float* start = &t.data[row * t.cols];  // the first number of that row
        std::printf("%s row %lld: %.8f %.8f %.8f\n", name.c_str(), (long long)row, start[0], start[1], start[2]);
    };
    show("model.embed_tokens.weight", 2610);  // the token "You"
    show("model.layers.0.self_attn.k_proj.weight", 5);
    show("model.layers.23.mlp.down_proj.weight", 895);
}

template <typename F>
double median_ms(int runs, F work) {
    std::vector<double> ms;
    for (int i = 0; i < runs; i++) {
        auto start = std::chrono::steady_clock::now();
        work();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[runs / 2];
}

void time_matmul_on(const Tensor& x, const Tensor& w) {
    Tensor out, out_simple;
    const int runs = 5;
    double simple = median_ms(runs, [&] { out_simple = matmul_simple(x, w); });  // [len, output]
    double fast = median_ms(runs, [&] { out = matmul(x, w); });

    float gap = 0;
    for (size_t i = 0; i < out.data.size(); i++) gap = std::max(gap, std::abs(out.data[i] - out_simple.data[i]));
    std::printf("%lld tokens, weights [%lld, %lld] = %.0f MB, one thread, median of %d runs\n", (long long)x.rows,
                (long long)w.rows, (long long)w.cols, w.data.size() * 4 / 1e6, runs);
    std::printf("  1 sum:   %7.1f ms\n  16 sums: %7.1f ms, %.1fx faster\n", simple, fast, simple / fast);
    std::printf("  largest difference between the two: %.1e\n", gap);
}

void time_matmul() {
    Weights weights = load_weights(model_path());
    const Tensor& embedding = weights.at("model.embed_tokens.weight");
    // Real numbers as input: rows of the embedding table.
    time_matmul_on(take_rows(embedding, 2610, 39), weights.at("model.layers.0.mlp.up_proj.weight"));
    time_matmul_on(take_rows(embedding, 2610, 4), embedding);  // the final scoring step uses this size
}

// Numbers saved by `prototype.py export`.
Tensor load_expected(const std::string& name, int64_t rows, int64_t cols) {
    Tensor t{rows, cols, std::vector<float>(rows * cols)};
    std::ifstream file("expected/" + name + ".bin", std::ios::binary);
    file.read(reinterpret_cast<char*>(t.data.data()), t.data.size() * sizeof(float));
    if (!file || file.peek() != EOF)
        throw std::runtime_error("expected/" + name + ".bin is missing or the wrong size; run prototype.py export");
    return t;
}

struct Answer {
    std::vector<int> prompt, output;
};

// The answer key made by prototype.py. All we need from it is the two lists of IDs per prompt.
std::vector<Answer> load_answers() {
    std::ifstream file("reference.json");
    std::stringstream whole;
    whole << file.rdbuf();
    const std::string text = whole.str();
    size_t at = 0;
    auto next_list = [&](const std::string& name) {  // read the numbers in  "name": [1, 2, ...]
        std::vector<int> ids;
        at = text.find("\"" + name + "\": [", at);
        if (at == std::string::npos) return ids;
        at = text.find('[', at) + 1;
        std::string list = text.substr(at, text.find(']', at) - at);
        std::replace(list.begin(), list.end(), ',', ' ');
        std::istringstream numbers(list);
        for (int id; numbers >> id;) ids.push_back(id);
        return ids;
    };
    std::vector<Answer> answers;
    while (true) {
        Answer answer;
        answer.prompt = next_list("prompt_ids");
        if (at == std::string::npos) break;
        answer.output = next_list("output_ids");
        if (answer.prompt.empty() || answer.output.empty()) throw std::runtime_error("reference.json is damaged");
        answers.push_back(answer);
    }
    if (answers.size() != 4) throw std::runtime_error("expected 4 answers in reference.json; run from the project folder");
    return answers;
}

// The largest difference, with each token judged against its own largest value, because sizes
// differ a lot between tokens.
float worst_gap(const Tensor& ours, const Tensor& theirs) {
    float worst = 0;
    for (int64_t t = 0; t < ours.rows; t++) {
        float gap = 0, largest = 0;
        for (int64_t i = t * ours.cols; i < (t + 1) * ours.cols; i++) {
            if (!std::isfinite(ours.data[i])) throw std::runtime_error("found a number that is not finite");
            gap = std::max(gap, std::abs(ours.data[i] - theirs.data[i]));
            largest = std::max(largest, std::abs(theirs.data[i]));
        }
        worst = std::max(worst, gap / largest);
    }
    return worst;
}

void compare(const std::string& name, const Tensor& ours) {
    float worst = worst_gap(ours, load_expected(name, ours.rows, ours.cols));
    std::printf("%-16s worst token is off by %.1e of its largest value\n", name.c_str(), worst);
    if (worst > 1e-4f) throw std::runtime_error(name + " does not match");
}

void check_layer() {
    Weights w = load_weights(model_path());
    std::vector<int> ids = load_answers()[0].prompt;
    const std::string layer = "model.layers.0.";
    Tensor x = embed(ids, w.at("model.embed_tokens.weight"));  // [len, 896]
    compare("embedding", x);
    Tensor normed = rms_norm(x, w.at(layer + "input_layernorm.weight"));  // [len, 896]
    compare("norm", normed);
    LayerCache empty;
    compare("attention", attention(normed, w, layer + "self_attn.", empty));
    // Give feed-forward the input Python gave its own, so this tests only feed-forward.
    Tensor ff_in = load_expected("feed_forward_in", x.rows, x.cols);  // [len, 896]
    compare("feed_forward", feed_forward(ff_in, w, layer + "mlp."));
    // The whole layer, using only our own numbers from token IDs to output.
    Cache cache;
    run_layer(x, w, 0, cache);
    compare("layer_0", x);
}

void check_model() {
    Weights w = load_weights(model_path());
    std::vector<int> ids = load_answers()[0].prompt;
    Cache cache;
    Tensor x = embed(ids, w.at("model.embed_tokens.weight"));  // [len, 896]
    for (int n = 0; n < LAYERS; n++) {
        run_layer(x, w, n, cache);
        compare("layer_" + std::to_string(n), x);
    }
    Tensor scores = score(x, w);  // [len, 151936]
    compare("scores", scores);

    Tensor python = load_expected("scores", scores.rows, scores.cols);
    int same = 0;
    for (int64_t t = 0; t < scores.rows; t++) same += best(scores, t) == best(python, t);
    std::printf("same top token as Python after %d of %lld prompt tokens\n", same, (long long)scores.rows);

    Cache fresh;
    int next = best(run_model(ids, w, fresh), 0);
    std::printf("next token: %d, Python: %d\n", next, best(python, python.rows - 1));
    if (same != scores.rows || next != best(python, python.rows - 1)) throw std::runtime_error("top tokens differ");
}

void check_generate() {
    Weights w = load_weights(model_path());
    for (const Answer& answer : load_answers()) {
        bool with_cache = generate(answer.prompt, w, true) == answer.output;

        // Cache off. Tokens never see the future, so one pass from an empty cache over the prompt
        // plus the expected answer shows what every step would have picked.
        std::vector<int> all = answer.prompt;
        all.insert(all.end(), answer.output.begin(), answer.output.end() - 1);
        Cache cache;
        Tensor x = embed(all, w.at("model.embed_tokens.weight"));  // [prompt + output - 1, 896]
        for (int n = 0; n < LAYERS; n++) run_layer(x, w, n, cache);
        Tensor scores = score(take_rows(x, answer.prompt.size() - 1, answer.output.size()), w);  // [output, 151936]
        bool cache_off = true;
        for (size_t i = 0; i < answer.output.size(); i++) cache_off &= best(scores, i) == answer.output[i];

        std::printf("%3zu prompt tokens, %2zu new: with cache match=%s, cache off match=%s\n", answer.prompt.size(),
                    answer.output.size(), with_cache ? "yes" : "NO", cache_off ? "yes" : "NO");
        std::fflush(stdout);
        if (!with_cache || !cache_off) throw std::runtime_error("tokens differ from reference.json");
    }
}

// Time writing the answers to the short and the long prompt. generate(prompt, step_ms) does the work.
template <typename F>
void time_answers(const char* name, int runs, F generate) {
    auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    std::vector<Answer> answers = load_answers();
    for (const Answer& answer : {answers[0], answers[3]}) {
        std::vector<double> total, first, later;
        for (int r = 0; r < runs; r++) {
            std::vector<double> steps;
            if (generate(answer.prompt, &steps) != answer.output) throw std::runtime_error("wrong tokens");
            double sum = 0;
            for (double ms : steps) sum += ms;
            total.push_back(sum);
            first.push_back(steps[0]);
            later.insert(later.end(), steps.begin() + 1, steps.end());
        }
        std::printf("%s, %3zu prompt tokens, %zu new, median of %d runs: total %.2f s, first step %.0f ms, "
                    "later steps %.1f ms\n", name, answer.prompt.size(), answer.output.size(), runs,
                    median(total) / 1000, median(first), median(later));
        std::fflush(stdout);
    }
}

void benchmark() {
    Weights w = load_weights(model_path());
    time_answers("CPU, one thread", 3, [&](const std::vector<int>& prompt, std::vector<double>* step_ms) {
        return generate(prompt, w, true, step_ms);
    });
}

// ---- Stage 4: many agents share one cache memory, cut into equal blocks.

const int BLOCK_TOKENS = 16;
// One block holds 16 tokens for every layer, keys and values, at 2 bytes per number: 192 KiB.
const int64_t BLOCK_BYTES = int64_t(BLOCK_TOKENS) * LAYERS * 2 * KV_SIZE * sizeof(uint16_t);

int blocks_needed(int tokens) { return (tokens + BLOCK_TOKENS - 1) / BLOCK_TOKENS; }  // rounded up

// Keeps track of which blocks are free. It deals only in block numbers and never touches the memory.
// Each agent keeps the list of the blocks it holds, in token order: tokens 0-15 are in the first.
struct BlockPool {
    std::vector<int> free;     // the numbers of the free blocks; we take from the end
    std::vector<bool> in_use;  // [blocks], to catch a block being given back twice

    explicit BlockPool(int blocks) : in_use(blocks, false) {
        for (int b = blocks - 1; b >= 0; b--) free.push_back(b);  // so block 0 is taken first
    }

    // Move `count` free blocks to the end of an agent's list. If there aren't enough, take none.
    bool take(int count, std::vector<int>& blocks) {
        if (count > int(free.size())) return false;
        for (int i = 0; i < count; i++) {
            int b = free.back();
            free.pop_back();
            in_use[b] = true;
            blocks.push_back(b);
        }
        return true;
    }

    // Free all of an agent's blocks.
    void give_back(std::vector<int>& blocks) {
        for (int b : blocks) {
            if (!in_use[b]) throw std::runtime_error("block " + std::to_string(b) + " was given back twice");
            in_use[b] = false;
            free.push_back(b);
        }
        blocks.clear();
    }
};

// Where a token's 128 keys (or values) for one layer start, counted in numbers from the start of the
// cache memory. The memory is [block, layer, keys or values, 16 tokens, 128].
const int64_t BLOCK_NUMBERS = BLOCK_BYTES / sizeof(uint16_t);  // 98,304
int64_t cache_row(const std::vector<int>& blocks, int layer, bool values, int token) {
    int64_t block = blocks[token / BLOCK_TOKENS];  // which block, from the agent's own list
    int row = token % BLOCK_TOKENS;                // which of its 16 rows
    return block * BLOCK_NUMBERS + ((layer * 2 + values) * BLOCK_TOKENS + row) * KV_SIZE;
}

void must(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("failed: ") + what);
}

void check_blocks() {
    // A pool small enough to follow by hand.
    BlockPool pool(8);
    std::vector<int> a, b, c;
    auto show = [&](const char* what) {
        std::printf("%-34s", what);
        for (auto& [name, blocks] : {std::pair{"A", &a}, {"B", &b}, {"C", &c}, {"free", &pool.free}}) {
            std::string list;
            for (int block : *blocks) list += " " + std::to_string(block);
            std::printf(" %s:%-*s", name, name[0] == 'f' ? 0 : 12, list.c_str());
        }
        std::printf("\n");
    };
    show("start");
    must(pool.take(blocks_needed(40), a), "A fits");
    show("A takes 40 tokens = 3 blocks");
    must(pool.take(blocks_needed(33), b), "B fits");
    show("B takes 33 tokens = 3 blocks");
    must(!pool.take(blocks_needed(80), c) && c.empty() && pool.free.size() == 2, "C is refused and takes nothing");
    show("C wants 80 tokens = 5, refused");
    pool.give_back(a);
    show("A is done");
    must(pool.take(blocks_needed(80), c) && pool.free.empty(), "C fits");
    show("C tries again");

    std::vector<int> stale = b;
    pool.give_back(b);
    bool caught = false;
    try { pool.give_back(stale); } catch (const std::runtime_error&) { caught = true; }
    must(caught, "giving blocks back twice is caught");

    // The real size, with agents coming and going at random. After every step, count the holders of
    // each block from scratch: it must be exactly one, either an agent or the free list.
    const int blocks = int((int64_t(2) << 30) / BLOCK_BYTES);
    must(blocks == 10922, "2 GiB is 10,922 blocks");
    BlockPool big(blocks);
    std::vector<std::vector<int>> agents(60);
    std::srand(1);
    int taken = 0, refused = 0, freed = 0;
    for (int step = 0; step < 5000; step++) {
        std::vector<int>& agent = agents[std::rand() % agents.size()];
        size_t free_before = big.free.size();
        if (agent.empty()) {
            int count = blocks_needed(1 + std::rand() % 16000);
            bool ok = big.take(count, agent);
            must(ok == (size_t(count) <= free_before), "refused only when there are too few free blocks");
            must(agent.size() == size_t(ok ? count : 0), "got all the blocks or none");
            (ok ? taken : refused)++;
        } else {
            big.give_back(agent);
            freed++;
        }
        std::vector<int> holders(blocks, 0);
        for (int block : big.free) holders[block]++;
        for (auto& held : agents) for (int block : held) holders[block]++;
        for (int count : holders) must(count == 1, "every block has exactly one holder");
    }
    must(taken > 0 && refused > 0 && freed > 0, "the random run tried every case");
    for (auto& agent : agents) big.give_back(agent);
    must(int(big.free.size()) == blocks, "every block came back");
    std::printf("\n%d blocks of %lld KiB: 5000 random steps (%d taken, %d refused, %d freed), all blocks accounted for\n",
                blocks, (long long)(BLOCK_BYTES / 1024), taken, refused, freed);
}

// Two agents whose blocks are out of order fill a whole pool. If the rule is right, every number in
// the memory is written exactly once, and each agent reads back what it wrote.
void check_cache_rows() {
    BlockPool pool(8);
    std::vector<int> a, b, c;
    must(pool.take(3, a) && pool.take(3, b), "A and B fit");
    pool.give_back(a);
    must(pool.take(5, c), "C fits");  // C holds 2 1 0 6 7, as in check_blocks
    must(cache_row(c, 0, false, 20) == 1 * BLOCK_NUMBERS + 4 * KV_SIZE, "C's token 20 is in block 1, row 4");

    std::vector<int> memory(8 * BLOCK_NUMBERS, -1);  // -1 = never written
    for (bool writing : {true, false}) {
        int next = 0;  // a different number for every place, so any mix-up shows
        for (auto* blocks : {&b, &c})
            for (int token = 0; token < int(blocks->size()) * BLOCK_TOKENS; token++)
                for (int layer = 0; layer < LAYERS; layer++)
                    for (bool values : {false, true}) {
                        int64_t start = cache_row(*blocks, layer, values, token);
                        must(start >= 0 && start + KV_SIZE <= int64_t(memory.size()), "the row is inside the memory");
                        for (int i = 0; i < KV_SIZE; i++, next++) {
                            if (writing) {
                                must(memory[start + i] == -1, "no two rows overlap");
                                memory[start + i] = next;
                            } else must(memory[start + i] == next, "reads back what was written");
                        }
                    }
    }
    for (int number : memory) must(number != -1, "no space is left unused");
    std::printf("\nC's blocks:");
    for (int block : c) std::printf(" %d", block);
    std::printf("\n");
    for (int token : {0, 15, 16, 20, 79})
        std::printf("C's token %2d: list place %d -> block %d, row %2d, layer 0 keys start at number %lld\n", token,
                    token / BLOCK_TOKENS, c[token / BLOCK_TOKENS], token % BLOCK_TOKENS, (long long)cache_row(c, 0, false, token));
    std::printf("all %zu numbers written once and read back correctly\n", memory.size());
}

#ifdef GPU
// Defined in kernels.cu. Every pointer here except the `cpu` ones is an address in GPU memory.
// uint16_t* points at 2-byte numbers: the big weights and the KV cache. Everything else is float.
float* gpu_alloc(size_t count);
uint16_t* gpu_alloc_half(size_t count);
int* gpu_alloc_ints(size_t count);
void gpu_upload_ints(int* gpu, const int* cpu, size_t count);
void gpu_free(void* address);
void gpu_to_half(uint16_t* out, const float* x, int count);
void gpu_to_float(float* out, const uint16_t* x, int count);
void gpu_upload(float* gpu, const float* cpu, size_t count);
void gpu_download(float* cpu, const float* gpu, size_t count);
void gpu_wait();
std::string gpu_name();
void gpu_matmul(float* out, const float* x, const uint16_t* w, int len, int input, int output);  // picks one of:
void gpu_matmul_split(float* out, const float* x, const uint16_t* w, int len, int input, int output);
void gpu_matmul_tiled(float* out, const float* x, const uint16_t* w, int len, int input, int output);
void gpu_add(float* x, const float* change, int count);
void gpu_add_bias(float* x, const float* bias, int len, int cols);
void gpu_gate(float* up, const float* gate, int count);
void gpu_norm(float* out, const float* x, const float* weight, int len);
void gpu_rotate(float* x, const float* speeds, const int* positions, int len, int heads);
void gpu_save_rows(uint16_t* cache, const float* rows, const int* blocks, const int* starts, const int* positions, int len);
void gpu_attend_simple(float* blend, const float* q, const uint16_t* k, const uint16_t* v, const int* blocks,
                       const int* starts, const int* positions, int len, int total);
void gpu_attend_tiled(float* blend, const float* q, const uint16_t* k, const uint16_t* v, const int* blocks,
                      int len, int first_position);

float* upload(const Tensor& t) {
    float* gpu = gpu_alloc(t.data.size());
    gpu_upload(gpu, t.data.data(), t.data.size());
    return gpu;
}

// Upload as 2-byte numbers. The GPU does the rounding.
uint16_t* upload_half(const Tensor& t) {
    float* wide = upload(t);
    uint16_t* gpu = gpu_alloc_half(t.data.size());
    gpu_to_half(gpu, wide, int(t.data.size()));
    gpu_wait();
    gpu_free(wide);
    return gpu;
}

// Swap rows and columns: [output, input] -> [input, output]. The GPU wants its weights this way.
Tensor flip(const Tensor& t) {
    Tensor out{t.cols, t.rows, std::vector<float>(t.data.size())};
    for (int64_t r = 0; r < t.rows; r++)
        for (int64_t c = 0; c < t.cols; c++) out.data[c * t.rows + r] = t.data[r * t.cols + c];
    return out;
}

void check_gpu_matmul() {
    Weights weights = load_weights(model_path());
    const int runs = 5;
    std::printf("%s, median of %d runs, copies not included\n", gpu_name().c_str(), runs);
    for (const char* name : {"up_proj", "down_proj"}) {  // widen 896 to 4,864, and shrink back
        const Tensor& w = weights.at(std::string("model.layers.0.mlp.") + name + ".weight");  // [output, input]
        uint16_t* gpu_w = upload_half(flip(w));  // once; the copy is not timed
        for (int len : {1, 4, 8, 39, 337}) {     // from one generated token up to a long prompt
            // Real numbers as input: the embedding table, cut into rows of the right width.
            const Tensor& table = weights.at("model.embed_tokens.weight");
            Tensor x{len, w.cols, std::vector<float>(table.data.begin(), table.data.begin() + len * w.cols)};
            Tensor cpu, gpu{len, w.rows, std::vector<float>(len * w.rows)};  // [len, output]
            double cpu_ms = median_ms(runs, [&] { cpu = matmul(x, w); });
            std::printf("%-9s %3d tokens: CPU, one thread %8.3f ms\n", name, len, cpu_ms);

            float *gpu_x = upload(x), *gpu_out = gpu_alloc(gpu.data.size());
            auto test = [&](const char* version, auto multiply) {
                auto work = [&] {
                    multiply(gpu_out, gpu_x, gpu_w, len, w.cols, w.rows);
                    gpu_wait();
                };
                work();  // warm up, not timed
                double ms = median_ms(runs, work);
                gpu_download(gpu.data.data(), gpu_out, gpu.data.size());
                float worst = worst_gap(gpu, cpu);
                std::printf("  GPU, %-6s %8.3f ms, %5.1fx the CPU, worst token off by %.1e\n", version, ms, cpu_ms / ms, worst);
                if (worst > 1e-4f) throw std::runtime_error("GPU matmul does not match the CPU");
            };
            test("split", gpu_matmul_split);
            test("tiled", gpu_matmul_tiled);
            gpu_free(gpu_x);
            gpu_free(gpu_out);
        }
        gpu_free(gpu_w);
    }
}

// What the CPU remembers about one agent's KV cache. The numbers themselves are in GPU memory.
struct AgentCache {
    std::vector<int> blocks;  // the blocks it holds, in token order
    int cached = 0;           // how many tokens are saved in them
};

// The cache memory on the GPU, shared by all agents. The free list is shuffled at the start, so that
// blocks are handed out of order, as they will be once agents come and go.
struct GpuCache {
    BlockPool pool;
    uint16_t* memory;  // [blocks, 24 layers, keys or values, 16 tokens, 128]

    explicit GpuCache(int blocks) : pool(blocks) {
        memory = gpu_alloc_half(blocks * BLOCK_NUMBERS);
        std::shuffle(pool.free.begin(), pool.free.end(), std::mt19937(1));
    }

    // One layer's keys (or values) in block 0. The kernels find the other blocks from here.
    uint16_t* layer(int n, bool values) const { return memory + (n * 2 + values) * BLOCK_TOKENS * KV_SIZE; }

    // Copy an agent's first `tokens` rows back to the CPU, finding them with the CPU's cache_row.
    Tensor read_back(const AgentCache& agent, int n, bool values, int tokens) const {
        size_t count = pool.in_use.size() * BLOCK_NUMBERS;
        float* wide = gpu_alloc(count);
        gpu_to_float(wide, memory, int(count));
        std::vector<float> all(count);
        gpu_download(all.data(), wide, count);
        gpu_free(wide);
        Tensor out{tokens, KV_SIZE, {}};  // [tokens, 128]
        for (int t = 0; t < tokens; t++) {
            auto row = all.begin() + cache_row(agent.blocks, n, values, t);
            out.data.insert(out.data.end(), row, row + KV_SIZE);
        }
        return out;
    }
};

// One agent's part of a step: its next `len` tokens.
struct Turn {
    AgentCache* agent;
    int len;
};

// Tells the GPU whose row is whose. Every turn's tokens are stacked into one grid, and each row has a
// position in its agent's text, and the place where its agent's list starts in `blocks`.
struct GpuBatch {
    int max_rows, max_blocks;
    int *positions, *starts, *blocks;  // in GPU memory, one after another: [max rows], [max rows], [max blocks]
    int len = 0;                       // rows in this step
    int total = 0;                     // the most tokens any row looks at
    int first_position = 0;            // of the first row
    bool one_agent = false;

    GpuBatch(int max_rows, int max_blocks) : max_rows(max_rows), max_blocks(max_blocks) {
        positions = gpu_alloc_ints(size_t(2) * max_rows + max_blocks);
        starts = positions + max_rows;
        blocks = starts + max_rows;
    }

    void fill(const std::vector<Turn>& turns) {
        std::vector<int> lists(2 * max_rows);  // the same layout as on the GPU
        len = total = 0;
        one_agent = turns.size() == 1;
        first_position = turns.at(0).agent->cached;
        for (const Turn& turn : turns) {
            const AgentCache& agent = *turn.agent;
            int end = agent.cached + turn.len;
            must(len + turn.len <= max_rows, "the batch has room for these rows");
            must(blocks_needed(end) <= int(agent.blocks.size()), "the agent has blocks for its new tokens");
            for (int position = agent.cached; position < end; position++, len++) {
                lists[len] = position;
                lists[max_rows + len] = int(lists.size()) - 2 * max_rows;
            }
            lists.insert(lists.end(), agent.blocks.begin(), agent.blocks.end());
            total = std::max(total, end);
        }
        must(int(lists.size()) <= 2 * max_rows + max_blocks, "the batch has room for these block lists");
        gpu_upload_ints(positions, lists.data(), lists.size());
    }
};

void check_gpu_attend() {
    Weights w = load_weights(model_path());
    const int runs = 5;
    std::printf("%s, GPU: median of %d runs, copies not included. CPU: one thread, one run\n", gpu_name().c_str(), runs);
    // Layer 0's real queries, keys and values, for 4,000 rows of the embedding table.
    const int most = 4000;
    Tensor x = rms_norm(take_rows(w.at("model.embed_tokens.weight"), 2610, most),  // [4000, 896]
                        w.at("model.layers.0.input_layernorm.weight"));
    Tensor all_q = project(x, w, "model.layers.0.self_attn.q_proj");  // [4000, 896]
    Tensor all_k = project(x, w, "model.layers.0.self_attn.k_proj");  // [4000, 128]
    Tensor all_v = project(x, w, "model.layers.0.self_attn.v_proj");  // [4000, 128]
    rotate(all_q, 0);
    rotate(all_k, 0);
    round_to_half(all_k);  // so the CPU works from the same 2-byte cache
    round_to_half(all_v);
    GpuCache cache(2 * blocks_needed(most));
    GpuBatch batch(most, blocks_needed(most));
    AgentCache agent;
    must(cache.pool.take(blocks_needed(most), agent.blocks), "the agent fits");
    batch.fill({{&agent, most}});
    float *wide_k = upload(all_k), *wide_v = upload(all_v);
    gpu_save_rows(cache.layer(0, false), wide_k, batch.blocks, batch.starts, batch.positions, most);
    gpu_save_rows(cache.layer(0, true), wide_v, batch.blocks, batch.starts, batch.positions, most);
    gpu_wait();
    gpu_free(wide_k);
    gpu_free(wide_v);
    must(cache.read_back(agent, 0, false, most).data == all_k.data, "the keys are where cache_row says");
    must(cache.read_back(agent, 0, true, most).data == all_v.data, "the values are where cache_row says");

    struct Case { int cached, len; };
    // One new token; prompts from short to agent-sized; and 50 tokens of tool output on a held cache.
    for (Case c : {Case{336, 1}, Case{3999, 1}, Case{0, 8}, Case{0, 39}, Case{0, 337}, Case{0, 4000}, Case{3950, 50}}) {
        Tensor q = take_rows(all_q, c.cached, c.len);  // [len, 896]
        Tensor k = take_rows(all_k, 0, c.cached + c.len), v = take_rows(all_v, 0, c.cached + c.len);  // [total, 128]
        double start = now_ms();
        Tensor cpu = attend(q, k, v, c.cached);  // [len, 896]
        double cpu_ms = now_ms() - start;
        std::printf("%4d cached, %4d new: CPU %9.3f ms\n", c.cached, c.len, cpu_ms);

        Tensor gpu{c.len, HIDDEN, std::vector<float>(cpu.data.size())};
        float *gpu_q = upload(q), *gpu_out = gpu_alloc(gpu.data.size());
        auto test = [&](const char* name, auto attend_on_gpu) {
            auto work = [&] {
                attend_on_gpu(gpu_out, gpu_q, cache.layer(0, false), cache.layer(0, true));
                gpu_wait();
            };
            work();  // warm up, not timed
            double ms = median_ms(runs, work);
            gpu_download(gpu.data.data(), gpu_out, gpu.data.size());
            float worst = worst_gap(gpu, cpu);
            std::printf("  GPU, %-6s %9.3f ms, %6.1fx the CPU, worst token off by %.1e\n", name, ms, cpu_ms / ms, worst);
            std::fflush(stdout);
            if (worst > 1e-4f) throw std::runtime_error("GPU attention does not match the CPU");
        };
        agent.cached = c.cached;
        batch.fill({{&agent, c.len}});
        test("simple", [&](float* out, const float* q, const uint16_t* k, const uint16_t* v) {
            gpu_attend_simple(out, q, k, v, batch.blocks, batch.starts, batch.positions, batch.len, batch.total);
        });
        test("tiled", [&](float* out, const float* q, const uint16_t* k, const uint16_t* v) {
            gpu_attend_tiled(out, q, k, v, batch.blocks, batch.len, batch.first_position);
        });
        gpu_free(gpu_q);
        gpu_free(gpu_out);
    }
}

// One layer's weights in GPU memory. The multiply weights are 2-byte, flipped to [input, output].
struct GpuLayer {
    float *input_norm, *q_bias, *k_bias, *v_bias, *post_norm;
    uint16_t *q, *k, *v, *o, *gate, *up, *down;
};

GpuLayer upload_layer(const Weights& w, int n) {
    const std::string layer = "model.layers." + std::to_string(n) + ".";
    auto plain = [&](const char* name) { return upload(w.at(layer + name)); };
    auto flipped = [&](const char* name) { return upload_half(flip(w.at(layer + name))); };
    GpuLayer g;
    g.input_norm = plain("input_layernorm.weight");
    g.q = flipped("self_attn.q_proj.weight");
    g.q_bias = plain("self_attn.q_proj.bias");
    g.k = flipped("self_attn.k_proj.weight");
    g.k_bias = plain("self_attn.k_proj.bias");
    g.v = flipped("self_attn.v_proj.weight");
    g.v_bias = plain("self_attn.v_proj.bias");
    g.o = flipped("self_attn.o_proj.weight");
    g.post_norm = plain("post_attention_layernorm.weight");
    g.gate = flipped("mlp.gate_proj.weight");
    g.up = flipped("mlp.up_proj.weight");
    g.down = flipped("mlp.down_proj.weight");
    return g;
}

// Room for temporary results, reserved once and reused by every layer and every step.
struct GpuScratch {
    float *normed, *q, *kv, *blend, *change, *gate, *up, *speeds;
    explicit GpuScratch(int max_len) {
        normed = gpu_alloc(size_t(max_len) * HIDDEN);
        q = gpu_alloc(size_t(max_len) * HIDDEN);
        kv = gpu_alloc(size_t(max_len) * KV_SIZE);
        blend = gpu_alloc(size_t(max_len) * HIDDEN);
        change = gpu_alloc(size_t(max_len) * HIDDEN);
        gate = gpu_alloc(size_t(max_len) * FF_HIDDEN);
        up = gpu_alloc(size_t(max_len) * FF_HIDDEN);
        Tensor s{1, HEAD / 2, std::vector<float>(HEAD / 2)};
        for (int i = 0; i < HEAD / 2; i++) s.data[i] = rope_speed(i);
        speeds = upload(s);
    }
};

const int ATTEND_TILED_FROM = 8;  // new tokens; below this, most of a tile's work would be wasted

// The same steps as run_layer, for all the rows of a batch. x is [len, 896] in GPU memory and is updated in place.
void gpu_run_layer(float* x, const GpuLayer& w, int n, const GpuCache& cache, const GpuBatch& b, GpuScratch& s) {
    const int len = b.len;
    // Attention. New keys and values are worked out in float, then saved as 2-byte numbers in
    // each agent's own blocks.
    uint16_t *keys = cache.layer(n, false), *values = cache.layer(n, true);
    gpu_norm(s.normed, x, w.input_norm, len);                 // [len, 896]
    gpu_matmul(s.q, s.normed, w.q, len, HIDDEN, HIDDEN);      // [len, 896] -> [len, 14 * 64]
    gpu_add_bias(s.q, w.q_bias, len, HIDDEN);
    gpu_rotate(s.q, s.speeds, b.positions, len, HEADS);
    gpu_matmul(s.kv, s.normed, w.k, len, HIDDEN, KV_SIZE);    // [len, 896] -> [len, 2 * 64]
    gpu_add_bias(s.kv, w.k_bias, len, KV_SIZE);
    gpu_rotate(s.kv, s.speeds, b.positions, len, KV_HEADS);
    gpu_save_rows(keys, s.kv, b.blocks, b.starts, b.positions, len);
    gpu_matmul(s.kv, s.normed, w.v, len, HIDDEN, KV_SIZE);    // [len, 896] -> [len, 2 * 64]
    gpu_add_bias(s.kv, w.v_bias, len, KV_SIZE);
    gpu_save_rows(values, s.kv, b.blocks, b.starts, b.positions, len);
    // The tiled version shares fetched keys between 32 rows, so they must all be the same agent's.
    if (b.one_agent && len >= ATTEND_TILED_FROM)
        gpu_attend_tiled(s.blend, s.q, keys, values, b.blocks, len, b.first_position);  // [len, 14 * 64]
    else
        gpu_attend_simple(s.blend, s.q, keys, values, b.blocks, b.starts, b.positions, len, b.total);  // [len, 14 * 64]
    gpu_matmul(s.change, s.blend, w.o, len, HIDDEN, HIDDEN);  // [len, 896] -> [len, 896]
    gpu_add(x, s.change, len * HIDDEN);

    // Feed-forward.
    gpu_norm(s.normed, x, w.post_norm, len);                       // [len, 896]
    gpu_matmul(s.gate, s.normed, w.gate, len, HIDDEN, FF_HIDDEN);  // [len, 896] -> [len, 4864]
    gpu_matmul(s.up, s.normed, w.up, len, HIDDEN, FF_HIDDEN);      // [len, 896] -> [len, 4864]
    gpu_gate(s.up, s.gate, len * FF_HIDDEN);
    gpu_matmul(s.change, s.up, w.down, len, FF_HIDDEN, HIDDEN);    // [len, 4864] -> [len, 896]
    gpu_add(x, s.change, len * HIDDEN);
}

void check_gpu_layer() {
    Weights w = load_weights(model_path());
    const int runs = 5, prompt = 337;
    GpuLayer layer = upload_layer(w, 0);
    GpuScratch scratch(prompt);
    GpuCache gpu_cache(2 * blocks_needed(prompt + 1));
    GpuBatch batch(prompt, blocks_needed(prompt + 1));
    AgentCache agent;
    must(gpu_cache.pool.take(blocks_needed(prompt + 1), agent.blocks), "the agent fits");
    float* gpu_x = gpu_alloc(prompt * HIDDEN);
    Cache cache;  // the CPU's
    cache.layers[0].two_byte = true;
    std::printf("%s, layer 0, median of %d runs, copies not included\n", gpu_name().c_str(), runs);

    auto must_match = [](const char* name, const Tensor& cpu, const Tensor& gpu, float limit) {
        float worst = worst_gap(gpu, cpu);
        std::printf("  %-7s worst token off by %.1e\n", name, worst);
        if (worst > limit) throw std::runtime_error(std::string("GPU layer does not match the CPU: ") + name);
    };
    // Neighbouring 2-byte numbers are up to 1/1024 apart. When the CPU and GPU differ in the last digit
    // of a float, they can round to different neighbours, so allow the cache one such step.
    const float limit = 1e-4f, cache_limit = 1e-3f;
    struct Case { int cached, len; };
    for (Case c : {Case{0, prompt}, Case{prompt, 1}}) {  // the prompt, then one token using its cache
        Tensor input = take_rows(w.at("model.embed_tokens.weight"), 2610 + c.cached, c.len), cpu_x;  // [len, 896]
        agent.cached = c.cached;
        batch.fill({{&agent, c.len}});
        const Cache before = cache;
        std::vector<double> cpu_ms, gpu_ms;
        for (int r = 0; r < runs; r++) {
            cache = before;
            cpu_x = input;
            double start = now_ms();
            run_layer(cpu_x, w, 0, cache);
            cpu_ms.push_back(now_ms() - start);
        }
        for (int r = 0; r <= runs; r++) {
            gpu_upload(gpu_x, input.data.data(), input.data.size());
            gpu_wait();
            double start = now_ms();
            gpu_run_layer(gpu_x, layer, 0, gpu_cache, batch, scratch);
            gpu_wait();
            if (r > 0) gpu_ms.push_back(now_ms() - start);  // the first is a warm-up
        }
        std::sort(cpu_ms.begin(), cpu_ms.end());
        std::sort(gpu_ms.begin(), gpu_ms.end());
        double cpu = cpu_ms[runs / 2], gpu = gpu_ms[runs / 2];
        std::printf("%3d cached, %3d new: CPU, one thread %8.2f ms, GPU %6.2f ms, %.1fx faster\n", c.cached, c.len,
                    cpu, gpu, cpu / gpu);
        Tensor output{c.len, HIDDEN, std::vector<float>(cpu_x.data.size())};
        gpu_download(output.data.data(), gpu_x, output.data.size());
        must_match("output", cpu_x, output, limit);
        must_match("keys", cache.layers[0].k, gpu_cache.read_back(agent, 0, false, c.cached + c.len), cache_limit);
        must_match("values", cache.layers[0].v, gpu_cache.read_back(agent, 0, true, c.cached + c.len), cache_limit);
    }
}

// The whole model in GPU memory, with working space and the KV cache that all agents share.
struct GpuModel {
    const Weights& cpu;  // the embedding lookup stays on the CPU
    GpuLayer layers[LAYERS];
    GpuCache cache;
    GpuBatch batch;
    float *final_norm, *x, *scores;
    uint16_t* score_weights;
    GpuScratch scratch;

    // max_rows is the most new tokens in one step, over all agents.
    GpuModel(const Weights& w, int max_rows, int cache_blocks)
        : cpu(w), cache(cache_blocks), batch(max_rows, cache_blocks), scratch(max_rows) {
        for (int n = 0; n < LAYERS; n++) layers[n] = upload_layer(w, n);
        final_norm = upload(w.at("model.norm.weight"));
        score_weights = upload_half(flip(w.at("model.embed_tokens.weight")));  // [896, 151936]
        x = gpu_alloc(size_t(max_rows) * HIDDEN);
        scores = gpu_alloc(size_t(MAX_NEW_TOKENS) * VOCAB);
    }

    // One step for one or more agents. ids holds every turn's new tokens, one turn after another.
    // Runs them through all 24 layers and scores the last `rows` tokens of each turn:
    // [turns * rows, 151936].
    Tensor run(const std::vector<Turn>& turns, const std::vector<int>& ids, int rows = 1) {
        batch.fill(turns);
        int scored = int(turns.size()) * rows;
        must(int(ids.size()) == batch.len, "every row has a token");
        must(scored <= MAX_NEW_TOKENS, "there is room for the scores");
        Tensor start = embed(ids, cpu.at("model.embed_tokens.weight"));  // [len, 896]
        gpu_upload(x, start.data.data(), start.data.size());
        for (int n = 0; n < LAYERS; n++) gpu_run_layer(x, layers[n], n, cache, batch, scratch);
        // Gather the last rows of each turn: [len, 896] -> [scored, 896]
        int end = 0;
        for (size_t i = 0; i < turns.size(); i++) {
            end += turns[i].len;
            gpu_norm(scratch.normed + i * rows * HIDDEN, x + size_t(end - rows) * HIDDEN, final_norm, rows);
            turns[i].agent->cached += turns[i].len;
        }
        gpu_matmul(scores, scratch.normed, score_weights, scored, HIDDEN, VOCAB);  // [scored, 151936]
        Tensor out{scored, VOCAB, std::vector<float>(size_t(scored) * VOCAB)};
        gpu_download(out.data.data(), scores, out.data.size());  // this also waits for the GPU to finish
        return out;
    }
};

// Greedy generation for several agents at once. Every step gives each running agent one new token.
// With join_every = 0, each prompt first runs by itself, then all agents continue together. Otherwise
// agent i joins at step i * join_every, with its prompt in the same batch as the others' new tokens.
std::vector<std::vector<int>> gpu_generate_together(GpuModel& model, const std::vector<std::vector<int>>& prompts,
                                                    int join_every, std::vector<double>* step_ms = nullptr) {
    struct Agent {
        AgentCache cache;
        std::vector<int> to_run, output;
        bool done = false;
    };
    std::vector<Agent> agents(prompts.size());
    for (size_t i = 0; i < prompts.size(); i++) {
        agents[i].to_run = prompts[i];
        must(model.cache.pool.take(blocks_needed(int(prompts[i].size()) + MAX_NEW_TOKENS), agents[i].cache.blocks),
             "every agent fits");
    }
    auto step = [&](const std::vector<Agent*>& running) {
        double start = now_ms();
        std::vector<Turn> turns;
        std::vector<int> ids;
        for (Agent* a : running) {
            turns.push_back({&a->cache, int(a->to_run.size())});
            ids.insert(ids.end(), a->to_run.begin(), a->to_run.end());
        }
        Tensor scores = model.run(turns, ids);  // [running, 151936]
        for (size_t i = 0; i < running.size(); i++) {
            Agent& a = *running[i];
            int next = best(scores, i);
            a.output.push_back(next);
            a.to_run = {next};
            a.done = next == END_TOKENS[0] || next == END_TOKENS[1] || int(a.output.size()) == MAX_NEW_TOKENS;
            if (a.done) model.cache.pool.give_back(a.cache.blocks);
        }
        if (step_ms) step_ms->push_back(now_ms() - start);
    };

    if (join_every == 0)
        for (Agent& a : agents) step({&a});
    for (size_t now = 0;; now++) {
        std::vector<Agent*> running;
        bool waiting = false;
        for (size_t i = 0; i < agents.size(); i++) {
            if (now < i * join_every) waiting = true;
            else if (!agents[i].done) running.push_back(&agents[i]);
        }
        if (!running.empty()) step(running);
        else if (!waiting) break;
    }
    std::vector<std::vector<int>> outputs;
    for (Agent& a : agents) outputs.push_back(a.output);
    return outputs;
}

std::vector<int> gpu_generate(GpuModel& model, const std::vector<int>& prompt, std::vector<double>* step_ms = nullptr) {
    return gpu_generate_together(model, {prompt}, 0, step_ms)[0];
}

const int TEST_ROWS = 512;     // enough for our longest prompt plus its answer
const int TEST_BLOCKS = 1024;  // 192 MiB of cache memory

void check_gpu_generate() {
    Weights w = load_weights(model_path());
    GpuModel model(w, TEST_ROWS, TEST_BLOCKS);
    std::printf("%s, one agent at a time\n", gpu_name().c_str());
    for (const Answer& answer : load_answers()) {
        bool with_cache = gpu_generate(model, answer.prompt) == answer.output;

        // Cache off, in one pass from position 0, as in check_generate.
        std::vector<int> all = answer.prompt;
        all.insert(all.end(), answer.output.begin(), answer.output.end() - 1);
        AgentCache fresh;
        must(model.cache.pool.take(blocks_needed(int(all.size())), fresh.blocks), "the agent fits");
        Tensor scores = model.run({{&fresh, int(all.size())}}, all, int(answer.output.size()));  // [output, 151936]
        model.cache.pool.give_back(fresh.blocks);
        bool cache_off = true;
        float closest = INFINITY;  // the smallest lead of the right token over the best other one
        for (size_t i = 0; i < answer.output.size(); i++) {
            cache_off &= best(scores, i) == answer.output[i];
            float right = scores.data[i * VOCAB + answer.output[i]], other = -INFINITY;
            for (int id = 0; id < VOCAB; id++)
                if (id != answer.output[i]) other = std::max(other, scores.data[i * VOCAB + id]);
            closest = std::min(closest, right - other);
        }
        std::printf("%3zu prompt tokens, %2zu new: with cache match=%s, cache off match=%s, closest call %.4f\n",
                    answer.prompt.size(), answer.output.size(), with_cache ? "yes" : "NO", cache_off ? "yes" : "NO",
                    closest);
        std::fflush(stdout);
        if (!with_cache || !cache_off) throw std::runtime_error("tokens differ from reference.json");
    }
}

void gpu_benchmark() {
    Weights w = load_weights(model_path());
    GpuModel model(w, TEST_ROWS, TEST_BLOCKS);
    gpu_generate(model, load_answers()[1].prompt);  // warm up, not timed
    time_answers(gpu_name().c_str(), 5, [&](const std::vector<int>& prompt, std::vector<double>* step_ms) {
        return gpu_generate(model, prompt, step_ms);
    });
}

// Many agents at once must write exactly what each writes alone.
void check_gpu_batch() {
    Weights w = load_weights(model_path());
    GpuModel model(w, TEST_ROWS, TEST_BLOCKS);
    std::printf("%s, agents run together\n", gpu_name().c_str());
    std::vector<Answer> answers = load_answers();
    auto test = [&](const char* name, int copies, int join_every) {
        std::vector<std::vector<int>> prompts;
        for (int i = 0; i < copies; i++)
            for (const Answer& answer : answers) prompts.push_back(answer.prompt);
        std::vector<std::vector<int>> outputs = gpu_generate_together(model, prompts, join_every);
        int right = 0;
        for (size_t i = 0; i < outputs.size(); i++) right += outputs[i] == answers[i % answers.size()].output;
        std::printf("%-46s %2d of %2zu agents match\n", name, right, outputs.size());
        std::fflush(stdout);
        must(right == int(outputs.size()), "every agent writes the same text as alone");
        must(model.cache.pool.free.size() == model.cache.pool.in_use.size(), "every block came back");
    };
    test("4 agents, prompts first", 1, 0);
    test("4 agents, joining 5 steps apart", 1, 5);
    test("16 agents, prompts first", 4, 0);
}

// How long a step takes as more agents share it.
void gpu_batch_benchmark() {
    Weights w = load_weights(model_path());
    GpuModel model(w, TEST_ROWS, TEST_BLOCKS);
    std::vector<Answer> answers = load_answers();
    const int kinds[] = {0, 2, 3};  // the answers of 49 tokens or more
    const int steps = 48;           // so every agent is still running in all of these
    gpu_generate(model, answers[0].prompt);  // warm up, not timed
    std::printf("%s, one new token per agent per step, median of %d steps\n", gpu_name().c_str(), steps);
    double alone = 0;
    for (int agents : {1, 2, 4, 8, 16, 32}) {
        std::vector<std::vector<int>> prompts;
        for (int i = 0; i < agents; i++) prompts.push_back(answers[kinds[i % 3]].prompt);
        std::vector<double> ms;
        std::vector<std::vector<int>> outputs = gpu_generate_together(model, prompts, 0, &ms);
        for (int i = 0; i < agents; i++) must(outputs[i] == answers[kinds[i % 3]].output, "same text as alone");
        ms = std::vector<double>(ms.begin() + agents, ms.begin() + agents + steps);  // skip the prompts
        std::sort(ms.begin(), ms.end());
        double step = ms[steps / 2], per_second = agents * 1000 / step;
        if (agents == 1) alone = per_second;
        std::printf("%2d agents: %6.1f ms per step, %6.0f tokens per second, %4.1fx one agent\n", agents, step,
                    per_second, per_second / alone);
        std::fflush(stdout);
    }
}
#endif

int main(int argc, char** argv) {
    std::string command = argc == 2 ? argv[1] : "";
    try {
        if (command == "weights") show_weights();
        else if (command == "matmul") time_matmul();
        else if (command == "layer") check_layer();
        else if (command == "model") check_model();
        else if (command == "generate") check_generate();
        else if (command == "benchmark") benchmark();
        else if (command == "blocks") { check_blocks(); check_cache_rows(); }
#ifdef GPU
        else if (command == "gpu_matmul") check_gpu_matmul();
        else if (command == "gpu_attend") check_gpu_attend();
        else if (command == "gpu_layer") check_gpu_layer();
        else if (command == "gpu_generate") check_gpu_generate();
        else if (command == "gpu_benchmark") gpu_benchmark();
        else if (command == "gpu_batch") check_gpu_batch();
        else if (command == "gpu_batch_benchmark") gpu_batch_benchmark();
#endif
        else {
            std::fprintf(stderr, "usage: ./engine [weights | matmul | layer | model | generate | benchmark | blocks]\n"
                                 "built with -DGPU, also: [gpu_matmul | gpu_attend | gpu_layer | gpu_generate | gpu_benchmark |\n"
                                 "                         gpu_batch | gpu_batch_benchmark]\n");
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
