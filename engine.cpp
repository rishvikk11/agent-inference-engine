// Stage 2: the same model as prototype.py, in C++ on the CPU, with no PyTorch.
//
// Build: c++ -std=c++17 -O2 -Wall -Wextra engine.cpp -o engine
// Step 1, load the weights and print a few: ./engine weights

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

const int LAYERS = 24;
const int HIDDEN = 896;       // numbers per token between layers
const int FF_HIDDEN = 4864;   // numbers per token inside the feed-forward part
const int KV_SIZE = 128;      // 2 key/value heads x 64
const int VOCAB = 151936;

// A grid of numbers. Memory is one long line, so the grid is stored row after row:
// row r, column c is at data[r * cols + c].
struct Tensor {
    int64_t rows, cols;  // a plain list of numbers, like a bias, has rows = 1
    std::vector<float> data;
};

using Weights = std::map<std::string, Tensor>;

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

// Where Hugging Face saved the model, at the same pinned revision as prototype.py.
std::string model_path() {
    const char* home = std::getenv("HOME");
    return std::string(home ? home : ".") +
           "/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/"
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

int main(int argc, char** argv) {
    std::string command = argc == 2 ? argv[1] : "";
    try {
        if (command == "weights") show_weights();
        else { std::fprintf(stderr, "usage: ./engine weights\n"); return 1; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
