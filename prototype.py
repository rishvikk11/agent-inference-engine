"""Stage 1: generate text with Qwen2.5-0.5B, by hand.

Step 1: save the output of Hugging Face `transformers` as our answer key.
    .venv/bin/python prototype.py reference
Step 2: open the weights file and see what is inside.
    .venv/bin/python prototype.py weights
Step 3: build one layer by hand, checking each piece against `transformers`.
    .venv/bin/python prototype.py layer
Step 4: run all 24 layers and score the vocabulary, checking after every layer.
    .venv/bin/python prototype.py model
Steps 5 and 6: generate full answers without and with a KV cache, and compare with the answer key.
    .venv/bin/python prototype.py generate
Step 6: time both versions and save the numbers in results/.
    .venv/bin/python prototype.py benchmark
Stage 2: save our numbers at every point in the model, for engine.cpp to compare with.
    .venv/bin/python prototype.py export
"""
import json
import os
import statistics
import subprocess
import sys
import time

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb  # only to check ours

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"  # pinned so the answer key can't shift
PROMPTS = [
    "Explain what a GPU is in two sentences.",
    "What is 17 + 25? Reply with only the number.",
    "Write a Python function that reverses a string.",
    # A longer one, shaped like an agent reading the output of a tool.
    "You ran a tool that lists test results. Summarize which tests failed and why.\n" + "\n".join(
        f"test_{i:02d}: " + ("FAILED (timeout after 30 s)" if i % 7 == 3 else f"passed in {i * 13 % 50 + 5} ms")
        for i in range(24)),
]
MAX_NEW_TOKENS = 64
END_TOKENS = {151645, 151643}  # <|im_end|> and <|endoftext|>, from generation_config.json

# making the reference output for a given prompt using the qwen model weights and transformers library to do arithmetic for predicted output
def make_reference():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    # float32: slower and bigger than the 2-byte format, but less rounding error.
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    model.eval()

    answers = []
    for prompt in PROMPTS:
        # The chat template adds the markers that say who is speaking.
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer.encode(text, add_special_tokens=False)
        ids = torch.tensor([prompt_ids])  # [prompt_len] -> [1, prompt_len]

        with torch.no_grad():
            out = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,         # greedy: always take the highest score
                repetition_penalty=1.0,  # the model's default is 1.1, which changes greedy output
                temperature=None, top_p=None, top_k=None,  # sampling settings, unused when greedy
            )
        output_ids = out[0, len(prompt_ids):].tolist()  # [1, total_len] -> [new_len]
        answers.append({"prompt": prompt, "prompt_ids": prompt_ids, "output_ids": output_ids})
        print(f"--- {len(prompt_ids)} prompt tokens, {len(output_ids)} new tokens ---")
        print(tokenizer.decode(output_ids))

    with open("reference.json", "w") as f:
        json.dump({"model": MODEL, "revision": REVISION, "answers": answers}, f, indent=2)


def load_answers():
    with open("reference.json") as f:
        return json.load(f)["answers"]


def load_weights():
    """Return {name: tensor}. The file stores 2-byte numbers; we widen them to float32."""
    path = hf_hub_download(MODEL, "model.safetensors", revision=REVISION)
    return {name: t.to(torch.float32) for name, t in load_file(path).items()}


def show_weights():
    weights = load_weights()
    layer0 = "model.layers.0."

    print("--- outside the layers ---")
    for name, t in weights.items():
        if not name.startswith("model.layers."):
            print(f"{name:42} {str(list(t.shape)):16} {t.numel():>12,}")

    print("--- layer 0 ---")
    for name, t in weights.items():
        if name.startswith(layer0):
            print(f"{name:42} {str(list(t.shape)):16} {t.numel():>12,}")

    # Every layer should have the same tensors and shapes as layer 0, with different numbers.
    shapes = {}  # layer number -> {tensor name: shape}
    for name, t in weights.items():
        if name.startswith("model.layers."):
            _, _, layer, rest = name.split(".", 3)
            shapes.setdefault(int(layer), {})[rest] = t.shape
    assert sorted(shapes) == list(range(24))
    assert all(s == shapes[0] for s in shapes.values())

    total = sum(t.numel() for t in weights.values())
    print(f"--- {len(shapes)} identical layers, {len(weights)} tensors, {total:,} numbers in total ---")


def rms_norm(x, weight):
    """Rescale each token's numbers to a typical size of 1, then apply learned weights."""
    small = x.float()  # always float32 here, as transformers does, so float64 checks line up
    mean_square = small.pow(2).mean(dim=-1, keepdim=True)  # [len, 896] -> [len, 1]
    # 1e-6 is rms_norm_eps from the model config; it prevents dividing by zero.
    small = small * torch.rsqrt(mean_square + 1e-6)  # rsqrt(y) is 1 / sqrt(y)
    return small.to(x.dtype) * weight  # [len, 896], same shape as x


def silu(x):
    """Large positive numbers pass through almost unchanged; large negatives go to about 0."""
    return x * torch.sigmoid(x)


def feed_forward(x, weights, prefix):
    """Process each token on its own: widen, gate, shrink. Weights are stored [output, input]."""
    gate = silu(x @ weights[prefix + "gate_proj.weight"].T)  # [len, 896] @ [896, 4864] -> [len, 4864]
    up = x @ weights[prefix + "up_proj.weight"].T            # [len, 896] @ [896, 4864] -> [len, 4864]
    return (gate * up) @ weights[prefix + "down_proj.weight"].T  # [len, 4864] @ [4864, 896] -> [len, 896]


def project(x, weights, name):
    """Matrix multiply plus a learned bias. Weights are stored [output, input]."""
    return x @ weights[name + ".weight"].T + weights[name + ".bias"]  # [len, 896] -> [len, output]


def split_heads(x):
    """Cut each token's numbers into heads of 64, and put the head dimension first."""
    length = x.shape[0]
    x = x.view(length, -1, 64)  # [len, heads * 64] -> [len, heads, 64]
    return x.transpose(0, 1)    # [len, heads, 64] -> [heads, len, 64]


def rotate(x, positions):
    """RoPE: turn each pair of numbers by an angle that grows with the token's position."""
    # One speed per pair, from fast (1 radian per position) to very slow. 1e6 is rope_theta.
    speeds = 1.0 / 1_000_000 ** (torch.arange(0, 64, 2) / 64)  # [32]
    angles = positions[:, None] * speeds                       # [len, 1] * [32] -> [len, 32]
    cos, sin = angles.cos(), angles.sin()                      # [len, 32] each
    a, b = x[..., :32], x[..., 32:]  # [heads, len, 64] -> two [heads, len, 32]; pair i is (a[i], b[i])
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)  # -> [heads, len, 64]


def attend(q, k, v):
    """Match queries to keys, block the future, and blend the values. Returns (blend, percentages)."""
    # len is the tokens being processed now; total also counts the cached ones before them.
    k = k.repeat_interleave(7, dim=0)  # [2, total, 64] -> [14, total, 64]: heads 0-6 share key head 0
    v = v.repeat_interleave(7, dim=0)  # [2, total, 64] -> [14, total, 64]
    scores = q @ k.transpose(1, 2) / 64 ** 0.5  # [14, len, 64] @ [14, 64, total] -> [14, len, total]
    length, total = q.shape[1], k.shape[1]
    # Row i is the token at position (total - length + i); True marks the columns after it.
    future = torch.ones(length, total, dtype=torch.bool).triu(1 + total - length)  # [len, total]
    scores = scores.masked_fill(future, float("-inf"))
    # float32 softmax for the same reason as in rms_norm.
    percent = scores.softmax(dim=-1, dtype=torch.float32).to(q.dtype)  # [14, len, total], rows add up to 1
    return percent @ v, percent       # [14, len, total] @ [14, total, 64] -> [14, len, 64]


def combine_heads(blend, weights, prefix):
    """Lay the heads side by side again, then mix them with o_proj (which has no bias)."""
    x = blend.transpose(0, 1)         # [14, len, 64] -> [len, 14, 64]
    x = x.reshape(x.shape[0], 896)    # [len, 14, 64] -> [len, 896]
    return x @ weights[prefix + "o_proj.weight"].T  # [len, 896] @ [896, 896] -> [len, 896]


def attention(x, weights, prefix, positions, saved=None):
    """saved is this layer's part of the KV cache: a dict that holds "k" and "v" after the first step."""
    q = split_heads(project(x, weights, prefix + "q_proj"))  # [len, 896] -> [14, len, 64]
    k = split_heads(project(x, weights, prefix + "k_proj"))  # [len, 896] -> [2, len, 64]
    v = split_heads(project(x, weights, prefix + "v_proj"))  # [len, 896] -> [2, len, 64]
    q, k = rotate(q, positions), rotate(k, positions)
    if saved is not None:
        if saved:  # put the earlier tokens' keys and values in front of the new ones
            k = torch.cat([saved["k"], k], dim=1)  # [2, cached, 64] + [2, len, 64] -> [2, total, 64]
            v = torch.cat([saved["v"], v], dim=1)  # [2, cached, 64] + [2, len, 64] -> [2, total, 64]
        saved["k"], saved["v"] = k, v  # keys are saved already rotated, so they never change
    blend, _ = attend(q, k, v)  # [14, len, 64]
    return combine_heads(blend, weights, prefix)  # [14, len, 64] -> [len, 896]


def run_layer(x, weights, n, positions, saved=None):
    """One full layer. Each part's result is added to x, not swapped in for it."""
    prefix = f"model.layers.{n}."
    normed = rms_norm(x, weights[prefix + "input_layernorm.weight"])
    x = x + attention(normed, weights, prefix + "self_attn.", positions, saved)
    normed = rms_norm(x, weights[prefix + "post_attention_layernorm.weight"])
    return x + feed_forward(normed, weights, prefix + "mlp.")  # [len, 896], same shape as the input


def run_model(ids, weights, positions, last_only=False, cache=None):
    """Token IDs in, a score for every vocabulary entry out. last_only scores just the last token.
    cache is a list of 24 dicts, one per layer, or None to run without one."""
    embedding = weights["model.embed_tokens.weight"]  # [151936, 896]
    x = embedding[ids]  # [len] -> [len, 896]
    for n in range(24):
        x = run_layer(x, weights, n, positions, cache[n] if cache else None)  # [len, 896]
    if last_only:
        x = x[-1:]  # [len, 896] -> [1, 896]
    x = rms_norm(x, weights["model.norm.weight"])  # [len or 1, 896]
    return x @ embedding.T  # [len or 1, 896] @ [896, 151936] -> [len or 1, 151936]


def generate(prompt_ids, weights, max_new_tokens, use_cache, step_seconds=None):
    """Greedy generation. With a cache, each step runs only the tokens the cache hasn't seen."""
    ids = list(prompt_ids)
    cache = [{} for _ in range(24)] if use_cache else None
    cached = 0  # how many tokens the cache holds
    for _ in range(max_new_tokens):
        start = time.perf_counter()
        # First step: the whole prompt. Later: one token with a cache, everything without.
        positions = torch.arange(cached, len(ids))  # [len]
        scores = run_model(torch.tensor(ids[cached:]), weights, positions, last_only=True, cache=cache)  # [1, 151936]
        if use_cache:
            cached = len(ids)
        next_id = scores[0].argmax().item()
        ids.append(next_id)
        if step_seconds is not None:
            step_seconds.append(time.perf_counter() - start)
        if next_id in END_TOKENS:
            break
    return ids[len(prompt_ids):]


def compare(name, ours, theirs):
    assert ours.shape == theirs.shape, f"{name}: {ours.shape} vs {theirs.shape}"
    diff = (ours - theirs).abs().max().item()
    print(f"{name:12} largest difference {diff:.2e}, largest value {theirs.abs().max().item():.2f}")
    assert torch.allclose(ours, theirs, rtol=1e-4, atol=1e-5), f"{name} does not match"


def check_layer():
    weights = load_weights()
    ids = torch.tensor(load_answers()[0]["prompt_ids"])  # [len]

    # Run transformers once, recording what goes into and out of the pieces of layer 0.
    seen = {}  # piece name -> (input, output)
    # "eager" is the transformers attention code that also returns its percentages.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager")
    model.eval()

    def record(name):
        def hook(module, inputs, output):
            seen[name] = (inputs[0][0], output[0])  # both [1, len, 896] -> [len, 896]
        return hook

    model.model.layers[0].input_layernorm.register_forward_hook(record("norm"))
    model.model.layers[0].mlp.register_forward_hook(record("feed_forward"))
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        getattr(model.model.layers[0].self_attn, name).register_forward_hook(record(name))
    model.model.layers[0].register_forward_hook(record("layer"))
    model.model.layers[0].self_attn.register_forward_hook(
        lambda module, inputs, output: seen.update(percent=output[1][0]))  # [1, 14, len, len] -> [14, len, len]
    model.model.rotary_emb.register_forward_hook(
        lambda module, inputs, output: seen.update(cos_sin=output))  # two [1, len, 64]
    with torch.no_grad():
        model(ids[None])  # [len] -> [1, len]

    # Ours.
    x = weights["model.embed_tokens.weight"][ids]  # [len] -> [len, 896]
    compare("embedding", x, seen["norm"][0])
    normed = rms_norm(x, weights["model.layers.0.input_layernorm.weight"])  # [len, 896]
    compare("norm", normed, seen["norm"][1])

    # Attention, step 1: queries, keys and values.
    attn = "model.layers.0.self_attn."
    q = project(normed, weights, attn + "q_proj")  # [len, 896] -> [len, 896]
    k = project(normed, weights, attn + "k_proj")  # [len, 896] -> [len, 128]
    v = project(normed, weights, attn + "v_proj")  # [len, 896] -> [len, 128]
    compare("q_proj", q, seen["q_proj"][1])
    compare("k_proj", k, seen["k_proj"][1])
    compare("v_proj", v, seen["v_proj"][1])
    # From here use their q, k and v, so tiny rounding differences above don't grow in the softmax
    # and each check tests only its own piece.
    q, k, v = (split_heads(seen[name][1]) for name in ("q_proj", "k_proj", "v_proj"))  # [heads, len, 64]
    print("after splitting into heads: q", list(q.shape), " k", list(k.shape), " v", list(v.shape))

    # Attention, step 2: rotate queries and keys by position. Values are left alone.
    their_q, their_k = apply_rotary_pos_emb(q[None], k[None], *seen["cos_sin"])  # [1, heads, len, 64]
    positions = torch.arange(len(ids))  # [len]: 0, 1, 2, ...
    q, k = rotate(q, positions), rotate(k, positions)  # shapes unchanged
    compare("rotated q", q, their_q[0])
    compare("rotated k", k, their_k[0])

    # Attention, step 3: match and blend. What transformers feeds to o_proj is its blended values.
    blend, percent = attend(q, k, v)  # [14, len, 64], [14, len, len]
    compare("percentages", percent, seen["percent"])
    compare("blend", blend, split_heads(seen["o_proj"][0]))  # [len, 896] -> [14, len, 64]

    # Attention, step 4: combine the heads.
    compare("combined", combine_heads(blend, weights, attn), seen["o_proj"][1])

    # Feed-forward, given the input transformers gave its own.
    ff_in, ff_out = seen["feed_forward"]
    compare("feed_forward", feed_forward(ff_in, weights, "model.layers.0.mlp."), ff_out)

    # The whole layer, using only our own numbers from token IDs to output.
    # In float32, rounding builds up across the pieces and hides behind the softmax, so run both
    # sides again in float64, where a difference that remains points to a real bug.
    model.double()
    with torch.no_grad():
        model(ids[None])  # [len] -> [1, len]; the hooks record the new values
    weights64 = {name: t.double() for name, t in weights.items() if name.startswith("model.layers.0.")}
    compare("whole layer", run_layer(x.double(), weights64, 0, positions), seen["layer"][1])


def check_model():
    reference = load_answers()[0]
    ids = torch.tensor(reference["prompt_ids"])  # [len]
    positions = torch.arange(len(ids))           # [len]

    # Run transformers in float64, record every layer's output, then free it before loading ours.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager").double().eval()
    theirs = []
    for layer in model.model.layers:
        layer.register_forward_hook(
            lambda module, inputs, output: theirs.append(output[0]))  # [1, len, 896] -> [len, 896]
    with torch.no_grad():
        their_scores = model(ids[None]).logits[0]  # [1, len, 151936] -> [len, 151936]
    del model

    # float32 is what we will generate with, so check its prediction against the answer key.
    weights = load_weights()
    scores = run_model(ids, weights, positions)  # [len, 151936]
    top = scores[-1].topk(2)  # [151936] -> the best 2 scores for the token after the prompt
    print(f"float32: next token {top.indices[0].item()}, expected {reference['output_ids'][0]}, "
          f"ahead of second place by {(top.values[0] - top.values[1]).item():.2f}, "
          f"largest score difference {(scores - their_scores).abs().max().item():.1e}")
    assert top.indices[0].item() == reference["output_ids"][0]

    # float64 is for finding bugs: compare after every layer.
    weights = {name: t.double() for name, t in weights.items()}
    x = weights["model.embed_tokens.weight"][ids]  # [len] -> [len, 896]
    for n in range(24):
        x = run_layer(x, weights, n, positions)  # [len, 896]
        compare(f"layer {n}", x, theirs[n])
    scores = run_model(ids, weights, positions)  # [len, 151936]
    compare("scores", scores, their_scores)


def check_generate():
    weights = load_weights()
    for answer in load_answers():
        prompt_len, expected = len(answer["prompt_ids"]), answer["output_ids"]
        print(f"{prompt_len} prompt tokens, {len(expected)} new")
        for use_cache in (False, True):
            ours = generate(answer["prompt_ids"], weights, MAX_NEW_TOKENS, use_cache)
            if use_cache:
                processed = prompt_len + len(ours) - 1
            else:
                processed = sum(prompt_len + i for i in range(len(ours)))
            print(f"  {'with cache' if use_cache else 'no cache':10}  match={ours == expected}, "
                  f"{processed:,} tokens processed")
            assert ours == expected


def benchmark():
    runs = 3
    weights = load_weights()
    answers = load_answers()
    generate(answers[1]["prompt_ids"], weights, 3, True)  # warm up, not timed
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
    report = {"command": ".venv/bin/python prototype.py benchmark", "date": time.strftime("%Y-%m-%d"),
              "hardware": chip.stdout.strip() + " CPU", "threads": torch.get_num_threads(),
              "torch": torch.__version__, "dtype": "float32", "runs": runs, "results": []}
    for answer in (answers[0], answers[3]):  # the short and the long prompt
        steps = {False: [], True: []}  # use_cache -> one list of step times per run
        for _ in range(runs):
            for use_cache in (False, True):  # take turns, so a slow moment can't favor one side
                step_seconds = []
                ours = generate(answer["prompt_ids"], weights, MAX_NEW_TOKENS, use_cache, step_seconds)
                assert ours == answer["output_ids"]
                steps[use_cache].append(step_seconds)
        result = {"prompt_tokens": len(answer["prompt_ids"]), "new_tokens": len(answer["output_ids"])}
        for use_cache, name in ((False, "no_cache"), (True, "with_cache")):
            result[name] = {
                "total_seconds": [round(sum(run), 3) for run in steps[use_cache]],
                "median_total_seconds": round(statistics.median(sum(run) for run in steps[use_cache]), 3),
                "median_first_step_ms": round(1000 * statistics.median(run[0] for run in steps[use_cache]), 1),
                "median_later_step_ms": round(1000 * statistics.median(
                    t for run in steps[use_cache] for t in run[1:]), 1)}
        result["speedup"] = round(result["no_cache"]["median_total_seconds"]
                                  / result["with_cache"]["median_total_seconds"], 2)
        report["results"].append(result)
    os.makedirs("results", exist_ok=True)
    with open("results/stage1_kv_cache.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def export():
    """Write expected/: the answer key as text, and raw float32 numbers for the first prompt."""
    weights = load_weights()
    prompt_ids = load_answers()[0]["prompt_ids"]
    ids, positions = torch.tensor(prompt_ids), torch.arange(len(prompt_ids))  # [len], [len]
    os.makedirs("expected", exist_ok=True)

    def save(name, x):
        x.contiguous().numpy().tofile(f"expected/{name}.bin")

    with open("expected/answers.txt", "w") as f:  # two lines per prompt: its IDs, then the answer's
        for answer in load_answers():
            for name in ("prompt_ids", "output_ids"):
                f.write(" ".join(str(i) for i in answer[name]) + "\n")
    x = weights["model.embed_tokens.weight"][ids]  # [len] -> [len, 896]
    save("embedding", x)

    # The pieces of layer 0, in the same order as run_layer.
    layer = "model.layers.0."
    normed = rms_norm(x, weights[layer + "input_layernorm.weight"])  # [len, 896]
    save("norm", normed)
    attended = attention(normed, weights, layer + "self_attn.", positions)  # [len, 896]
    save("attention", attended)
    ff_in = rms_norm(x + attended, weights[layer + "post_attention_layernorm.weight"])  # [len, 896]
    save("feed_forward_in", ff_in)
    save("feed_forward", feed_forward(ff_in, weights, layer + "mlp."))  # [len, 896]

    for n in range(24):
        x = run_layer(x, weights, n, positions)  # [len, 896]
        save(f"layer_{n}", x)
    save("scores", run_model(ids, weights, positions))  # [len, 151936]
    print(f"saved {len(os.listdir('expected'))} files in expected/")


if __name__ == "__main__":
    commands = {"reference": make_reference, "weights": show_weights, "layer": check_layer, "model": check_model,
                "generate": check_generate, "benchmark": benchmark, "export": export}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(f"usage: prototype.py [{' | '.join(commands)}]")
    commands[sys.argv[1]]()
