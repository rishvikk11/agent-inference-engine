"""Stage 1: generate text with Qwen2.5-0.5B, by hand.

Step 1: save the output of Hugging Face `transformers` as our answer key.
    .venv/bin/python prototype.py reference
Step 2: open the weights file and see what is inside.
    .venv/bin/python prototype.py weights
"""
import json
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"  # pinned so the answer key can't shift
PROMPT = "Explain what a GPU is in two sentences."
MAX_NEW_TOKENS = 64

# making the reference output for a given prompt using the qwen model weights and transformers library to do arithmetic for predicted output
def make_reference():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    # float32: slower and bigger than the 2-byte format, but less rounding error.
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    model.eval()

    # The chat template adds the markers that say who is speaking.
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True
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

    with open("reference.json", "w") as f:
        json.dump({"model": MODEL, "revision": REVISION, "prompt": PROMPT,
                   "prompt_ids": prompt_ids, "output_ids": output_ids}, f, indent=2)

    print("--- text the model sees ---\n" + text)
    print("--- first 5 prompt tokens ---")
    for i in prompt_ids[:5]:
        print(i, repr(tokenizer.decode([i])))
    print(f"--- output: {len(prompt_ids)} prompt tokens, {len(output_ids)} new tokens ---")
    print(tokenizer.decode(output_ids))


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


if __name__ == "__main__":
    commands = {"reference": make_reference, "weights": show_weights}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(f"usage: prototype.py [{' | '.join(commands)}]")
    commands[sys.argv[1]]()
