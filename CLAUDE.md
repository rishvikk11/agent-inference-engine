# Agent-aware LLM inference engine

An engine that runs one LLM on one GPU for many AI agents at once. It decides whose request runs next and whose KV cache stays in memory while an agent pauses to use a tool. The goal is to finish the same agent tasks sooner than a basic engine on the same GPU, and to show why with measurements.

## Current stage

Stage 4. Only work on the current stage. Update this line when a stage is done.

1. Python prototype: generate text without a KV cache, then with one. Done when both give the same tokens and the cached version is faster.
2. C++ engine on the CPU, one request at a time. Done when tokens match PyTorch.
3. CUDA kernels for matrix multiply and attention. Done when tokens still match and each speedup is measured.
4. Block pool, scheduler, batching, request server. Done when many requests at once give the same text as one at a time.
5. Agent replayer and four cache policies. Done when the main graph exists for all four.

## How to work with me

- I am learning this and need to explain every part in an interview. I am new to low-level systems and CUDA.
- Before writing code, say in plain words what we are building and why it is needed. Then build out the code in segments, walking me through the parts and going more in depth into the parts that matter more.
- Work in small steps: one idea per change, something I can run after each one.
- After each step, ask me one question that checks I understood it. If my answer is wrong, explain it before moving on.
- If I ask for something that conflicts with the design below, tell me before doing it.

## Code rules

- Few files, little abstraction. No base classes, plugin systems or config frameworks.
- Planned files: `prototype.py` (stage 1), `engine.cpp` (server, scheduler, cache manager), `kernels.cu` (GPU math), `replay.py` (fake agents and timing).
- Write the attention, the KV cache and the generation loop by hand. In stage 1, PyTorch tensor operations are fine, and Hugging Face `transformers` is allowed only to download weights, tokenize, and check our output.
- Comment tensor shapes on every line that changes a shape.

## Model

Qwen2.5-0.5B-Instruct: 24 layers, hidden size 896, 14 attention heads, 2 key/value heads, head size 64, 2 bytes per number.

- Cache per token: 24 layers x 2 (key and value) x 2 heads x 64 x 2 bytes = 12 KiB
- One block is 16 tokens = 192 KiB
- A 2 GiB cache budget holds 10,922 blocks, about 43 agents at 4,000 tokens each

## Design decisions

- The cache belongs to one agent. No sharing between agents.
- A request starts only if there are enough free blocks for its input plus its maximum output.
- Order: returning agents whose cache is still held go first, then by when each agent first arrived.
- Freeing a cache frees all of that agent's blocks.
- A final answer frees the cache right away. A tool call asks the policy how long to hold it.
- Policies: drop, least recently used, fixed TTL, per-tool TTL (90th percentile of that tool's recent pauses; zero if over a limit).
- If nothing is running and the next request can't fit, free held caches early, starting with the newest agent.
- Left out for now: multiple GPUs, training, moving caches to CPU memory.

## Checking the work

- Correctness first. With greedy decoding (no randomness), our tokens must match the `transformers` output, with the cache on and off.
- When outputs differ, compare layer by layer to find the first layer that is wrong.
- Never report a speedup that was not measured. State the hardware, the input size and the number of runs.
- Keep benchmark results in `results/`, with the command that produced them.

## Environment

- Development is on a Mac, with no CUDA. Stages 1 and 2 run there.
- Stage 3 onward needs an NVIDIA T4. Stage 3 uses a free Kaggle notebook (T4 x2, first GPU only). Stages 4 and 5 use Colab, paid with compute units.
- Claude can't reach those machines: code goes there through GitHub, and I paste the output back.
- Label each result with the machine it came from. Everything in the main graph must come from Colab.
- Never start a cloud machine or anything that costs money without asking me.

## Credit

Holding a cache for a limited time during tool calls comes from Continuum (https://arxiv.org/abs/2511.02230). The README must credit it.

Splitting the KV cache into fixed-size blocks, with a list of blocks per request, comes from PagedAttention in vLLM (Kwon et al., 2023, https://arxiv.org/abs/2309.06180). The README must credit it too. We leave out its on-demand block allocation, block sharing and preemption: reserving up front means a running request never runs out, and one owner per cache keeps freeing simple.
