# Lumen

An LLM inference engine: paged KV cache, prefix caching, CUDA graphs, tensor
parallelism, and **speculative decoding** — a small draft model proposes K
tokens, the target model verifies them in one forward pass, and rejection
sampling keeps the output distribution **identical** to plain target sampling.

Derived from [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) (MIT);
see [NOTICE](NOTICE) for what is inherited and what is mine.

**Result:** 1.85× faster at batch size 1 on Qwen3-8B with a Qwen3-0.6B draft, lossless.

## Speculative decoding

- **Propose → verify → rollback → reconcile** across the scheduler, block manager, model runner, attention, and sampler.
- **Lossless rejection sampling.** `ratio = clamp(p_target/p_draft, 1)`, accept on `rand < ratio`, resample rejections from `clamp(p_target − p_draft, 0)`.
- **Dual paged KV cache.** A separate pool for the draft model, sized independently and allocated in lockstep with the target's.
- **Single-pass verifier.** All `B·(K+1)` candidate positions in one flash-attention call, by reshaping `q` to `(B, K+1, H, D)`.
- **Verify-mode CUDA graph** captured at the `B·(K+1)` shape, alongside the target and draft decode graphs.

Key code: `run_speculative_decode` (`lumen/engine/model_runner.py`),
`_postprocess_speculative` (`lumen/core/scheduler.py`), dual KV pools
(`lumen/core/block_manager.py`).

## Architecture

Lumen separates the **scheduling core** from **GPU execution**:

- `lumen/core/` — sequences, the paged block allocator, and the scheduler. Pure
  Python: no torch, no CUDA. This is where continuous batching, prefix-cache
  reuse, preemption, and speculative reconciliation live, and it is fully
  testable on any machine.
- `lumen/engine/` — the model runner and TP orchestration. Everything that
  touches a GPU.
- `lumen/layers/`, `lumen/models/` — Qwen3 and its transformer layers.

The split is enforced by a test, so the core cannot regain a GPU dependency by
accident.

## Install

```bash
pip install -e .            # scheduling core + tests, runs anywhere
pip install -e ".[gpu]"     # adds triton + flash-attn for actual inference
```

## Use

```python
import os
from lumen import LLM, SamplingParams

llm = LLM(os.path.expanduser("~/huggingface/Qwen3-8B"),
          speculative_model=os.path.expanduser("~/huggingface/Qwen3-0.6B"),
          num_speculative_tokens=5)
llm.generate(["Hello, world."], SamplingParams(temperature=0.6, max_tokens=256))
```

## Test

```bash
pytest                      # no GPU required
```

## Benchmark

```bash
python bench.py --model ~/huggingface/Qwen3-8B --speculative-model ~/huggingface/Qwen3-0.6B
```

- Hardware: RTX 4090 (24GB)
- Python 3.12.12; torch 2.9.1+cu128; triton 3.5.1; transformers 4.57.6; flash_attn 2.8.3
- `num-speculative-tokens=5`; input and output lengths sampled uniformly from 100–1024 tokens

| Batch | Target only | + Speculative | Speedup |
|------:|------------:|--------------:|:-------:|
| 1     | 56.87 tok/s | 104.97        | **1.85×** |
| 8     | 240.06      | 311.64        | **1.30×** |
| 64    | 840.08      | 496.57        | 0.59× |
| 256   | 878.08      | 504.73        | 0.57× |

A latency win at small batch, a loss at large batch: verification costs
`B·(K+1)` of target compute, so wasted draft tokens dominate as the batch grows.
Best deployed gated on batch size.
