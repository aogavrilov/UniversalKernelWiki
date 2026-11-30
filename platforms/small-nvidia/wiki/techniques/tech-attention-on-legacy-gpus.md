---
id: tech-attention-on-legacy-gpus
type: technique
title: Attention on V100 / T4 / 3080 Laptop — which kernels run where
architecture: [all]
tags: [attention, flash-attention, softmax, pytorch, gemm, llm-inference]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [tech-triton-on-legacy-gpus, tech-cutlass-cute-on-legacy, pat-softmax-layernorm-fused, pat-decode-gemv-memory-bound]
---

# Which attention kernel on which GPU

| Backend | V100 (SM70) | T4 (SM75) | 3080 Laptop (SM86) |
|---|---|---|---|
| FlashAttention 1.x | no | **yes** | yes |
| FlashAttention 2 | no | no | **yes** |
| FlashAttention 3 | no | no | no (Hopper) |
| PyTorch SDPA `flash` backend | no | no | yes |
| PyTorch SDPA `efficient` (mem-efficient, xformers/CUTLASS-based) | yes | yes | yes |
| PyTorch SDPA `math` (unfused fallback) | yes | yes | yes |
| xformers memory-efficient attention | yes | yes | yes |

(FlashAttention 2 requires Ampere or newer; FlashAttention 1.x supports Turing. Verify against the installed versions.)

## Practical selection

```python
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

# SM86: prefer flash; V100/T4: prefer efficient
backends = ([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
            if torch.cuda.get_device_capability() >= (8, 0)
            else [SDPBackend.EFFICIENT_ATTENTION])
with sdpa_kernel(backends):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

Inputs must be FP16 (or bf16 on SM86); FP32 falls back to `math` or `efficient`.

## Limits to remember

- Head dimensions: flash kernels support head_dim up to 256, but **backward with head_dim > 192 on consumer/laptop Ampere can fail or be slow** because of shared-memory limits (99 KB on SM86) — check the FA2 notes for the installed version.
- Memory-efficient attention is O(N) memory but ~1.2–2x slower than FA2 at long sequence; still far better than the O(N²) `math` path on 16 GB T4 / 8 GB laptop cards.
- **Decode** (query length 1) is bandwidth-bound KV-cache streaming; prefill kernels are the wrong tool — see [[pat-decode-gemv-memory-bound]].

## If you must write your own

- On SM75: `ldmatrix` + `m16n8k8` tiles, 64–128 query rows per block, 32/64 key columns per iteration, online softmax in FP32 — [[pat-softmax-layernorm-fused]].
- On SM70: `m8n8k4` or WMMA, shared-memory padded layout.
- On SM86: `cp.async` double/triple-buffered K/V tiles + `m16n8k16`; keep stages ≤ 3 for 99 KB.
- Triton versions are the pragmatic option for experiments — [[tech-triton-on-legacy-gpus]].

## Other GPUs

| GPU | FlashAttention | Practical backend |
|---|---|---|
| P100, GTX 10xx, P40 (SM60/61) | no | SDPA `efficient` or `math`; support is version-dependent — verify |
| GTX 16xx / RTX 20xx (SM75) | FA 1.x only | same as T4 |
| A100/A30 (SM80), RTX 30xx / A-series (SM86) | FA2 yes | SDPA `flash` |
| RTX 40xx / L4 / L40 / 6000 Ada (SM89) | FA2 yes | SDPA `flash`; head_dim and shared-memory limits as SM86 (99 KB) |
| RTX 50xx (SM120) | verify against the installed FlashAttention/PyTorch release | needs cu128+ builds — [[hw-blackwell-consumer-sm120]] |
