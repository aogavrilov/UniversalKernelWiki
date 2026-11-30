---
id: tech-fp16-bf16-numerics-legacy
type: technique
title: FP16 vs bf16 vs TF32 on V100 / T4 / 3080 Laptop — range, accumulation, loss scaling
architecture: [all]
tags: [fp16, bf16, tf32, numerics, tensor-core, pytorch]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [ts-bf16-slow-or-unsupported, ts-fp16-overflow-nan, tech-tensor-core-mma-by-arch]
---

# Numerics by architecture

| Format | Range / precision | V100 | T4 | 3080 Laptop |
|---|---|---|---|---|
| FP16 | max 65504, 10-bit mantissa | tensor cores | tensor cores | tensor cores |
| bf16 | FP32 range, 7-bit mantissa | **no hardware** | **no hardware** | tensor cores |
| TF32 | FP32 range, 10-bit mantissa | no | no | tensor cores (opt-in in PyTorch matmul) |
| INT8 | -128..127 | dp4a | tensor cores | tensor cores |

## Rules

1. On V100/T4 train and serve in **FP16 with FP32 master weights/accumulators and dynamic loss scaling**. bf16 recipes written for A100/H100 need to be re-done in FP16 (clip activations, scale losses). bf16 in PyTorch may report as "supported" through emulation but runs far slower — [[ts-bf16-slow-or-unsupported]].
2. On SM86 bf16 and TF32 are native; bf16 avoids loss scaling but has ~3 decimal digits. Prefer bf16 for training stability, FP16 if you need extra mantissa and have bounded ranges.
3. **Accumulate in FP32** for dot products longer than a few dozen elements. HMMA with `.f32` accumulate costs no extra on V100/T4; on GeForce Ampere (SM86) FP32 accumulate runs at half the rate of FP16 accumulate — [[tech-tensor-core-mma-by-arch]].
4. **Softmax, layernorm statistics, loss and residual-stream sums stay in FP32** even when tensors are FP16 — [[pat-softmax-layernorm-fused]].
5. FP16 overflow signature: `inf`/`nan` after attention scores or large residuals. Fixes: scale Q or K by `1/sqrt(d)` before the matmul, subtract row max before `exp`, keep the residual stream in FP32 — [[ts-fp16-overflow-nan]].
6. PyTorch: `torch.backends.cuda.matmul.allow_tf32 = True` only affects SM80+; on V100/T4 it is a no-op.

## PyTorch AMP

```python
scaler = torch.cuda.amp.GradScaler()                   # V100 / T4: required with fp16
with torch.autocast("cuda", dtype=torch.float16):      # V100/T4
    loss = model(x)
scaler.scale(loss).backward(); scaler.step(opt); scaler.update()

# SM86: dtype=torch.bfloat16 and no GradScaler is simplest
```

Check capability: `torch.cuda.get_device_capability()` → (7,0) / (7,5) / (8,6).

## Other GPUs

| GPU family | FP16 | bf16 | TF32 | FP8 | Note |
|---|---|---|---|---|---|
| Pascal P100 (SM60) | `half2` at 2x FP32 on CUDA cores | no | no | no | FP16 storage + half2 math is worthwhile |
| Pascal GTX 10xx/P40/P4 (SM61) | **1/64 rate** — store FP16, compute in FP32 | no | no | no | INT8 via dp4a instead |
| Turing GTX 16xx | CUDA-core `half2` (~2x FP32) | no | no | no | no tensor cores |
| Ampere SM80/86, Ada SM89, Blackwell SM120 | tensor cores | native | native | SM89+ | prefer bf16 for training |
| Ada SM89 / Blackwell SM120 | | | | E4M3/E5M2 | [[tech-fp8-fp4-ada-blackwell-consumer]] |

CUDA-core paths: [[tech-cuda-core-paths-no-tensor-cores]]. GeForce Turing/Ampere accumulate rate caveat: [[tech-tensor-core-mma-by-arch]].
