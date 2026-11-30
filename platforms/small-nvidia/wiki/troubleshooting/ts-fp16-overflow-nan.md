---
id: ts-fp16-overflow-nan
type: troubleshooting
title: inf / NaN in FP16 attention, norms and residuals (V100 / T4 where bf16 is unavailable)
architecture: [all]
tags: [fp16, numerics, softmax, attention, layernorm]
confidence: high
evidence_basis: knowledge
see_also: [tech-fp16-bf16-numerics-legacy, pat-softmax-layernorm-fused]
---

# Symptom

Outputs become `inf`/`NaN` after enabling FP16; training loss spikes then goes NaN; attention rows are all NaN.

## Causes and fixes

| Cause | Fix |
|---|---|
| FP16 max is 65504: large activations/residual stream overflow | keep the residual stream and norm statistics in FP32; clip activations; use bf16 on SM86 |
| QK^T scores overflow before softmax | scale `q` by `1/sqrt(d)` first, accumulate scores in FP32, subtract the row max before `exp` — [[pat-softmax-layernorm-fused]] |
| Fully masked row → `-inf` max → `exp(-inf - (-inf))` = NaN | handle all-masked rows (set output to 0 or use a large finite negative like -1e4 in FP16, -3e4 max) |
| Gradient underflow | dynamic loss scaling (`GradScaler`); skip steps with non-finite grads |
| Variance computed in FP16 | compute mean/var in FP32 |
| FP16 accumulation in tensor-core GEMM | use FP32 accumulate — [[tech-tensor-core-mma-by-arch]] |

## Debug

```python
torch.autograd.set_detect_anomaly(True)                       # slow; find the first NaN producer
for n, p in model.named_parameters():
    if p.grad is not None and not torch.isfinite(p.grad).all(): print("nonfinite grad", n)
# forward hooks: check torch.isfinite(output).all() per module
```

Compare an FP32 reference run on a small batch to localize which op diverges first.
