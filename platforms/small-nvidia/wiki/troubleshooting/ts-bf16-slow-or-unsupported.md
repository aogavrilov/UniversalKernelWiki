---
id: ts-bf16-slow-or-unsupported
type: troubleshooting
title: bf16 slow, wrong or unsupported on V100 / T4
architecture: [sm60, sm61, sm70, sm75]
tags: [bf16, fp16, pytorch, numerics, tensor-core]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [tech-fp16-bf16-numerics-legacy, hw-arch-comparison]
---

# Symptom

Training/inference in `torch.bfloat16` on V100, T4, RTX 20xx or Pascal (P100, GTX 10xx) is several times slower than FP16, or a library errors with "bf16 not supported".

## Cause

Neither Volta nor Turing has bf16 tensor-core instructions (`mma.*.bf16` is SM80+). Frameworks may still run bf16 by converting to FP32 internally or via emulation, which works but uses CUDA cores and extra memory traffic.

## Fix

1. Use FP16 with `GradScaler` (training) or FP16 autocast (inference) — [[tech-fp16-bf16-numerics-legacy]].
2. If a checkpoint is bf16-only, convert weights to FP16 and test for overflow (clip/scale activations; keep norms/softmax in FP32).
3. Check support at runtime:

```python
cap = torch.cuda.get_device_capability()
use_bf16 = cap >= (8, 0)        # native only on SM80+ (includes 3080 Laptop = 8.6)
dtype = torch.bfloat16 if use_bf16 else torch.float16
```
(`torch.cuda.is_bf16_supported()` can return True under emulation in some versions; the capability check is the reliable one for *native* speed.)

4. On the 3080 Laptop (SM86) bf16 is native — prefer it for training stability there.
