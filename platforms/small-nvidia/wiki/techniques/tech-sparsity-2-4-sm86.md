---
id: tech-sparsity-2-4-sm86
type: technique
title: 2:4 structured sparsity on SM86 (not on V100 / T4)
architecture: [sm80, sm86, sm89, sm120]
tags: [sparsity, tensor-core, gemm, fp16, int8]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [tech-tensor-core-mma-by-arch, hw-rtx3080-laptop-sm86]
---

# 2:4 sparsity

Ampere tensor cores (SM80/SM86) can skip half the weights if every group of 4 consecutive values along K has at most 2 non-zeros. The compressed matrix stores 2 values per 4 plus 2-bit metadata, and the sparse MMA (`mma.sp.sync`) uses it. Peak math throughput doubles in theory; real GEMM speedups are typically well below 2x because of metadata handling and the bandwidth side.

- **Pascal, V100, T4 and RTX 20xx cannot use it** (no sparse tensor-core instruction). Supported on SM80, SM86, SM89; SM120 supports sparse MMA too (verify for each data type).
- Supported operand types: FP16, bf16, TF32, INT8, INT4.
- Workflow: train/fine-tune with 2:4 magnitude pruning (e.g. PyTorch `torch.sparse.to_sparse_semi_structured`, NVIDIA ASP), compress, run through cuSPARSELt or CUTLASS sparse GEMM.

```python
import torch
from torch.sparse import to_sparse_semi_structured
W = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
mask = torch.tensor([1,1,0,0], device="cuda", dtype=torch.bool).tile(4096, 1024)  # example 2:4 pattern
Ws = to_sparse_semi_structured(W * mask)           # requires SM80+; verify shape/dtype constraints
y = torch.nn.functional.linear(x, Ws)
```

Decide whether it is worth it:
1. Memory-bound decode: compression reduces bytes ~44% (FP16: 2 of 4 values + metadata) — small win versus INT4 weight-only, and they do not combine easily.
2. Compute-bound prefill/training on SM86: possible gain, but needs sparsity-aware fine-tuning to keep accuracy.
3. Laptop power limits often cap clocks before tensor cores saturate — [[ts-laptop-3080-power-thermal]].
