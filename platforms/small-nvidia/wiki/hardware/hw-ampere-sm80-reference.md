---
id: hw-ampere-sm80-reference
type: hardware
title: Ampere SM80 (A100, A30) as the reference for cp.async code — and how SM86/89/120 differ
architecture: [sm80]
tags: [cp-async, shared-memory, tensor-core, bf16, tf32, sparsity, feature-matrix, gpu-specs]
confidence: high
evidence_basis: web-checked
see_also: [hw-ampere-sm86-family, hw-ada-sm89, tech-cp-async-sm86, hw-arch-comparison]
---

# SM80 (A100, A30) — why it matters even though it is not a "small card"

Most `cp.async`/`mma.m16n8k16` tutorials, CUTLASS defaults and FlashAttention 2 tuning assume SM80. A30 (56 SMs, 24 GB HBM2, 933 GB/s, 165 W) is the small member; A100 (108 SMs) is listed in `data/gpu-specs.csv` as a reference row.

## SM80 vs the consumer/workstation parts (CUDA programming guide, compute-capability tables)

| Per SM | **SM80** (A100/A30) | SM86 (RTX 30xx, A-series) | SM89 (RTX 40xx, L-series) | SM120 (RTX 50xx) |
|---|---|---|---|---|
| Max threads / warps | 2048 / 64 | 1536 / 48 | 1536 / 48 | 1536 / 48 |
| Max resident blocks | 32 | 16 | 24 | 24 |
| 32-bit registers | 64K | 64K | 64K | 64K |
| Max shared memory / SM | **164 KB** | 100 KB | 100 KB | 100 KB |
| Max shared memory / block | **163 KB** | 99 KB | 99 KB | 99 KB |
| Unified L1+shared | 192 KB | 128 KB | 128 KB | 128 KB |
| FP32 lanes / SM | 64 | 128 | 128 | 128 |

Other differences: HBM instead of GDDR; tensor FP32-accumulate at full rate; FP64 tensor cores; MIG; L2 of 24–40 MB (A30/A100).

## Porting an SM80 kernel to SM86/89/120

1. Shared memory per block drops from 163 KB to 99 KB: reduce tile size or stages (e.g. 4 stages of 128x128x64 → 3 stages of 128x128x32) — [[tech-cp-async-sm86]], [[pat-gemm-tile-configs-by-arch]].
2. Threads/SM drop from 2048 to 1536: recheck occupancy and block shapes — [[tech-occupancy-registers-smem]].
3. SASS built for `sm_80` runs on SM86/89 (same major version, higher minor) but **not** on SM75/70; and `sm_86` SASS does not run on `sm_80`. Ship `sm_80`, `sm_86` (and `sm_89`) or PTX — [[hw-cuda-toolchain-support]].
4. SM120 is a different family from SM100 — see [[hw-blackwell-consumer-sm120]].
