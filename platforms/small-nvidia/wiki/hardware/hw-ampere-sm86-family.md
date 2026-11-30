---
id: hw-ampere-sm86-family
type: hardware
title: Ampere SM86 family — RTX 3050–3090 Ti, RTX A2000–A6000, A2/A10/A40, laptop parts
architecture: [sm86]
tags: [cp-async, tensor-core, bf16, tf32, sparsity, gddr6, workstation, gpu-specs, shared-memory]
confidence: high
evidence_basis: web-checked
see_also: [hw-rtx3080-laptop-sm86, hw-ampere-sm80-reference, tech-cp-async-sm86, hw-gpu-spec-lookup]
---

# SM86: every GA10x part (compute capability 8.6)

Confirmed by NVIDIA's CUDA GPU list: RTX A6000, A40, A10, A2, RTX 3090, 3080, 3060, 3050 are all 8.6.

| Chip | Parts | SMs (full die) |
|---|---|---|
| GA102 | RTX 3090/3090 Ti, 3080 (10/12 GB), 3080 Ti, RTX A6000, A40, A10, RTX A5000 | 84 |
| GA103 | RTX 3080 Ti Laptop | 60 |
| GA104 | RTX 3070/3070 Ti/3060 Ti, RTX A4000, **RTX 3080 Laptop** — [[hw-rtx3080-laptop-sm86]] | 48 |
| GA106 | RTX 3060, 3050 (8 GB), RTX A2000 | 30 |
| GA107 | RTX 3050 6 GB, A2/A16 | 20 |

Per-SKU SM counts, bandwidth and capacity: `python3 scripts/gpu_info.py "rtx 30" --compact`, `a6000`, `a10` — [[hw-gpu-spec-lookup]]. Examples (web-checked): A10 72 SMs / 600 GB/s / 24 GB; A40 84 SMs / 695.8 GB/s / 48 GB; RTX 3080 10 GB 68 SMs, 12 GB 70 SMs, 3080 Ti 80, 3090 82, 3090 Ti 84.

## Common SM86 rules

- 128 FP32 lanes/SM (half of them also execute INT32) — FP32 TFLOPS look high; bandwidth ridge points are ~40–55 FLOP/B, so many kernels are bandwidth-bound.
- Occupancy limits: 1536 threads, 48 warps, 16 blocks, 64K registers; shared memory 100 KB/SM, **99 KB/block** (opt-in above 48 KB) — [[hw-memory-hierarchy-legacy]].
- `cp.async`, `ldmatrix`, `mma.m16n8k16` (FP16/bf16), TF32, INT8/INT4 tensor ops, 2:4 sparsity — [[tech-cp-async-sm86]], [[tech-tensor-core-mma-by-arch]], [[tech-sparsity-2-4-sm86]].
- **No** FP8 tensor cores (SM89+), TMA, `wgmma`, clusters.

## GeForce vs professional (A-series / RTX A) accumulate rate

NVIDIA's GA102 material lists GeForce parts (3080/3090) at **half** the dense FP16-tensor rate when accumulating in FP32, while professional parts (RTX A6000, A40, A10) run FP32-accumulate at full rate. Rule of thumb for equal SM count and clock: an A6000/A40 can reach roughly 2x the FP32-accumulate tensor throughput of a 3090. Always benchmark: [[tech-benchmarking-methodology]].

## Memory notes

- GDDR6X (3070 Ti–3090 Ti) has higher bandwidth but runs hotter; GDDR6 workstation parts (A6000 768 GB/s) have ECC (can reduce usable capacity/bandwidth when enabled).
- L2 is only 2–6 MB (vs 24–96 MB on Ada) — large GEMM tiles rely on DRAM bandwidth; use block-order swizzling — [[tech-split-k-stream-k-and-wave-quantization]].
- Capacity: 6–48 GB; 8 GB cards cannot hold FP16 7B models — [[pat-decode-gemv-memory-bound]].

## Laptop variants

RTX 3050 Ti/3060/3070/3080/3080 Ti Laptop use GA106/GA104/GA103 with TGPs set by the vendor; sustained performance is power/thermal-limited — [[ts-laptop-3080-power-thermal]].
