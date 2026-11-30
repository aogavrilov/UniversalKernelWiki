---
id: hw-turing-geforce-sm75
type: hardware
title: Turing GeForce / Quadro — RTX 20xx, Titan RTX and tensor-core-less GTX 16xx (SM75)
architecture: [sm75]
tags: [tensor-core, cuda-core, fp16, gddr6, gpu-specs, feature-matrix, int8]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-t4-sm75, tech-cuda-core-paths-no-tensor-cores, hw-gpu-spec-lookup]
---

# Turing family beyond the T4

All Turing GPUs report compute capability **7.5**; code built for `sm_75` runs on every one of them. Two groups behave differently:

| Group | Chips | Tensor cores | Notes |
|---|---|---|---|
| **RTX 20xx, Titan RTX, Quadro RTX, T4** | TU102 / TU104 / TU106 | 8 per SM (2nd gen) | `mma.m16n8k8` FP16, INT8, INT4, `ldmatrix` — same programming model as [[hw-t4-sm75]] |
| **GTX 1650 / 1650 Super / 1660 / 1660 Super / 1660 Ti** | TU117 / TU116 | **none** | still `sm_75`, but tensor-core instructions give no speedup; use CUDA-core paths |

Per-SM resources are the same as T4: 64 FP32 cores, 64K registers, 1024 threads / 16 blocks per SM, 64 KB max shared memory per block (96 KB unified L1/shared), shared-memory carveout 32 or 64 KB. See [[hw-memory-hierarchy-legacy]].

## RTX 20xx / Titan RTX

- SM counts (derived from the RT-core count in the config strings, web-checked): 2060 = 30, 2060 Super = 34, 2070 = 36, 2070 Super = 40, 2080 = 46, 2080 Super = 48, 2080 Ti = 68, Titan RTX = 72. Per-SKU bandwidth/capacity: `python3 scripts/gpu_info.py "rtx 20" --compact` — [[hw-gpu-spec-lookup]].
- **GeForce Turing runs FP16 tensor math with FP32 accumulate at half the FP16-accumulate rate**; Titan RTX and Quadro/Tesla parts run it at full rate (as the T4 does). If accuracy allows, FP16 accumulation can double peak on GeForce RTX 20xx; measure.
- Power budgets (160–280 W) are far above the T4's 70 W, so sustained clocks are much closer to boost; thermals/fan curves still decide on laptops.
- Kernel tuning: SM counts 30–72 → recompute wave quantization ([[tech-split-k-stream-k-and-wave-quantization]]) and tile choice ([[pat-gemm-tile-configs-by-arch]]).

## GTX 16xx (no tensor cores)

- These cards have dedicated FP16 units giving FP16 CUDA-core throughput at **2x FP32** (use `half2` math), INT8 via `dp4a`, but no HMMA/IMMA.
- Frameworks run "FP16" matmuls through CUDA-core kernels; speedups come mostly from halved memory traffic, not tensor cores. Verify with `ncu` that the tensor pipe is idle — [[tech-cuda-core-paths-no-tensor-cores]].
- Small memories (4–6 GB): quantize and fuse to fit — [[tech-int8-int4-quantization-turing]].

## What is missing (all Turing)

`cp.async`, bf16, TF32, `m16n8k16`, sparsity, FP8, clusters/TMA — same list as [[hw-t4-sm75]]; use [[tech-async-pipelining-without-cp-async]].

## Toolchain

Turing is the **minimum architecture for CUDA 13** (Volta and older were removed in 13.0) — [[hw-cuda-toolchain-support]].

Confidence is medium: TU116/TU117 FP16-unit behavior and the GeForce half-rate accumulate statement come from architecture documentation and spec sheets and should be confirmed with a microbenchmark on the target card.
