---
id: hw-pascal-sm60-sm61
type: hardware
title: Pascal — Tesla P100 (SM60) and GTX 10xx / Titan X / P40 / P4 (SM61)
architecture: [sm60, sm61]
tags: [cuda-core, dp4a, fp16, shared-memory, registers, hbm2, gpu-specs, cuda-version, feature-matrix]
confidence: high
evidence_basis: web-checked
see_also: [tech-cuda-core-paths-no-tensor-cores, hw-cuda-toolchain-support, hw-gpu-spec-lookup, hw-arch-comparison]
---

# Pascal (two very different sub-architectures)

No Pascal GPU has tensor cores, `cp.async`, `ldmatrix`, bf16 or independent thread scheduling. All work is done on CUDA cores.

| Item | GP100 — **SM60** (Tesla P100) | GP102/104/106/107 — **SM61** (GTX 1050–1080 Ti, Titan X/Xp, P40, P4) |
|---|---|---|
| FP32 cores / SM | 64 | 128 |
| FP64 rate | 1/2 of FP32 (32 FP64 cores/SM) | 1/32 (4 FP64 cores/SM) |
| **FP16 rate** | **2x FP32** via packed `half2` (HFMA2) | **1/64 of FP32** — do not use FP16 math on GTX 10xx |
| INT8 `__dp4a` / `__dp2a` | not available | **available** (4 INT8 MACs per lane per instruction) |
| Shared memory / SM | 64 KB | 96 KB |
| Shared memory / block | 48 KB | 48 KB |
| Registers | 64K x 32-bit/SM, 255 per thread | same |
| Max warps / blocks per SM | 64 / 32 | 64 / 32 |
| Global loads cached in L1 by default | yes (L1/tex) | **no** — L2 only unless compiled with `-Xptxas -dlcm=ca` |
| Memory | HBM2, 4096-bit, 732 GB/s (16 GB; 12 GB version 549 GB/s) | GDDR5/GDDR5X, 112–484 GB/s |
| NVLink | up to 4 links (SXM2) | none |

Sources: NVIDIA Pascal Tuning Guide (the table above) and the Tesla/GeForce 10-series specifications. Per-card SMs/bandwidth: `python3 scripts/gpu_info.py p100` / `1080ti` / `p40` — [[hw-gpu-spec-lookup]].

## Peak examples (reference boost)

- P100 SXM2: 56 SMs x 64 x 2 x 1.48 GHz = ~10.6 TFLOPS FP32, ~21 TFLOPS FP16 (`half2`), 732 GB/s → FP32 ridge ~14 FLOP/B.
- P40: 30 SMs x 128 x 2 x 1.53 GHz = ~11.8 TFLOPS FP32, ~47 TOPS INT8 (dp4a), 345.6 GB/s → very bandwidth-limited (ridge ~34 FLOP/B).
- GTX 1080 Ti: ~11.3 TFLOPS FP32, 484 GB/s.

## Consequences

1. **Which dtype**: P100 → FP16 (`half2`) or FP32; GTX 10xx / P40 / P4 → FP32 or **INT8 through dp4a** (P40/P4 were NVIDIA's INT8 inference cards). See [[tech-cuda-core-paths-no-tensor-cores]].
2. **Pipelining**: register-staged double buffering — [[tech-async-pipelining-without-cp-async]].
3. **Caching**: on SM61 add `-Xptxas -dlcm=ca` (or use `__ldg`) when a kernel benefits from L1 caching of global loads.
4. **Lock-step warps** (no independent thread scheduling): old warp-synchronous code may "work" here and break on Volta+; write `*_sync` intrinsics anyway — [[tech-warp-shuffle-reductions]].
5. **Toolchain**: CUDA 13.0 removed offline compilation and library support for Maxwell, Pascal and Volta; use CUDA 12.x (cu12x framework builds) — [[hw-cuda-toolchain-support]]. NVIDIA has declared these architectures feature-complete, so no new features will arrive.
6. **Libraries**: FlashAttention, Marlin-style INT4 kernels, bf16 paths and current Triton releases generally do not target Pascal; expect PyTorch SDPA `math`/mem-efficient fallbacks (verify per version) — [[tech-attention-on-legacy-gpus]].
7. **Bandwidth-bound work** (decode, elementwise): use vectorized loads; P100's HBM2 makes it the fastest memory system in this family — [[pat-decode-gemv-memory-bound]].
