---
id: hw-ada-sm89
type: hardware
title: Ada Lovelace SM89 — RTX 4060–4090, RTX 6000 Ada, L4, L40, L40S, laptop RTX 40
architecture: [sm89]
tags: [fp8, cp-async, tensor-core, l2-cache, l2-residency, gddr6, workstation, gpu-specs, shared-memory]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [tech-fp8-fp4-ada-blackwell-consumer, hw-ampere-sm86-family, hw-gpu-spec-lookup, tech-benchmarking-methodology]
---

# Ada (compute capability 8.9)

NVIDIA's CUDA GPU list gives 8.9 for RTX 4090, RTX 4060, L4, L40, L40S and RTX 6000 Ada.

## What changed vs Ampere SM86 (CUDA programming guide + Ada tuning guide)

- **FP8 tensor cores** (E4M3/E5M2), 4th-generation; INT4 tensor ops still exist (listed 7.5–8.9) — [[tech-fp8-fp4-ada-blackwell-consumer]].
- **Much larger L2**: AD102 has 98,304 KB (96 MiB), 16x GA102; shipping parts: RTX 4090 72 MB, 4080 64 MB, 4070 Ti/Super 48 MB, 4070 36 MB, 4060 Ti 32 MB, 4060 24 MB (L2 values for non-AD102 parts are from background knowledge). L2 residency management (access-policy windows) is available on 8.x+.
- Same SM limits as SM86 except **24 resident blocks/SM**: 1536 threads, 48 warps, 64K registers, 255 regs/thread, 100 KB shared/SM, **99 KB/block**, 128 KB unified L1/shared.
- Tuning guide: 2x FP32 per cycle per SM compared with SM80 (128 lanes vs 64); SM80 binaries run on SM89 but **recompile for `sm_89`** to use the extra throughput.
- Still **no** TMA, `wgmma`, clusters/DSMEM (those start at 9.0), FP4/FP6 (10.0+).
- `cp.async` pipelines, bf16, TF32, `m16n8k16`, 2:4 sparsity all work exactly as on SM86 — [[tech-cp-async-sm86]].

## Parts (SMs; use `python3 scripts/gpu_info.py "rtx 40" --compact`)

| Chip | Parts |
|---|---|
| AD102 (full 144 SMs) | RTX 4090 (128), RTX 6000 Ada / L40 / L40S (142) |
| AD103 | RTX 4080 (76), 4080 Super (80), 4070 Ti Super (66), 4090 Laptop (76) |
| AD104 | RTX 4070 Ti (60), 4070 Super (56), 4070 (46), L4, 4080 Laptop (58) |
| AD106 / AD107 | RTX 4060 Ti (34), 4060 (24), 4070/4060 Laptop |

L4: 72 W passive card, 24 GB GDDR6, 300 GB/s — the inference successor to the T4; very bandwidth-limited for its compute (datasheet lists 240 tensor cores but 7424 cores = 58 SMs; verify with `deviceQuery`).

## Why the L2 changes how you benchmark

A kernel whose working set fits in 24–96 MB of L2 can exceed the spec DRAM bandwidth. Therefore:

1. For bandwidth benchmarks use buffers **several times larger than L2** (≥ 512 MB on a 4090) or flush L2 between runs, otherwise you measure L2, not DRAM — [[tech-benchmarking-methodology]].
2. For real kernels (small weight matrices, KV-cache tiles, activations) cache residency can give large speedups: set aside L2 with `cudaLimitPersistingL2CacheSize` and an access-policy window.
3. Roofline pictures drawn with DRAM bandwidth underestimate such kernels — [[pat-roofline-and-bandwidth-budget]].

## Other practicalities

- Peak FP32: RTX 4090 ~82.6 TFLOPS at 2.52 GHz; ridge ~82 FLOP/B at 1008 GB/s.
- GeForce parts are listed at half rate for dense FP16-tensor with FP32 accumulate (similar to GeForce Ampere); datasheets for L40 and L40S differ by 2x in dense FP16 tensor TFLOPS, so check the SKU's own datasheet (confidence low) — measure a large cuBLAS GEMM.
- CUDA 11.8+ is needed for `sm_89` (older toolkits fall back to PTX/`sm_86` code). Libraries: FlashAttention 2 supports Ada; Triton and CUTLASS (`-DCUTLASS_NVCC_ARCHS=89`) have SM89 FP8 support — [[tech-attention-on-legacy-gpus]], [[tech-cutlass-cute-on-legacy]].
- RTX 4060/4060 Ti use PCIe x8; 4090 power 450 W (sustained clocks depend on cooling).
