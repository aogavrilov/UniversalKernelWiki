---
id: hw-t4-sm75
type: hardware
title: Tesla T4 (Turing, TU104, SM75) — what the hardware gives you
architecture: [sm75]
tags: [tensor-core, gddr6, shared-memory, registers, occupancy, power, feature-matrix, int8]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [hw-arch-comparison, ts-t4-clock-throttling, tech-int8-int4-quantization-turing]
---

# Tesla T4 (SM75)

## Key numbers

| Item | Value |
|---|---|
| SMs | 40 |
| FP32 cores | 2560 (64/SM) |
| Tensor cores | 320 (8/SM), 2nd generation |
| Memory | 16 GB GDDR6, 256-bit, ~320 GB/s |
| L2 | 4 MB |
| Unified L1 + shared per SM | 96 KB; shared carve-out 32 or 64 KB |
| Registers per SM | 64K x 32-bit, max 255 per thread |
| Max resident per SM | 1024 threads (32 warps), 16 blocks |
| Board power | 70 W, passively cooled |
| Peak FP32 | ~8.1 TFLOPS (at 1590 MHz boost; sustained clocks are lower) |
| Peak tensor | FP16 ~65 TFLOPS, INT8 ~130 TOPS, INT4 ~260 TOPS |

Ridge point: about 25 FLOP/B (FP32), about 200 FLOP/B (tensor FP16) at peak numbers. Under the 70 W cap real clocks are usually well below boost — see [[ts-t4-clock-throttling]].

## What Turing added over Volta

- **`ldmatrix`** (warp-wide shared→register fragment loads) and the HMMA shape `mma.m16n8k8` for FP16: [[tech-ldmatrix-and-smem-layout]], [[tech-tensor-core-mma-by-arch]].
- **Integer tensor cores**: `m8n8k16` (INT8), `m8n8k32` (INT4), `m8n8k128` (1-bit). This is why T4 is an inference/quantization card: [[tech-int8-int4-quantization-turing]].
- Concurrent FP32 + INT32 execution (separate INT32 datapath), improved unified cache.
- Smaller SM than Volta in threads (1024 vs 2048 per SM) and shared memory (64 KB vs 96 KB).

## What is NOT available on SM75

- `cp.async`, `mma.m16n8k16` (FP16), bf16, TF32, 2:4 sparsity, clusters, TMA, `wgmma`, FP8. Use register-staged double buffering — [[tech-async-pipelining-without-cp-async]].
- FlashAttention 2 (requires SM80+). FlashAttention 1.x supports Turing — [[tech-attention-on-legacy-gpus]].
- bf16: no hardware support; frameworks may emulate it slowly — [[ts-bf16-slow-or-unsupported]].

## Practical consequences

1. The bottleneck is usually **power and bandwidth**, not peak math: measure sustained SM clock under load.
2. Weight-only INT4/INT8 plus FP16 compute is the typical LLM-serving recipe; decode is bandwidth-bound at ~320 GB/s — [[pat-decode-gemv-memory-bound]].
3. 40 SMs: few waves for small GEMMs; tile choice and split-K matter — [[tech-split-k-stream-k-and-wave-quantization]].
4. Shared memory above 48 KB/block needs opt-in, max 64 KB.
5. Compatible with CUDA 12.x and 13.x (Turing is the floor of CUDA 13) — [[hw-cuda-toolchain-support]].
