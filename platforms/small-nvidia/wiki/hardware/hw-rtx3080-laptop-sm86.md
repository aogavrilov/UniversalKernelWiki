---
id: hw-rtx3080-laptop-sm86
type: hardware
title: GeForce RTX 3080 Laptop GPU (Ampere GA104, SM86) — what the hardware gives you
architecture: [sm86]
tags: [tensor-core, gddr6, shared-memory, registers, occupancy, laptop, power, thermal, feature-matrix, cp-async]
confidence: high
evidence_basis: web-checked
see_also: [hw-arch-comparison, ts-laptop-3080-power-thermal, tech-cp-async-sm86, tech-benchmarking-methodology]
---

# GeForce RTX 3080 Laptop GPU (GA104-775, SM86)

Not to be confused with the desktop RTX 3080 (GA102, 68 SMs) or the **RTX 3080 Ti Laptop** (GA103, 7424 cores).

## Key numbers

| Item | Value |
|---|---|
| Chip | GA104 (full die) |
| SMs | 48 |
| CUDA cores | 6144 (128 FP32 lanes/SM; half of them also do INT32) |
| Tensor cores | 192 (4/SM), 3rd generation |
| Memory | 8 or 16 GB GDDR6, 256-bit |
| Memory bandwidth | **384–448 GB/s depending on the laptop's memory clock** (12–14 Gbps); check `nvidia-smi -q -d CLOCK` |
| L2 | 4 MB |
| Unified L1 + shared per SM | 128 KB; shared up to 100 KB per SM, 99 KB per block (opt-in) |
| Registers per SM | 64K x 32-bit, max 255 per thread |
| Max resident per SM | 1536 threads (48 warps), 16 blocks |
| Power (TGP) | set by the laptop vendor, commonly ~80–150 W (+Dynamic Boost) |
| Clocks | roughly 0.78–1.25 GHz base/boost range listed by reviewers for lower TGP; up to ~1.7 GHz boost on high-TGP models |

Peak formulas (use your measured SM clock `f`):

- FP32 peak = `6144 x 2 x f` (e.g. ~18 TFLOPS at 1.5 GHz).
- Tensor FP16, FP32-accumulate, dense: GeForce parts run this at half the FP16-accumulate rate. Estimate `48 SM x 256 FMA/clk x 2 x f` (~37 TFLOPS at 1.5 GHz). Confidence: medium — verify with a cuBLAS GEMM.

## What Ampere adds over Turing/Volta

- **`cp.async`** (LDGSTS): global→shared copies that bypass registers — [[tech-cp-async-sm86]].
- **bf16 and TF32** tensor math, `mma.m16n8k16` FP16/bf16, INT8 `m16n8k32` — [[tech-tensor-core-mma-by-arch]].
- **2:4 structured sparsity** on tensor cores — [[tech-sparsity-2-4-sm86]].
- FlashAttention 2 and PyTorch's flash SDPA backend run here (SM80+) — [[tech-attention-on-legacy-gpus]].
- Larger unified L1/shared than Turing, plus async-barrier primitives.

## What is NOT available on SM86

- TMA, `wgmma`, thread-block clusters, distributed shared memory, FP8 tensor cores (Hopper/Ada+), `tcgen05` (Blackwell). SM86 is *consumer Ampere*: it also lacks A100's 164 KB shared memory (A100 is SM80) and its full-rate FP32-accumulate tensor throughput.
- Kernels tuned for A100 (SM80) typically need smaller tiles/fewer pipeline stages here because of 99 KB shared memory per block — [[pat-gemm-tile-configs-by-arch]].

## Laptop-specific realities

1. Sustained performance is governed by **TGP, Dynamic Boost, temperature and the MUX/Optimus setup**, not by the "RTX 3080" label — see [[ts-laptop-3080-power-thermal]].
2. 8 GB vs 16 GB variants exist; the Windows desktop takes ~0.5–1 GB of VRAM.
3. On Windows the display driver (WDDM) enforces a ~2 s TDR kernel timeout when the GPU also drives a display — [[ts-wsl2-windows-cuda-gotchas]].
4. 48 SMs: wave quantization — [[tech-split-k-stream-k-and-wave-quantization]].
5. Benchmarks are noisy; follow [[tech-benchmarking-methodology]].
