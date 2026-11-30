---
id: hw-snapdragon-x-and-small-arm
type: hardware
title: Snapdragon X (Oryon) on Windows on Arm, Raspberry Pi 4/5 and other small Arm CPUs
architecture: [arm-neon, arm-sve]
tags: [snapdragon, raspberry-pi, aarch64, neon, dotprod, i8mm, bf16, windows, emulation, thermal, bandwidth, llm-inference]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-isa-comparison, ts-x86-emulation-on-arm, hw-cpu-toolchain-support, pat-decode-gemv-memory-bound-cpu, tech-int8-vnni-dotprod-quantization]
---

# Snapdragon X and small Arm CPUs

## Qualcomm Oryon (Snapdragon X / X2, Windows on Arm)

| Part | Cores | Clocks | Memory | Notes |
|---|---|---|---|---|
| X Elite X1E-80-100 (2024) | 12 Oryon, 3 clusters of 4 | 3.4 GHz all-core, 4.0 GHz dual-core boost | LPDDR5X-8448, 128-bit ≈ 135 GB/s | 42 MB total cache; Armv8.7-A (web-checked) |
| X Plus (8/10 cores) | 8–10 | up to 3.4–4.0 GHz | same bus | binned |
| X2 Elite Extreme (Q1 2026) | 12 prime + 6 performance | up to 5.0 GHz | LPDDR5X-9523, 192-bit (≈ 228 GB/s, background) | 53 MB cache; Oryon gen 3 adds SVE/SVE2 (Chips and Cheese) and an SME-compatible matrix engine per cluster (Tom's Hardware: "supports SME"; Geekbench 6.5 adds SME); SME2 unconfirmed |

- **NEON only on Oryon v1:** 4 x 128-bit FMA pipes (32 FP32 FLOP/cycle/core), dotprod, i8mm, bf16, fp16; **no SVE, no SME** — plan on NEON kernels for X1 parts. **X2 Elite (Oryon gen 3)** reportedly adds SVE/SVE2 (four 128-bit vector ALUs with FMA) and an SME-compatible matrix engine; detect these at run time rather than by marketing name — [[hw-identify-your-cpu]]. SME2 and the streaming vector length are not confirmed here.
- **Windows on Arm:** build native `ARM64` (MSVC `arm64_neon.h` intrinsics, `/arch:armv8.2` or newer) or `ARM64EC`. x64 apps run under the **Prism** emulator, which now exposes AVX, AVX2, BMI, FMA and F16C to emulated x64 apps (announced in Insider build 27744; generally rolled out to Windows 11 24H2+ on 5 Dec 2025; Microsoft documents no AVX-512). Emulated code is much slower than native NEON — [[ts-x86-emulation-on-arm]].
- Python wheels, ONNX Runtime, llama.cpp and PyTorch need `win_arm64` builds; many published binaries are x64 only.
- Laptop power rules apply: plugged-in vs battery changes sustained clocks — [[ts-cpu-laptop-power-thermal]].

## Raspberry Pi 4 and 5 (and similar boards)

| Board | Cores | ISA | Memory | Bandwidth |
|---|---|---|---|---|
| Pi 4 | 4 x Cortex-A72, 1.5–1.8 GHz | Armv8.0 NEON only — **no dotprod, no fp16 arithmetic** | LPDDR4-3200, 32-bit | ≈ 12.8 GB/s |
| Pi 5 | 4 x Cortex-A76, 2.4 GHz | Armv8.2: **dotprod + fp16**; no bf16/i8mm | LPDDR4X-4267, 32-bit | ≈ 17 GB/s |

- Memory-bound workloads dominate: a 4-bit 7B model (≈ 4 GB) caps at roughly 17 / 4 ≈ 4 tokens/s on a Pi 5 at 100% of spec bandwidth; real numbers are lower — [[pat-decode-gemv-memory-bound-cpu]].
- Build with `-mcpu=cortex-a76` (Pi 5) or `-mcpu=cortex-a72` (Pi 4); on Pi 5 use `sdot` kernels and fp16 NEON where accuracy allows — [[tech-int8-vnni-dotprod-quantization]].
- **Thermal throttling is common without a heatsink/fan.** Check `vcgencmd measure_temp` and `vcgencmd get_throttled` during benchmarks — [[tech-benchmarking-methodology-cpu]].
- A 64-bit OS is required for AArch64 NEON code paths in most frameworks.

## Others

Android phone SoCs (Cortex-X/A, Snapdragon 8 Elite with Oryon cores, Dimensity) have the same ISA families (NEON + dotprod + i8mm; SVE2 on newer Cortex) but are thermally constrained and not covered in depth here.
