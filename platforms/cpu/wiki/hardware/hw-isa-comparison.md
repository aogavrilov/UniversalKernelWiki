---
id: hw-isa-comparison
type: hardware
title: Feature matrix — which SIMD, dot-product and matrix extensions each CPU family has
architecture: [all]
tags: [feature-matrix, simd, avx2, avx512, vnni, avx-vnni, amx, neon, sve, sme, dotprod, i8mm, bf16, fp16, fma]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-cpu-spec-lookup, hw-cpu-toolchain-support, hw-identify-your-cpu, hw-intel-core-client, hw-intel-xeon-avx512-amx, hw-amd-zen, hw-apple-silicon, hw-arm-neoverse-graviton, hw-snapdragon-x-and-small-arm]
---

# Feature matrix

This wiki groups CPUs into six **tiers** (the `architecture:` ids on every page): `x86-avx2`, `x86-avx512`, `x86-amx`, `arm-neon`, `arm-sve`, `arm-sme`. A tier says what the widest useful vector/matrix ISA is; the family tables below say what each micro-architecture really does. Always confirm on the machine — [[hw-identify-your-cpu]].

## x86-64

| Family | Widest vector | FP32 FLOP/cycle/core | AVX-512 | Int8 dot (VNNI) | bf16 / fp16 | Matrix unit |
|---|---|---|---|---|---|---|
| Zen 1 / Zen+ | AVX2 (two 128-bit halves) | 16 | no | no | F16C convert only | – |
| Zen 2, Zen 3 | AVX2 256-bit, 2 FMA | 32 | no | no | F16C convert only | – |
| Zen 4 | AVX-512, **256-bit datapath** (2 cycles per op) | 32 | yes (no FP16) | AVX512-VNNI | AVX512-BF16 | – |
| Zen 5 desktop / EPYC 9005 | AVX-512, **512-bit datapath** | 64 | yes | AVX512-VNNI + AVX-VNNI | AVX512-BF16 (faster) | – |
| Zen 5 mobile (Strix Point) | AVX-512 on 256-bit FP pipes (double-pumped) | 32 | yes | yes | yes | – |
| Skylake … Comet Lake client | AVX2 (exceptions with AVX-512: Cannon Lake, Ice Lake mobile, Skylake-X/Cascade Lake-X HEDT) | 32 | no | no | convert only | – |
| Skylake-SP / Cascade Lake | AVX-512 (2 FMA on Platinum, Gold 6xxx and Gold 5122; 1 on other Gold 5xxx, Silver, Bronze — check ARK) | 64 (32) | yes | Cascade Lake+ | Cooper Lake: BF16 | – |
| Ice Lake-SP | AVX-512, 2 FMA | 64 | yes | yes | – | – |
| Tiger / Rocket Lake client | AVX-512, 1 FMA | 32 | yes | yes | – | – |
| Alder / Raptor / Meteor Lake | AVX2 (AVX-512 **disabled** on hybrids) | 32 | no | **AVX-VNNI** (256-bit) | – | – |
| Sapphire / Emerald Rapids | AVX-512, 2 FMA | 64 | yes + FP16 + BF16 | yes | yes (AVX512-FP16 and BF16) | **AMX** int8, bf16 |
| Granite Rapids (Xeon 6 P) | AVX-512, 2 FMA | 64 | yes + FP16 | yes | yes | **AMX** + AMX-FP16 |
| Lion Cove (Arrow / Lunar Lake), Cougar Cove (Panther Lake) | AVX2 (+ AVX-NE-CONVERT) | 32 | **no** | AVX-VNNI + AVX-VNNI-INT8 | – | – |

Web-checked: Zen 5 desktop/server datapath, Strix Point 256-bit FP pipes, Arrow Lake AVX-512 disabled and AVX-VNNI/IFMA present, Granite Rapids AMX-FP16 and AVX512-FP16. Other rows are from background knowledge. Intel Nova Lake (expected late 2026) is reported to bring AVX10.2 and APX to consumer parts; the sources are expectations, not confirmed — treat as unverified.

## AArch64

| Family | NEON | SVE / SME | Dot / i8mm / bf16 / fp16 | FP32 FLOP/cycle/core |
|---|---|---|---|---|
| Cortex-A72 (Raspberry Pi 4) | 128-bit | – | none of these (Armv8.0) | not tabulated |
| Neoverse N1 / Cortex-A76 (Graviton2, Altra, Pi 5) | 2 x 128-bit | – | dotprod + fp16 (Armv8.2); no bf16, no i8mm | 16 |
| Apple M1 | 4 x 128-bit | – | dotprod, fp16; no bf16, no i8mm | 32 |
| Apple M2 / M3 | 4 x 128-bit | – | + bf16, + i8mm (Armv8.6) | 32 |
| Apple M4 / M5 | 4 x 128-bit | **SME** (streaming vector length 512-bit), no SVE outside streaming mode | + i8mm, bf16 | 32 (NEON) |
| Snapdragon X (Oryon v1) | 4 x 128-bit | none | dotprod, i8mm, bf16, fp16 | 32 |
| Snapdragon X2 Elite (Oryon gen 3) | 4 x 128-bit | **SVE/SVE2** (reported), SME-compatible matrix engine per cluster (SME2 unconfirmed) | as v1 | 32 |
| Neoverse V1 (Graviton3) | 128-bit | **SVE 2 x 256-bit** | bf16, i8mm | 32 |
| Neoverse N2 / V2 / V3 (Graviton4/5, Grace, Cobalt) | 128-bit | **SVE2 128-bit** | bf16, i8mm | 32 (V2 and V3; N2 less) |

Web-checked: SVE widths of V1/V2/N2 (Wikipedia Neoverse page), M4 SME with 512-bit streaming vector length and 2008 GFLOPS single P-core FMOPA (Jena microbenchmarks), M4 Armv9.2 without SVE, Oryon generations. V1 NEON can use all four FP pipes, so its FP32 peak equals SVE-256 (Arm/AWS docs, LLVM and GCC tuning tables); V3 four FP pipes and SVE2 at 128 bits (Arm V3 optimization guide); Oryon gen 3 SVE/SVE2 and SME-compatible engine (Chips and Cheese, Tom's Hardware). Core-level FLOP/cycle for Apple and Oryon v1 is from background knowledge.

## What this means

- **Register file**: AVX2 has 16 ymm registers; AVX-512 has 32 zmm plus 8 mask registers (and 32 xmm/ymm with AVX512VL); NEON has 32 x 128-bit; SVE has 32 Z + 16 predicate registers; SME adds the ZA tile array. Micro-kernel shapes follow — [[pat-gemm-tile-configs-by-isa]].
- **Equal peak, different code**: Zen 4 AVX-512 does not raise FP32 peak versus AVX2, but still helps via masking, 32 registers and `vpermt2`/`vpcompress`; Intel client AVX-512 (one FMA) behaves similarly — [[tech-simd-intrinsics-by-isa]].
- **Int8**: use VNNI (x86), `sdot`/`smmla` (Arm), AMX tiles or SME where present — [[tech-int8-vnni-dotprod-quantization]], [[tech-amx-tiles]], [[tech-arm-sme-streaming-mode]].
- **Dispatch at run time**; never assume `-march=native` binaries are portable — [[tech-runtime-dispatch-and-multiversioning]], [[ts-illegal-instruction-sigill]].
