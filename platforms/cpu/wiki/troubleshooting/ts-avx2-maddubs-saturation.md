---
id: ts-avx2-maddubs-saturation
type: troubleshooting
title: int8 results wrong or lower-accuracy on AVX2 but right on VNNI — vpmaddubsw saturates
architecture: [x86-avx2]
tags: [int8, quantization, avx2, vnni, avx-vnni, numerics, simd, intrinsics]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-int8-vnni-dotprod-quantization, pat-int8-matmul-with-zero-points, hw-amd-zen, hw-intel-core-client]
---

# `vpmaddubsw` saturation

**Symptom.** A quantized model or int8 dot product gives slightly wrong results (accuracy drop, mismatch with the scalar reference) only on CPUs using the AVX2 path (Zen 1–3, Intel client without AVX-VNNI, older Xeons) while Cascade Lake/Zen 4/Alder Lake+ with VNNI are exact.

**Cause.** The AVX2 idiom `_mm256_maddubs_epi16(u8, s8)` multiplies bytes and **adds adjacent pairs into int16 with signed saturation**. A pair of products can reach 2 × 255 × 127 = 64,770, above 32,767, and is clamped. `vpdpbusd` (VNNI / AVX-VNNI) sums four products directly into int32 without that intermediate step.

## Measured

`examples/x86_int8_dot.cpp`, n = 4096:

| Inputs | exact result | AVX-512 VNNI | AVX-VNNI | AVX2 `maddubs` + `madd` |
|---|---|---|---|---|
| random moderate (u8 < 100, s8 in ±50) | identical | exact | exact | exact |
| all u8 = 255, all s8 = 127 | 132,648,960 | exact | – | **67,106,816** (every pair clamped to 32,767) |

## Fix

1. **Bound the activations:** quantize activations to 7 bits (0..127) so a pair is ≤ 2 × 127 × 127 = 32,258 < 32,767; most int8 libraries on AVX2 do exactly this (or clamp weights to ±64 for the same reason).
2. Use **VNNI / AVX-VNNI** where available — selected at run time — [[tech-int8-vnni-dotprod-quantization]].
3. Widen before multiplying (`vpmovsxbw` + `vpmaddwd`): exact on every AVX2 CPU, about 2x the instruction cost.
4. Keep the zero-point/offset correction consistent with the bounded range — [[pat-int8-matmul-with-zero-points]].
5. **Test AVX2 and VNNI paths against the same scalar reference with extreme inputs** (all-max, all-min, alternating signs) in CI; random inputs hide the bug.
