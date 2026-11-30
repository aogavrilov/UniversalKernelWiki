---
id: tech-bf16-fp16-mixed-precision-cpu
type: technique
title: bf16 and fp16 on CPUs — which hardware helps, conversion code, accumulate-in-fp32 rules
architecture: [x86-avx2, x86-avx512, x86-amx, arm-neon, arm-sve, arm-sme]
tags: [bf16, fp16, f16c, conversion, quantization, amx, avx512, neon, sve, numerics, llm-inference, memory-bound]
confidence: medium
evidence_basis: official-doc+knowledge
needs_verification: true
see_also: [hw-isa-comparison, tech-reductions-and-numerics, tech-int8-vnni-dotprod-quantization, tech-amx-tiles, pat-decode-gemv-memory-bound-cpu, hw-cpu-toolchain-support]
---

# bf16 and fp16 on CPUs

Half-width floats halve memory traffic — the main benefit for memory-bound decode and elementwise work — and some CPUs also have native instructions that compute on them. **bf16** has fp32's 8-bit exponent and a 7-bit mantissa; **fp16** has a 5-bit exponent (max 65504) and a 10-bit mantissa.

## Hardware support (confirm with [[hw-identify-your-cpu]])

| Capability | x86 | Arm |
|---|---|---|
| convert only (fp16 ↔ fp32) | **F16C** (`vcvtph2ps`/`vcvtps2ph`; Zen 1+, Ivy Bridge+) | `fcvtl`/`fcvtn` (all Armv8) |
| bf16 convert | AVX512-BF16 `vcvtneps2bf16` (Cooper Lake, Zen 4+, Sapphire Rapids+); without it, shift/round in integer code | `bfcvt` (`+bf16`) |
| bf16 dot / matrix | `vdpbf16ps` (AVX512-BF16); AMX `tdpbf16ps` — [[tech-amx-tiles]] | `bfdot`, `bfmmla` (`+bf16`: Apple M2+, Graviton3+, Oryon) |
| native fp16 arithmetic | **AVX512-FP16** (Sapphire Rapids+, Granite Rapids; not on AMD); AMX-FP16 on Granite Rapids | `+fp16` (Armv8.2: Graviton2, Apple M1+, Pi 5): `vfmaq_f16` 8 lanes per vector |
| none (Zen 1–3 AVX2 etc.) | convert to fp32 with F16C, compute in fp32 | Cortex-A72 (Pi 4): no arithmetic fp16 |

Zen 4/5 have AVX512-BF16 but **no** AVX512-FP16 — [[hw-isa-comparison]].

## Rules

1. **Store narrow, compute wide.** Keep weights/activations in bf16/fp16; widen to fp32 after the load; accumulate in fp32. A fp16 or bf16 accumulator over thousands of terms loses most of its digits.
2. **Use native dot instructions when present** (`vdpbf16ps`, `bfdot`/`bfmmla`, AMX): they multiply bf16 pairs and add into fp32 in one step, which is both faster and the accumulation precision you want. With `FPCR.EBF=0` (the default) `bfdot`/`bfmmla` follow BFloat16 rounding rules, flush denormals and are unfused, so results are not bit-identical to an fp32 FMA chain; extended behaviour needs FEAT_EBF16.
3. **Conversion code (portable fallback, round-to-nearest-even):**

```cpp
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }
static float    bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
```

   Widening bf16 → fp32 is a 16-bit left shift (`_mm512_slli_epi32(_mm512_cvtepu16_epi32(x), 16)`); it is almost free.
4. **fp16 range:** inputs above 65504 become inf; scale before converting. bf16 has fp32 range but 3 decimal digits.
5. **Native fp16 on Arm** (verified under QEMU: `vfmaq_f16(0.5, 1.5, 2.0)` lane = 3.5):

```c
float16x8_t r = vfmaq_f16(vdupq_n_f16(0.5f), vdupq_n_f16(1.5f), vdupq_n_f16(2.0f));   // needs -march=armv8.2-a+fp16
```

   8 lanes per instruction: up to 2x the FLOP rate of fp32 NEON where accuracy allows; the conversion rules above still apply for accumulations.
6. **Memory-bound effect:** decode over bf16/fp16 weights reads half the bytes of fp32; quantized int4/int8 cut further — [[pat-decode-gemv-memory-bound-cpu]], [[tech-int8-vnni-dotprod-quantization]].
7. **Frameworks:** PyTorch CPU autocast bf16 and oneDNN use AVX512-BF16/AMX where present; on CPUs without native bf16 instructions bf16 can be **slower** than fp32 because of the software conversions — benchmark per target.
8. Numerical comparison against fp32 should use tolerances scaled to the format (bf16 ≈ 4e-3 relative, fp16 ≈ 1e-3) — [[tech-reductions-and-numerics]].
