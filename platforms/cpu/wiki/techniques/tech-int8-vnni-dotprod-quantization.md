---
id: tech-int8-vnni-dotprod-quantization
type: technique
title: int8 dot products — VNNI, AVX-VNNI, Arm sdot/smmla, and the maddubs saturation trap
architecture: [x86-avx2, x86-avx512, x86-amx, arm-neon, arm-sve, arm-sme]
tags: [int8, quantization, vnni, avx-vnni, avx2, avx512, dotprod, i8mm, neon, sve, simd, conversion, llm-inference]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [ts-avx2-maddubs-saturation, tech-amx-tiles, tech-arm-sme-streaming-mode, pat-int8-matmul-with-zero-points, tech-reductions-and-numerics, hw-isa-comparison, hw-snapdragon-x-and-small-arm, tech-libraries-and-when-not-to-write-kernels]
---

# int8 dot products

int8 weights/activations quarter the memory traffic of fp32 and use dedicated multiply-accumulate-into-int32 instructions. Support by tier (confirm with [[hw-identify-your-cpu]]):

| Tier / CPU | Instruction | MACs per instruction | Notes |
|---|---|---|---|
| x86 AVX2 (Zen 1–3, Intel client without VNNI) | `vpmaddubsw` + `vpmaddwd` (2 instr) | 32 (256-bit) | **u8 x s8 pair sums saturate to int16** — [[ts-avx2-maddubs-saturation]] |
| x86 AVX-VNNI (Alder Lake+, Zen 5) 256-bit | `vpdpbusd ymm` (VEX) | 32 | u8 x s8, 4 products summed per lane into int32, **no saturation** |
| x86 AVX512-VNNI (Cascade Lake+, Ice Lake, Zen 4/5, SPR) | `vpdpbusd zmm` | 64 | same, 512-bit |
| x86 AMX (Sapphire Rapids+) | `tdpbssd` & friends | 16x16x64 = 16384 per instruction | [[tech-amx-tiles]] |
| Arm dotprod (Armv8.2: Graviton2, Apple M1+, Oryon, Pi 5) | `sdot` / `udot` | 16 per 128-bit | signed x signed (or unsigned x unsigned) |
| Arm i8mm (Armv8.6: Apple M2+, Graviton3+, Oryon) | `smmla`, `ummla`, `usmmla`, `usdot` | 32 per 128-bit | 2x8 by 8x2 → 2x2 int32 tile |
| Arm SME (Apple M4/M5) | `smopa` etc. into ZA | large | [[tech-arm-sme-streaming-mode]] |

Intel's newer AVX-VNNI-INT8 (signed x signed `vpdpbssd`) is on Sierra/Clearwater Forest, Arrow Lake, Lunar Lake and Panther Lake, and not on Alder/Raptor/Meteor Lake, Sapphire/Granite Rapids or Zen 4/5; where present it removes the offset trick below — check `lscpu` (`avx_vnni_int8`).

## x86: VNNI vs the AVX2 path (verified)

```cpp
// 64 u8 x s8 products per instruction, accumulated into 16 int32 lanes, no saturation
static int32_t dot_vnni512(const uint8_t* a, const int8_t* b, int n) {   // n multiple of 64
  __m512i acc = _mm512_setzero_si512();
  for (int i = 0; i < n; i += 64)
    acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
  return _mm512_reduce_add_epi32(acc);
}
// AVX-VNNI: the same on ymm without needing AVX-512
acc = _mm256_dpbusd_avx_epi32(acc, _mm256_loadu_si256((const __m256i*)(a + i)), _mm256_loadu_si256((const __m256i*)(b + i)));
// AVX2 fallback: maddubs saturates pair sums to int16
__m256i p16 = _mm256_maddubs_epi16(a_u8, b_s8);
acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
```

Measured in `examples/x86_int8_dot.cpp` (n = 4096): with moderate values every path matches the scalar reference. With all inputs u8 = 255 and s8 = 127 the exact sum is **132,648,960**; VNNI returns it exactly, AVX2 `maddubs` returns **67,106,816** (each adjacent pair 2 x 32385 = 64770 clamps to 32767). Real quantized weights rarely hit this, but activations with outliers can; either clamp u8 activations to ≤ 127 / use 7-bit activations on the AVX2 path, or use VNNI.

`vpdpbusds` (the "s" form) saturates the **int32 accumulator**; `vpdpbusd` wraps on overflow. A u8 × s8 int32 accumulator can overflow beyond K ≈ 65,800 (255·128 per term); s8 × s8 beyond K ≈ 131,000 — accumulate in int32 and convert per block.

## The u8 x s8 offset trick (x86)

`vpdpbusd` takes **unsigned x signed**. With signed activations `a` and signed weights `w`, add 128 to the activations and correct afterwards:

```
sum((a + 128) * w) = sum(a * w) + 128 * sum(w)   =>   sum(a*w) = dpbusd_result - 128 * colsum(w)
```

`colsum(w)` is computed once when weights are packed. Zero-point handling for asymmetric quantization continues in [[pat-int8-matmul-with-zero-points]].

## Weight layout for VNNI

One `vpdpbusd` lane consumes **4 consecutive k values of one output column**: pack weights as `[k/4][n][4]` (the same layout AMX int8 tiles need), then each 32-bit lane of the B register is one column's 4-element group and the A register is one activation group broadcast with `_mm512_set1_epi32(*(int*)a_ptr)`. Pack once, offline.

## Arm: sdot and smmla (verified under QEMU)

```c
// s8 . s8 -> s32: each vdotq_s32 = 16 MACs
int32x4_t acc = vdupq_n_s32(0);
for (int i = 0; i < n; i += 16) acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
int32_t r = vaddvq_s32(acc);

// i8mm: one vmmlaq_s32 = 32 MACs; 2x8 (A rows) by 8x2 (B^T rows) -> 2x2 int32 tile in 4 lanes
int8x16_t a = vcombine_s8(vld1_s8(A + k), vld1_s8(A + K + k));   // [row0[k..k+8], row1[k..k+8]]
int8x16_t b = vcombine_s8(vld1_s8(Bt + k), vld1_s8(Bt + K + k));
acc = vmmlaq_s32(acc, a, b);
```

Compile with `-march=armv8.2-a+dotprod` (sdot) or `-march=armv8.6-a+i8mm` (smmla, usdot); gate with `getauxval(AT_HWCAP) & HWCAP_ASIMDDP` and `AT_HWCAP2 & HWCAP2_I8MM` (macOS: `sysctl hw.optional.arm.FEAT_DotProd` / `FEAT_I8MM`) — [[hw-cpu-toolchain-support]]. Both ran exactly under QEMU; speed not measured. Arm's KleidiAI and Arm Compute Library ship tuned int8 micro-kernels; llama.cpp, XNNPACK and ONNX Runtime already use them — [[tech-libraries-and-when-not-to-write-kernels]].

## Checklist

1. Which tier is the target? (dotprod only → `sdot`; i8mm → `smmla`; VNNI → `vpdpbusd`.)
2. Pre-pack weights into the instruction's native layout; keep activations in the order the instruction reads.
3. Accumulate in int32, then dequantize: `float(acc) * scale_a * scale_w (+ bias)`; do it per block when scales are per block.
4. Test against a scalar int32 reference **with extreme inputs** (all 255 / all 127 / all -128), not only random data.
5. Fuse the dequantize and activation into the epilogue — [[tech-softmax-exp-elementwise-fusion]].
