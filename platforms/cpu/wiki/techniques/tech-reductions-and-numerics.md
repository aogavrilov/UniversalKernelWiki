---
id: tech-reductions-and-numerics
type: technique
title: Reductions and numerics on CPUs — summation order, FMA contraction, FTZ/DAZ, bf16/fp16 rounding
architecture: [all]
tags: [reduction, numerics, denormals, fast-math, fma, bf16, fp16, conversion, simd, quantization]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [ts-denormal-slowdowns, tech-autovectorization-and-compiler-flags, tech-simd-intrinsics-by-isa, tech-sve-vector-length-agnostic, tech-softmax-exp-elementwise-fusion, tech-int8-vnni-dotprod-quantization]
---

# Reductions and numerics

SIMD and threads change **the order** in which floating-point numbers are added, and FMA changes **where rounding happens**. Both are legal, both change low-order bits, and both are the usual reason a ported kernel "does not match".

## What changes the result

| Change | Why results differ |
|---|---|
| SIMD width (AVX2 vs AVX-512 vs NEON vs SVE) | the lanes form different partial sums that are combined last |
| Number of accumulators | each accumulator is a separate partial sum |
| Thread count / schedule | partial sums per thread, combined in arbitrary order |
| FMA contraction | `a*b+c` rounds once instead of twice; GCC's default `-ffp-contract=fast` fuses across statements, Clang's `on` only within an expression; x86 builds without `-mfma` do not fuse at all |
| SVE vector length | `svaddv` over 128-bit vs 256-bit vectors sums in different trees: Graviton3 ≠ Graviton4 in the last bits |
| `-ffast-math` | reassociation, reciprocal-based division, no-NaN assumptions — [[tech-autovectorization-and-compiler-flags]] |
| libm / vector-math version | `expf`, `tanhf` implementations differ by a few ulp between libraries |

Typical relative error of a naive fp32 sum of n values is ~ n·ε worst case (ε = 6e-8) and ~√n·ε random; one pairwise or multi-accumulator pass already cuts the first term. Verify kernels against a **double-precision reference** with a tolerance of a few ulp x √n, and test with awkward sizes (0, 1, 7, 33, 1003) because tails are where the order differs.

## Controlling accuracy

1. **Multiple accumulators = pairwise-like summation**: 4–16 SIMD accumulators then a tree — better than one chain *and* faster.
2. **Accumulate in a wider type** when it matters: fp16/bf16 inputs → fp32 accumulators (always); fp32 inputs with 10^8 terms → double or Kahan/Neumaier.
3. **Deterministic parallel sum:** fixed partition by index range (independent of thread count), per-chunk results stored in an array, combined in index order. Avoid `omp reduction` if bitwise reproducibility across thread counts is required.
4. **bf16 conversion:** x86 `vcvtneps2bf16` (AVX512-BF16: Cooper Lake, Zen 4+, Sapphire Rapids+) rounds to nearest even; the portable software version:

```cpp
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }  // RNE (NaN needs special-casing)
static float    bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
```

   Truncating instead of rounding biases sums by up to 1 ulp(bf16) per element. fp16 (`_mm256_cvtps_ph`, F16C; Arm `fcvt`/native fp16 arithmetic with `+fp16`) has a 5-bit exponent: values above 65504 overflow to inf — scale activations.
5. **Compare against a golden implementation** per tier, not per machine; keep the test inputs (exactly representable products, extreme values) in the repository.

## Subnormals (denormals): flush or not

Values below 1.18e-38 (fp32) are subnormal. On many x86 and Arm cores, arithmetic on them takes a microcode/slow path; where decay-to-zero is acceptable you can **flush to zero**.

- x86: MXCSR bits FTZ (outputs) and DAZ (inputs): `_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON); _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);`. Measured: **52x faster** (0.178 s → 0.003 s) for a loop whose data stays subnormal — [[ts-denormal-slowdowns]].
- Arm: `FPCR.FZ` (bit 24) via `mrs/msr fpcr`. Verified under QEMU (`examples/arm_neon_basics.c`).
- Both are **per-thread** state: set them in each worker thread (OpenMP: inside the parallel region), and restore on exit if the thread is shared (libraries should not leave the caller's mode changed).
- GCC/Clang `-ffast-math` makes the executable's startup code set FTZ/DAZ for the whole process: `crtfastmath.o` is linked only when the link line has `-ffast-math`/`-Ofast`/`-funsafe-math-optimizations` and not `-shared` (GCC ≥ 13, Clang; GCC ≤ 12 also linked it into shared libraries); `-mno-daz-ftz` disables it.

### A trap worth knowing: with FZ on, even *reading* a subnormal sees zero

With `FPCR.FZ=1` (Arm) or DAZ (x86), arithmetic, compares and printing of a subnormal value read it as 0 (whether a float→double `fcvt` flushes its input was not verified; with FEAT_AFP and `FPCR.AH=1`, FZ flushes outputs only and `FIZ` governs inputs; half precision uses `FZ16`). The first version of the Arm test in this wiki printed "FZ off → 0" because GCC had moved the compare/convert of the result **below** the `msr fpcr` that enabled FZ. Fix: classify results by their integer bit pattern (`memcpy` to `uint32_t`; integer ops and register moves are never flushed), and treat control-register writes as barriers (compilers do not order FP operations against `msr fpcr`/`ldmxcsr` unless the FP environment is declared accessed — `#pragma STDC FENV_ACCESS ON` is poorly supported by GCC; Clang honors `-ffp-model=strict`).

```c
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static int is_subnormal_bits(uint32_t u) { return (u & 0x7f800000u) == 0 && (u & 0x007fffffu) != 0; }
uint32_t b_off = bits(mul_half(&tiny));                       // before enabling FZ: 0x000571cc (subnormal)
set_fpcr(get_fpcr() | (1ull << 24));                          // FPCR.FZ
uint32_t b_on  = bits(mul_half(&tiny));                       // after: 0x00000000
```

## Where to look next

Vectorized `exp`/softmax accuracy numbers: [[tech-softmax-exp-elementwise-fusion]]. Int8/accumulator overflow rules: [[tech-int8-vnni-dotprod-quantization]]. SVE length effects: [[tech-sve-vector-length-agnostic]].
