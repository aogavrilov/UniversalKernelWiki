---
id: tech-simd-intrinsics-by-isa
type: technique
title: SIMD intrinsics side by side — AVX2, AVX-512, NEON, SVE (load, FMA, reductions, tails, shuffles)
architecture: [x86-avx2, x86-avx512, arm-neon, arm-sve]
tags: [simd, intrinsics, avx2, avx512, neon, sve, fma, masks, shuffle, permute, gather, reduction, alignment]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-gemm-microkernel-and-blocking, tech-reductions-and-numerics, tech-sve-vector-length-agnostic, tech-portable-simd-highway, tech-autovectorization-and-compiler-flags, ts-accumulator-spills-and-register-pressure, hw-isa-comparison]
---

# SIMD intrinsics side by side

Use intrinsics when the compiler's auto-vectorization is not enough ([[tech-autovectorization-and-compiler-flags]]) and you want the exact instruction mix. All snippets below were compiled and run: x86 natively, NEON under QEMU (`examples/x86_simd_basics.cpp`, `examples/arm_neon_basics.c`).

## Idiom table

| Operation | AVX2 + FMA | AVX-512 | NEON | SVE |
|---|---|---|---|---|
| unaligned load | `_mm256_loadu_ps` | `_mm512_loadu_ps` | `vld1q_f32` | `svld1(pg, p)` |
| `c += a*b` | `_mm256_fmadd_ps(a, b, c)` | `_mm512_fmadd_ps(a, b, c)` | `vfmaq_f32(c, a, b)` — **accumulator first** | `svmla_f32_x(pg, c, a, b)` |
| scalar broadcast | `_mm256_broadcast_ss(p)` | `_mm512_set1_ps(x)` (compiler folds `{1to16}` into the FMA's memory operand) | `vdupq_n_f32`, or `vfmaq_laneq_f32(c, b, a, lane)` to FMA by one lane of a vector | `svdup_f32`, `svmla_n_f32_x` |
| horizontal sum | manual 3-step (below) | `_mm512_reduce_add_ps` (a compiler-generated sequence) | `vaddvq_f32` | `svaddv_f32` |
| tail elements | scalar loop, or `_mm256_maskload_ps` with an integer mask vector | `_mm512_maskz_loadu_ps(mask, p)` | scalar loop | `svwhilelt_b32` predicate |
| select / blend | `_mm256_blendv_ps` | masked ops (`_mm512_mask_*`) | `vbslq_f32` | `svsel` |
| cross-lane permute | `_mm256_permutevar8x32_ps`, `_mm256_permute2f128_ps` | `_mm512_permutexvar_ps`, `_mm512_permutex2var_ps` | `vzip`/`vuzp`/`vtrn`, `vqtbl1q_u8` | `svtbl`, `svzip` |
| gather | `_mm256_i32gather_ps` | `_mm512_i32gather_ps` | none (scalar loads + `vsetq_lane`) | `svld1_gather_*` |

## Rules that bite

1. **Operand order differs.** x86 `fmadd(a, b, c)` = `a*b + c`; NEON `vfmaq_f32(c, a, b)` = `c + a*b`. Porting by search-and-replace silently computes the wrong thing when `c` and `a` have the same type.
2. **AVX2 shuffles are per 128-bit lane.** `unpack*` and `shuffle_ps` never cross the halves; moving data between halves needs `permute2f128` or `permutevar8x32`. An 8x8 transpose is unpack → shuffle → `permute2f128` (full code in `examples/x86_simd_basics.cpp`; 8.3x speed-up inside a blocked transpose — [[tech-cache-blocking-and-tiling]]).
3. **Independent accumulators.** A reduction `s = fma(a, b, s)` is a dependency chain. Chains needed to saturate the FMA units = FMA latency x FMAs per cycle, which is about 4 x 2 = 8 on typical 2-FMA x86 cores and more on wide Arm cores (Apple: 4 pipes). Four accumulators (below) are enough for a memory-bound dot product, not for a compute-bound micro-kernel — [[tech-gemm-microkernel-and-blocking]].
4. **Keep accumulators in named variables**, not arrays of vectors; GCC can spill an array into the stack inside the loop — [[ts-accumulator-spills-and-register-pressure]].
5. **Horizontal sums once, outside the loop.** They are shuffle-heavy; the summation order also changes the rounding — [[tech-reductions-and-numerics]].
6. **AVX-512 is not only width.** 32 registers, mask registers (no scalar tail, no fault on masked-off lanes), `vpermt2ps`, scatter, `vpternlog`. On Zen 4 (256-bit datapath) and Intel client parts with one 512-bit FMA the *peak FLOP/cycle* is the same as AVX2, but instruction count drops — [[hw-isa-comparison]]. `vpcompress*` to **memory** is reported to be very slow on Zen 4: compress into a register and store separately (low confidence; measure).
7. **Mixing legacy SSE and VEX code:** let the compiler insert `vzeroupper`; hand-written assembly must do it before calling non-VEX code.
8. **Alignment:** `loadu` costs nothing extra on aligned data in current cores; loads crossing a cache line cost more (64 B on x86, 128 B on Apple — [[hw-cpu-memory-hierarchy]]). Streaming stores need 16/32/64-byte alignment — [[tech-prefetch-nontemporal-and-huge-pages]].

## AVX2: 4-accumulator dot product and horizontal sum

```cpp
static inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);                         // 8 -> 4
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));      // 4 -> 2
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));  // 2 -> 1
  return _mm_cvtss_f32(lo);
}
static float dot_avx2(const float* a, const float* b, size_t n) {
  __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
  }
  for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  float r = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  for (; i < n; ++i) r += a[i] * b[i];             // scalar tail
  return r;
}
```

## AVX-512: masked tail instead of a scalar loop

```cpp
for (; i < n; i += 16) {
  size_t rem = n - i;
  __mmask16 m = rem >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << rem) - 1);
  s0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), s0);
}
```

Masked-off lanes read as zero and do not fault on an unmapped page. Tested with n = 0, 1, 7, 8, 31, 32, 33, 100, 1003, 4096.

## NEON: same shape, accumulator-first FMA

```c
float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
for (; i + 16 <= n; i += 16) {
  s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
  s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
  s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
  s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
}
float r = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
```

On SVE the tail disappears with a predicate — [[tech-sve-vector-length-agnostic]]. To write one source for all of them — [[tech-portable-simd-highway]].
