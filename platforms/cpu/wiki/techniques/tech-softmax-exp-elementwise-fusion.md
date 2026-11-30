---
id: tech-softmax-exp-elementwise-fusion
type: technique
title: Vectorized exp, fused softmax and elementwise epilogues on CPUs (AVX2, verified)
architecture: [x86-avx2, x86-avx512, arm-neon]
tags: [softmax, elementwise, fusion, attention, layernorm, numerics, avx2, fma, simd, reduction, intrinsics, memory-bound]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-reductions-and-numerics, tech-simd-intrinsics-by-isa, tech-autovectorization-and-compiler-flags, tech-cache-blocking-and-tiling, pat-decode-gemv-memory-bound-cpu]
---

# Vectorized exp and fused softmax

Softmax, GELU/SiLU, layernorm and attention scores are elementwise or row-wise passes that are bound by `exp`, division or memory traffic, not by FMA throughput. The scalar libm call (`std::exp`) is the first thing to remove.

## expf in 20 lines (AVX2 + FMA, Cephes-style)

Range reduction `x = n·ln2 + r`, a degree-5 polynomial for `e^r`, and the exponent bit trick `2^n`:

```cpp
static inline __m256 exp256(__m256 x) {
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));      // clamp: no overflow in the exponent trick
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);                                 // r = x - n*ln2, ln2 split in two constants
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 p = _mm256_set1_ps(1.9875691500E-4f);
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.3981999507E-3f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(8.3334519073E-3f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(4.1665795894E-2f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.6666665459E-1f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(5.0000001201E-1f));
  p = _mm256_fmadd_ps(_mm256_mul_ps(p, x), x, _mm256_add_ps(x, _mm256_set1_ps(1.0f)));      // e^r ~ 1 + r + r^2 p(r)
  __m256i n = _mm256_cvtps_epi32(fx);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23)));   // * 2^n
}
```

Measured (`examples/x86_softmax_exp.cpp`, no `-ffast-math`): **max relative error 1.15e-7** over [-80, 20] (about 1 fp32 ulp), including the subnormal tail down to -87. For inputs below -87.3 it returns the clamp value (~1e-38, effectively 0 — fine for softmax, wrong if you need true underflow semantics). The same recipe works with NEON (`vfmaq_f32`, `vcvtnq_s32_f32`, `vshlq_n_s32`) and AVX-512 (`_mm512_roundscale_ps`, `_mm512_scalef_ps` replaces the bit trick); those ports were not run here.

Shortcut: `-O3 -ffast-math` makes GCC call glibc's vector `expf` (libmvec `_ZGVdN8v_expf`, seen in the assembly) — try it before writing your own, and compare its error.

## Fused three-pass softmax for one row

```cpp
// pass 1: max;  pass 2: e = exp(x - max), accumulate sum, write e;  pass 3: scale by 1/sum
for (i...) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
float mx = hmax(vmax);
for (i...) { __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(x + i), bm)); _mm256_storeu_ps(y + i, e); vs = _mm256_add_ps(vs, e); }
float inv = 1.0f / hsum(vs);
for (i...) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), _mm256_set1_ps(inv)));
```

Result on 2000 rows x 4096 floats (one thread, VM): scalar `std::exp` softmax vs this AVX2 version **4.2x faster**, max relative difference between them ~1e-7 (the row fits in L1/L2, so passes 2 and 3 read from cache). Subtracting the max is mandatory for stability; keep the row resident in L1 across the passes (rows up to ~8K floats) — [[tech-cache-blocking-and-tiling]].

## Fusion rules

1. **Fuse into the producer's epilogue.** Apply bias, scale, activation and the int8 dequantization while the GEMM tile is still in registers/L1 instead of writing it out and re-reading it — each avoided round trip saves a full pass of memory traffic.
2. **Online softmax** (running max and rescaled running sum in one pass) is what attention kernels use to avoid materializing the score matrix; use it when the row does not fit cache.
3. **Layernorm:** compute mean and variance in one pass with Welford or the sum / sum-of-squares in double accumulators (fp32 sum-of-squares loses digits for large means) — [[tech-reductions-and-numerics]].
4. **Transcendentals first:** a good vector `exp` costs ~10 FMA-class instructions per vector; division by the sum should be one reciprocal and a multiply, not a divide per element. `_mm256_div_ps` throughput is several times worse than a multiply.
5. **Reduce accuracy deliberately:** for LLM inference, softmax with an exp accurate to 1e-6 is plenty; use fewer polynomial terms or bf16/fp16 where the downstream cast makes the extra bits meaningless.
6. Always test row lengths that are not multiples of the vector width (masked tails) and rows filled with extreme values (-inf for masks, large negatives).
