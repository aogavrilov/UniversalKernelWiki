// SIMD basics on x86: horizontal sum, multi-accumulator dot product (AVX2), masked-tail dot product (AVX-512), 8x8 float transpose (AVX2).
// Build: g++ -O2 -mavx2 -mfma -mavx512f x86_simd_basics.cpp -o simd_basics      (drop -mavx512f and the AVX-512 parts compile out)
#include <immintrin.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);                         // 8 -> 4
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));      // 4 -> 2
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));  // 2 -> 1
  return _mm_cvtss_f32(lo);
}

// Four independent accumulators hide the 4-cycle FMA latency (2 FMA ports x 4 cycles = 8 in flight needed for peak; memory-bound dots need fewer).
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

#ifdef __AVX512F__
// AVX-512 masks remove the scalar tail: masked-off lanes are zero and do not fault on the unmapped part of the load.
static float dot_avx512(const float* a, const float* b, size_t n) {
  __m512 s0 = _mm512_setzero_ps(), s1 = s0;
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
  }
  for (; i < n; i += 16) {
    size_t rem = n - i;
    __mmask16 m = rem >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << rem) - 1);
    s0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), s0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}
#endif

// 8x8 transpose of floats held in 8 ymm registers: unpack (in-lane) -> shuffle (in-lane) -> permute2f128 (cross-lane).
static void transpose8x8(const float* in, int ldi, float* out, int ldo) {
  __m256 r0 = _mm256_loadu_ps(in), r1 = _mm256_loadu_ps(in + ldi), r2 = _mm256_loadu_ps(in + 2 * ldi), r3 = _mm256_loadu_ps(in + 3 * ldi),
         r4 = _mm256_loadu_ps(in + 4 * ldi), r5 = _mm256_loadu_ps(in + 5 * ldi), r6 = _mm256_loadu_ps(in + 6 * ldi), r7 = _mm256_loadu_ps(in + 7 * ldi);
  __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1), t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3),
         t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5), t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
  __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)), s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2)),
         s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0)), s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2)),
         s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0)), s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2)),
         s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0)), s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
  _mm256_storeu_ps(out,           _mm256_permute2f128_ps(s0, s4, 0x20));
  _mm256_storeu_ps(out + ldo,     _mm256_permute2f128_ps(s1, s5, 0x20));
  _mm256_storeu_ps(out + 2 * ldo, _mm256_permute2f128_ps(s2, s6, 0x20));
  _mm256_storeu_ps(out + 3 * ldo, _mm256_permute2f128_ps(s3, s7, 0x20));
  _mm256_storeu_ps(out + 4 * ldo, _mm256_permute2f128_ps(s0, s4, 0x31));
  _mm256_storeu_ps(out + 5 * ldo, _mm256_permute2f128_ps(s1, s5, 0x31));
  _mm256_storeu_ps(out + 6 * ldo, _mm256_permute2f128_ps(s2, s6, 0x31));
  _mm256_storeu_ps(out + 7 * ldo, _mm256_permute2f128_ps(s3, s7, 0x31));
}

int main() {
  int bad = 0;
  for (size_t n : {0, 1, 7, 8, 31, 32, 33, 100, 1003, 4096}) {          // includes awkward tail sizes
    std::vector<float> a(n + 1), b(n + 1);
    for (size_t i = 0; i < n; ++i) { a[i] = (float)(rand() % 21 - 10) * 0.25f; b[i] = (float)(rand() % 17 - 8) * 0.5f; }
    double ref = 0; for (size_t i = 0; i < n; ++i) ref += (double)a[i] * b[i];       // exactly representable products: sums are exact in fp32 here
    float v = dot_avx2(a.data(), b.data(), n);
    bad += std::fabs(v - ref) > 1e-3;
#ifdef __AVX512F__
    float w = dot_avx512(a.data(), b.data(), n);
    bad += std::fabs(w - ref) > 1e-3;
#endif
  }
  float in[64], out[64];
  for (int i = 0; i < 64; ++i) in[i] = (float)i;
  transpose8x8(in, 8, out, 8);
  for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) bad += out[j * 8 + i] != in[i * 8 + j];
  std::printf("dot (avx2%s) and 8x8 transpose: %s\n",
#ifdef __AVX512F__
              " + avx512 masked tail"
#else
              ""
#endif
              , bad ? "FAIL" : "OK");
  return bad != 0;
}
