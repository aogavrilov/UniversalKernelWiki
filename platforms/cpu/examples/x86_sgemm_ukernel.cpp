// SGEMM register-tile micro-kernels: AVX2 6x16 and AVX-512 14x32 (C += A_packed * B_packed), checked against a double-precision reference.
// A is packed as MR-wide slivers (A[k*MR + i]); B as NR-wide slivers (B[k*NR + j]); C is row-major with leading dimension ldc.
//
// Pitfall demonstrated: holding the accumulators in an ARRAY of vectors (`__m256 c[6][2]`) let GCC 13 spill them to the stack
// inside the K loop at -O2 (and partly at -O3); NAMED variables (X-macros below) stay in registers. Measured on one machine:
//   array 33-63 GFLOP/s vs named 92-100 GFLOP/s (g++ 13); clang 18 handled both. Always inspect `g++ -S` for stores to (%rsp) in the loop.
//
// Build:  g++ -O3 -march=native x86_sgemm_ukernel.cpp -o sgemm_uk      (or: g++ -O2 -mavx2 -mfma ...)
#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define NOINLINE __attribute__((noinline)) static

#if defined(__AVX2__) && defined(__FMA__)
// Version 1 (pitfall): accumulator array.
NOINLINE void ukernel_6x16_array(int K, const float* A, const float* B, float* C, int ldc) {
  __m256 c[6][2];
  for (int i = 0; i < 6; ++i) { c[i][0] = _mm256_loadu_ps(C + i * ldc); c[i][1] = _mm256_loadu_ps(C + i * ldc + 8); }
  for (int k = 0; k < K; ++k) {
    __m256 b0 = _mm256_loadu_ps(B + k * 16), b1 = _mm256_loadu_ps(B + k * 16 + 8);
    for (int i = 0; i < 6; ++i) {
      __m256 a = _mm256_broadcast_ss(A + k * 6 + i);
      c[i][0] = _mm256_fmadd_ps(a, b0, c[i][0]);
      c[i][1] = _mm256_fmadd_ps(a, b1, c[i][1]);
    }
  }
  for (int i = 0; i < 6; ++i) { _mm256_storeu_ps(C + i * ldc, c[i][0]); _mm256_storeu_ps(C + i * ldc + 8, c[i][1]); }
}

// Version 2: 12 accumulators (6 rows x 2 ymm) as named variables + 2 B vectors + 1 broadcast = 15 of 16 ymm registers.
#define ROWS6(X) X(0) X(1) X(2) X(3) X(4) X(5)
NOINLINE void ukernel_6x16(int K, const float* A, const float* B, float* C, int ldc) {
#define LD(i) __m256 c##i##0 = _mm256_loadu_ps(C + i * ldc), c##i##1 = _mm256_loadu_ps(C + i * ldc + 8);
  ROWS6(LD)
#undef LD
  for (int k = 0; k < K; ++k) {
    __m256 b0 = _mm256_loadu_ps(B + k * 16), b1 = _mm256_loadu_ps(B + k * 16 + 8);
#define STEP(i) { __m256 a = _mm256_broadcast_ss(A + k * 6 + i); c##i##0 = _mm256_fmadd_ps(a, b0, c##i##0); c##i##1 = _mm256_fmadd_ps(a, b1, c##i##1); }
    ROWS6(STEP)
#undef STEP
  }
#define ST(i) _mm256_storeu_ps(C + i * ldc, c##i##0); _mm256_storeu_ps(C + i * ldc + 8, c##i##1);
  ROWS6(ST)
#undef ST
}
#endif

#if defined(__AVX512F__)
// 28 accumulators (14 rows x 2 zmm) + 2 B vectors = 30 of 32 zmm registers; the A broadcast folds into the FMA as a {1to16} memory operand.
#define ROWS14(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13)
NOINLINE void ukernel_14x32(int K, const float* A, const float* B, float* C, int ldc) {
#define LD(i) __m512 c##i##0 = _mm512_loadu_ps(C + i * ldc), c##i##1 = _mm512_loadu_ps(C + i * ldc + 16);
  ROWS14(LD)
#undef LD
  for (int k = 0; k < K; ++k) {
    __m512 b0 = _mm512_loadu_ps(B + k * 32), b1 = _mm512_loadu_ps(B + k * 32 + 16);
#define STEP(i) { __m512 a = _mm512_set1_ps(A[k * 14 + i]); c##i##0 = _mm512_fmadd_ps(a, b0, c##i##0); c##i##1 = _mm512_fmadd_ps(a, b1, c##i##1); }
    ROWS14(STEP)
#undef STEP
  }
#define ST(i) _mm512_storeu_ps(C + i * ldc, c##i##0); _mm512_storeu_ps(C + i * ldc + 16, c##i##1);
  ROWS14(ST)
#undef ST
}
// Same kernel with an accumulator array, for the -O2 comparison.
NOINLINE void ukernel_14x32_array(int K, const float* A, const float* B, float* C, int ldc) {
  __m512 c[14][2];
  for (int i = 0; i < 14; ++i) { c[i][0] = _mm512_loadu_ps(C + i * ldc); c[i][1] = _mm512_loadu_ps(C + i * ldc + 16); }
  for (int k = 0; k < K; ++k) {
    __m512 b0 = _mm512_loadu_ps(B + k * 32), b1 = _mm512_loadu_ps(B + k * 32 + 16);
    for (int i = 0; i < 14; ++i) {
      __m512 a = _mm512_set1_ps(A[k * 14 + i]);
      c[i][0] = _mm512_fmadd_ps(a, b0, c[i][0]);
      c[i][1] = _mm512_fmadd_ps(a, b1, c[i][1]);
    }
  }
  for (int i = 0; i < 14; ++i) { _mm512_storeu_ps(C + i * ldc, c[i][0]); _mm512_storeu_ps(C + i * ldc + 16, c[i][1]); }
}
#endif

template <class F>
static bool check_and_time(const char* name, int MR, int NR, int K, F kernel) {
  std::vector<float> A((size_t)K * MR), B((size_t)K * NR), C(MR * NR, 0.f), R(MR * NR, 0.f);
  for (auto& x : A) x = (float)rand() / (float)RAND_MAX - 0.5f;
  for (auto& x : B) x = (float)rand() / (float)RAND_MAX - 0.5f;
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) { double s = 0; for (int k = 0; k < K; ++k) s += (double)A[k * MR + i] * B[k * NR + j]; R[i * NR + j] = (float)s; }
  kernel(K, A.data(), B.data(), C.data(), NR);
  double maxerr = 0;
  for (int i = 0; i < MR * NR; ++i) maxerr = std::fmax(maxerr, std::fabs(C[i] - R[i]));
  const int reps = 200000;
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) { kernel(K, A.data(), B.data(), C.data(), NR); asm volatile("" ::: "memory"); }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%-16s K=%d  max|err|=%.1e  %s  %6.1f GFLOP/s (hot L1, one thread)\n", name, K, maxerr, maxerr < 1e-3 ? "OK  " : "FAIL",
              2.0 * MR * NR * K * reps / s / 1e9);
  return maxerr < 1e-3;
}

int main() {
  bool ok = true;
#if defined(__AVX2__) && defined(__FMA__)
  ok &= check_and_time("avx2 6x16 array", 6, 16, 256, ukernel_6x16_array);
  ok &= check_and_time("avx2 6x16 named", 6, 16, 256, ukernel_6x16);
#endif
#if defined(__AVX512F__)
  ok &= check_and_time("avx512 14x32 arr", 14, 32, 256, ukernel_14x32_array);
  ok &= check_and_time("avx512 14x32 nm", 14, 32, 256, ukernel_14x32);
#endif
  return ok ? 0 : 1;
}
