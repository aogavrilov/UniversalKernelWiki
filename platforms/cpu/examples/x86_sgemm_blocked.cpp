// A complete BLIS-style blocked SGEMM (single thread): 5 loops around a packed micro-kernel. C(MxN) += A(MxK) * B(KxN), row-major.
// Uses the AVX-512 14x32 micro-kernel when available, else the AVX2 6x16 one. Checks against a double-precision reference on a sample of C.
// Build: g++ -O3 -march=native x86_sgemm_blocked.cpp -o sgemm_blocked        run: ./sgemm_blocked [M N K]   (M % MR == 0, N % NR == 0)
// Compare with OpenBLAS:  OPENBLAS_NUM_THREADS=1 python3 -c "import numpy as np,time; ..."  (see the page tech-gemm-microkernel-and-blocking)
#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__AVX512F__)
constexpr int MR = 14, NR = 32;
#define ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13)
static void ukernel(int K, const float* A, const float* B, float* C, int ldc) {
#define LD(i) __m512 c##i##0 = _mm512_loadu_ps(C + i * ldc), c##i##1 = _mm512_loadu_ps(C + i * ldc + 16);
  ROWS(LD)
  for (int k = 0; k < K; ++k) {
    __m512 b0 = _mm512_loadu_ps(B + k * NR), b1 = _mm512_loadu_ps(B + k * NR + 16);
#define STEP(i) { __m512 a = _mm512_set1_ps(A[k * MR + i]); c##i##0 = _mm512_fmadd_ps(a, b0, c##i##0); c##i##1 = _mm512_fmadd_ps(a, b1, c##i##1); }
    ROWS(STEP)
  }
#define ST(i) _mm512_storeu_ps(C + i * ldc, c##i##0); _mm512_storeu_ps(C + i * ldc + 16, c##i##1);
  ROWS(ST)
}
#else
constexpr int MR = 6, NR = 16;
#define ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5)
static void ukernel(int K, const float* A, const float* B, float* C, int ldc) {
#define LD(i) __m256 c##i##0 = _mm256_loadu_ps(C + i * ldc), c##i##1 = _mm256_loadu_ps(C + i * ldc + 8);
  ROWS(LD)
  for (int k = 0; k < K; ++k) {
    __m256 b0 = _mm256_loadu_ps(B + k * NR), b1 = _mm256_loadu_ps(B + k * NR + 8);
#define STEP(i) { __m256 a = _mm256_broadcast_ss(A + k * MR + i); c##i##0 = _mm256_fmadd_ps(a, b0, c##i##0); c##i##1 = _mm256_fmadd_ps(a, b1, c##i##1); }
    ROWS(STEP)
  }
#define ST(i) _mm256_storeu_ps(C + i * ldc, c##i##0); _mm256_storeu_ps(C + i * ldc + 8, c##i##1);
  ROWS(ST)
}
#endif

// Cache blocking parameters: KC x NR sliver of B lives in L1; the MC x KC block of A in L2; the KC x NC panel of B in L2/L3.
constexpr int KC = 256, MC = MR * 28, NC = 1024;

static void sgemm(int M, int N, int K, const float* A, const float* B, float* C) {
  std::vector<float> Ap((size_t)MC * KC), Bp((size_t)KC * NC);
  for (int jc = 0; jc < N; jc += NC) {
    int nc = std::min(NC, N - jc);
    for (int pc = 0; pc < K; pc += KC) {
      int kc = std::min(KC, K - pc);
      for (int j = 0; j < nc; j += NR)                                      // pack B panel into NR-wide slivers
        for (int k = 0; k < kc; ++k) std::memcpy(&Bp[(size_t)j * kc + (size_t)k * NR], &B[(size_t)(pc + k) * N + jc + j], NR * sizeof(float));
      for (int ic = 0; ic < M; ic += MC) {
        int mc = std::min(MC, M - ic);
        for (int i = 0; i < mc; i += MR)                                    // pack A block into MR-wide slivers
          for (int k = 0; k < kc; ++k)
            for (int r = 0; r < MR; ++r) Ap[(size_t)i * kc + (size_t)k * MR + r] = A[(size_t)(ic + i + r) * K + pc + k];
        for (int jr = 0; jr < nc; jr += NR)
          for (int ir = 0; ir < mc; ir += MR)
            ukernel(kc, &Ap[(size_t)ir * kc], &Bp[(size_t)jr * kc], &C[(size_t)(ic + ir) * N + jc + jr], N);
      }
    }
  }
}

int main(int argc, char** argv) {
  int M = argc > 3 ? atoi(argv[1]) : MR * 72, N = argc > 3 ? atoi(argv[2]) : 1024, K = argc > 3 ? atoi(argv[3]) : 1024;
  if (M % MR || N % NR) { std::printf("need M %% %d == 0 and N %% %d == 0\n", MR, NR); return 2; }
  std::vector<float> A((size_t)M * K), B((size_t)K * N), C((size_t)M * N, 0.f);
  for (auto& x : A) x = (float)rand() / (float)RAND_MAX - 0.5f;
  for (auto& x : B) x = (float)rand() / (float)RAND_MAX - 0.5f;
  sgemm(M, N, K, A.data(), B.data(), C.data());                             // warm-up and correctness run
  double maxerr = 0;
  for (int t = 0; t < 200; ++t) {
    int i = rand() % M, j = rand() % N; double r = 0;
    for (int k = 0; k < K; ++k) r += (double)A[(size_t)i * K + k] * B[(size_t)k * N + j];
    maxerr = std::fmax(maxerr, std::fabs(r - C[(size_t)i * N + j]));
  }
  double best = 1e9;
  for (int rep = 0; rep < 5; ++rep) {
    std::fill(C.begin(), C.end(), 0.f);
    auto t0 = std::chrono::steady_clock::now();
    sgemm(M, N, K, A.data(), B.data(), C.data());
    best = std::fmin(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  std::printf("%s %dx%dx%d: max|err|=%.1e %s | best of 5: %.1f GFLOP/s (single thread, packing included)\n", MR == 14 ? "avx512 14x32" : "avx2 6x16", M, N, K,
              maxerr, maxerr < 1e-3 ? "OK" : "FAIL", 2.0 * M * N * K / best / 1e9);
  return maxerr < 1e-3 ? 0 : 1;
}
