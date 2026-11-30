// Matrix transpose: naive vs cache-blocked vs blocked + AVX2 8x8 register kernel. Power-of-two leading dimensions are the worst case for the naive loop.
// Build: g++ -O3 -mavx2 x86_transpose_blocking.cpp -o transpose        run: ./transpose [N]  (default 4096 floats per side = 64 MB per matrix)
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void naive(const float* in, float* out, int n) { for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) out[(size_t)j * n + i] = in[(size_t)i * n + j]; }

static void blocked(const float* in, float* out, int n, int B = 32) {
  for (int ii = 0; ii < n; ii += B) for (int jj = 0; jj < n; jj += B)
    for (int i = ii; i < ii + B; ++i) for (int j = jj; j < jj + B; ++j) out[(size_t)j * n + i] = in[(size_t)i * n + j];
}

static inline void t8x8(const float* in, int ldi, float* out, int ldo) {   // same kernel as in x86_simd_basics.cpp
  __m256 r[8], t[8], s[8];
  for (int i = 0; i < 8; ++i) r[i] = _mm256_loadu_ps(in + i * ldi);
  for (int i = 0; i < 4; ++i) { t[2 * i] = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]); t[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]); }
  for (int i = 0; i < 2; ++i) for (int p = 0; p < 2; ++p) {
    s[4 * i + 2 * p]     = _mm256_shuffle_ps(t[4 * i + p], t[4 * i + p + 2], _MM_SHUFFLE(1, 0, 1, 0));
    s[4 * i + 2 * p + 1] = _mm256_shuffle_ps(t[4 * i + p], t[4 * i + p + 2], _MM_SHUFFLE(3, 2, 3, 2));
  }
  for (int i = 0; i < 4; ++i) {
    _mm256_storeu_ps(out + i * ldo,       _mm256_permute2f128_ps(s[i], s[i + 4], 0x20));
    _mm256_storeu_ps(out + (i + 4) * ldo, _mm256_permute2f128_ps(s[i], s[i + 4], 0x31));
  }
}

static void blocked_simd(const float* in, float* out, int n, int B = 64) {
  for (int ii = 0; ii < n; ii += B) for (int jj = 0; jj < n; jj += B)
    for (int i = ii; i < ii + B; i += 8) for (int j = jj; j < jj + B; j += 8) t8x8(in + (size_t)i * n + j, n, out + (size_t)j * n + i, n);
}

int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 4096;
  std::vector<float> a((size_t)n * n), b((size_t)n * n), ref((size_t)n * n);
  for (size_t i = 0; i < a.size(); ++i) a[i] = (float)(i % 1009);
  naive(a.data(), ref.data(), n);
  auto bench = [&](const char* name, auto f) {
    std::fill(b.begin(), b.end(), 0.f);
    f(); bool ok = b == ref;
    double best = 1e9;
    for (int r = 0; r < 3; ++r) { auto t0 = std::chrono::steady_clock::now(); f(); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); }
    std::printf("%-22s %s  %.3f s  %.1f GB/s (read + write)\n", name, ok ? "OK  " : "FAIL", best, 2.0 * n * n * 4 / best / 1e9);
  };
  bench("naive", [&] { naive(a.data(), b.data(), n); });
  bench("blocked 32x32", [&] { blocked(a.data(), b.data(), n); });
  bench("blocked 64 + AVX2 8x8", [&] { blocked_simd(a.data(), b.data(), n); });
  return 0;
}
