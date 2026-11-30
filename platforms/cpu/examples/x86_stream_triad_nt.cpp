// STREAM-style triad a[i] = b[i] + s*c[i] with regular stores vs non-temporal (streaming) stores, 1 and 2 threads, buffers far larger than L3.
// Build: g++ -O3 -mavx512f -pthread x86_stream_triad_nt.cpp -o triad      (replace the 512-bit intrinsics by _mm256_* for AVX2-only CPUs)
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static void triad(float* a, const float* b, const float* c, size_t n, float s, bool nt) {
  __m512 vs = _mm512_set1_ps(s);
  if (nt) for (size_t i = 0; i < n; i += 16) _mm512_stream_ps(a + i, _mm512_fmadd_ps(vs, _mm512_load_ps(c + i), _mm512_load_ps(b + i)));
  else    for (size_t i = 0; i < n; i += 16) _mm512_store_ps(a + i, _mm512_fmadd_ps(vs, _mm512_load_ps(c + i), _mm512_load_ps(b + i)));
  if (nt) _mm_sfence();
}

static double bench(int threads, bool nt, size_t n, float* a, float* b, float* c) {
  auto t0 = std::chrono::steady_clock::now();
  for (int rep = 0; rep < 5; ++rep) {
    std::vector<std::thread> ts;
    size_t chunk = n / threads;
    for (int t = 0; t < threads; ++t) ts.emplace_back(triad, a + t * chunk, b + t * chunk, c + t * chunk, chunk, 3.0f, nt);
    for (auto& t : ts) t.join();
  }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return (5.0 * n * 4 * 3) / s / 1e9;   // useful bandwidth: 2 reads + 1 write per element (regular stores also read the line first: write-allocate)
}

int main() {
  const size_t n = 1u << 27;                          // 128M floats = 512 MB per array
  float *a = (float*)aligned_alloc(64, n * 4), *b = (float*)aligned_alloc(64, n * 4), *c = (float*)aligned_alloc(64, n * 4);
  for (size_t i = 0; i < n; ++i) { a[i] = 0; b[i] = 1; c[i] = 2; }
  for (int th : {1, 2})
    std::printf("%d thread(s): regular stores %.1f GB/s | non-temporal stores %.1f GB/s  (useful traffic: 2 reads + 1 write)\n", th,
                bench(th, false, n, a, b, c), bench(th, true, n, a, b, c));
}
