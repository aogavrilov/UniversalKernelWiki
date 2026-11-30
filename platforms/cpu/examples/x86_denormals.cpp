// Denormal (subnormal) slowdown and the FTZ/DAZ fix on x86 (SSE/AVX share MXCSR).
// Build: g++ -O2 -mavx2 -mfma x86_denormals.cpp -o denormals
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <vector>

static double run(std::vector<float>& x, int reps) {
  const __m256 k = _mm256_set1_ps(0.999f);
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r)
    for (size_t i = 0; i < x.size(); i += 8) _mm256_storeu_ps(&x[i], _mm256_mul_ps(_mm256_loadu_ps(&x[i]), k));   // values stay subnormal
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
  const size_t n = 1 << 14;                           // 64 KB: stays in L2, so the cost is the arithmetic itself
  std::vector<float> x(n, 1e-39f);                    // 1e-39 is subnormal in binary32 (min normal is 1.18e-38)
  double slow = run(x, 2000);
  std::fill(x.begin(), x.end(), 1e-39f);
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);         // FTZ: subnormal results become 0
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON); // DAZ: subnormal inputs are read as 0
  double fast = run(x, 2000);
  std::printf("subnormal data, default MXCSR : %.3f s\nsame data, FTZ+DAZ on          : %.3f s   (%.0fx faster)\n", slow, fast, slow / fast);
  std::puts("FTZ/DAZ change numerics (tiny values become 0) and are per-thread state: set them inside every worker thread.");
}
