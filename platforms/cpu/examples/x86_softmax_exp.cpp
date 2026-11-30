// Vectorized expf (AVX2, Cephes-style: range reduction + degree-5 polynomial + exponent bit trick) and a fused 3-pass softmax; accuracy and speed vs std::exp.
// Build: g++ -O3 -mavx2 -mfma x86_softmax_exp.cpp -o softmax_exp      (do NOT add -ffast-math when measuring accuracy)
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static inline __m256 exp256(__m256 x) {
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));       // avoid overflow/underflow in the exponent trick
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);                                  // r = x - n*ln2 (split constant for accuracy)
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 p = _mm256_set1_ps(1.9875691500E-4f);
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.3981999507E-3f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(8.3334519073E-3f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(4.1665795894E-2f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.6666665459E-1f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(5.0000001201E-1f));
  p = _mm256_fmadd_ps(_mm256_mul_ps(p, x), x, _mm256_add_ps(x, _mm256_set1_ps(1.0f)));       // e^r ~ 1 + r + r^2 * p(r)
  __m256i n = _mm256_cvtps_epi32(fx);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23)));   // * 2^n
}

// y = softmax(x) for one row, n % 8 == 0: pass 1 max, pass 2 exp + sum (one trip through the data), pass 3 scale by 1/sum.
static void softmax_row(const float* x, float* y, int n) {
  __m256 vmax = _mm256_set1_ps(-INFINITY);
  for (int i = 0; i < n; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
  m = _mm_max_ps(m, _mm_movehl_ps(m, m)); m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  __m256 bm = _mm256_set1_ps(_mm_cvtss_f32(m)), vs = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 8) { __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(x + i), bm)); _mm256_storeu_ps(y + i, e); vs = _mm256_add_ps(vs, e); }
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(vs), _mm256_extractf128_ps(vs, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s)); s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  __m256 inv = _mm256_set1_ps(1.0f / _mm_cvtss_f32(s));
  for (int i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), inv));
}

static void softmax_scalar(const float* x, float* y, int n) {
  float m = *std::max_element(x, x + n), s = 0;
  for (int i = 0; i < n; ++i) { y[i] = std::exp(x[i] - m); s += y[i]; }
  for (int i = 0; i < n; ++i) y[i] /= s;
}

int main() {
  // 1) accuracy of exp256 over [-80, 20]
  double max_rel = 0;
  for (float v = -80.f; v <= 20.f; v += 0.0137f) {
    float in[8] = {v, v, v, v, v, v, v, v}, out[8];
    _mm256_storeu_ps(out, exp256(_mm256_loadu_ps(in)));
    max_rel = std::fmax(max_rel, std::fabs((double)out[0] - std::exp((double)v)) / std::exp((double)v));
  }
  std::printf("exp256 max relative error on [-80,20]: %.2e (fp32 epsilon = 1.2e-07)\n", max_rel);
  // 2) softmax rows: error and speed
  const int n = 4096, rows = 2000;
  std::vector<float> x((size_t)n * rows), y1((size_t)n * rows), y2((size_t)n * rows);
  for (auto& v : x) v = ((float)rand() / (float)RAND_MAX - 0.5f) * 20.f;
  auto time = [&](auto f, std::vector<float>& y) { auto t0 = std::chrono::steady_clock::now(); for (int r = 0; r < rows; ++r) f(&x[(size_t)r * n], &y[(size_t)r * n], n);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  double ts = time(softmax_scalar, y1), tv = time(softmax_row, y2);
  double maxerr = 0; for (size_t i = 0; i < y1.size(); ++i) maxerr = std::fmax(maxerr, std::fabs(y1[i] - y2[i]) / std::fmax(1e-30, y1[i]));
  std::printf("softmax %d x %d: scalar std::exp %.3f s | AVX2 %.3f s (%.1fx) | max rel diff %.1e\n", rows, n, ts, tv, ts / tv, maxerr);
  return (max_rel < 5e-7 && maxerr < 1e-5) ? 0 : 1;
}
