// Highway (portable SIMD with runtime dispatch): ONE source, compiled for every target the compiler supports (SSE4, AVX2, AVX-512, ... NEON, SVE, ...),
// the best one is chosen at run time. Build: g++ -O2 -std=c++17 highway_dot.cpp -lhwy -o highway_dot        (apt: libhwy-dev)
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "highway_dot.cpp"
#include "hwy/foreach_target.h"   // re-includes this file once per target
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace demo {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

float DotImpl(const float* a, const float* b, size_t n) {
  const hn::ScalableTag<float> d;                    // vector width chosen by the target (128/256/512 bits, or SVE length)
  const size_t N = hn::Lanes(d);
  auto s0 = hn::Zero(d), s1 = hn::Zero(d);
  size_t i = 0;
  for (; i + 2 * N <= n; i += 2 * N) {
    s0 = hn::MulAdd(hn::LoadU(d, a + i),     hn::LoadU(d, b + i),     s0);
    s1 = hn::MulAdd(hn::LoadU(d, a + i + N), hn::LoadU(d, b + i + N), s1);
  }
  float r = hn::ReduceSum(d, hn::Add(s0, s1));
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}
const char* TargetName() { return hwy::TargetName(HWY_TARGET); }
}  // namespace HWY_NAMESPACE
}  // namespace demo
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
#include <cmath>
#include <cstdio>
#include <vector>
namespace demo {
HWY_EXPORT(DotImpl);
HWY_EXPORT(TargetName);
float Dot(const float* a, const float* b, size_t n) { return HWY_DYNAMIC_DISPATCH(DotImpl)(a, b, n); }
}  // namespace demo

int main() {
  const size_t n = 1003;
  std::vector<float> a(n), b(n);
  double ref = 0;
  for (size_t i = 0; i < n; ++i) { a[i] = (float)(i % 13) * 0.25f; b[i] = (float)(i % 7) * 0.5f; ref += (double)a[i] * b[i]; }
  float v = demo::Dot(a.data(), b.data(), n);
  std::printf("Highway dynamic dispatch chose %s | dot=%g ref=%g %s\n", HWY_DYNAMIC_DISPATCH(demo::TargetName)(), v, ref, std::fabs(v - ref) < 1e-2 ? "OK" : "FAIL");
  return std::fabs(v - ref) >= 1e-2;
}
#endif
