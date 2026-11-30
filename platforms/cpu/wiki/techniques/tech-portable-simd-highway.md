---
id: tech-portable-simd-highway
type: technique
title: Portable SIMD with Google Highway — one source, AVX2/AVX-512/NEON/SVE, dynamic dispatch
architecture: [all]
tags: [highway, portable-simd, dispatch, multiversioning, simd, intrinsics, portability, avx2, avx512, neon, sve]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-runtime-dispatch-and-multiversioning, tech-simd-intrinsics-by-isa, tech-sve-vector-length-agnostic, tech-libraries-and-when-not-to-write-kernels]
---

# Highway (portable SIMD, runtime dispatch)

Highway is a header-only C++ library of vector operations (`Load`, `MulAdd`, `ReduceSum`, `Lanes`, masks, shuffles) that compiles one source into every target the compiler supports — SSE4, AVX2, AVX-512, AVX3_SPR, NEON, SVE, SVE2, WASM, RISC-V V — and selects the best at run time. It is the pragmatic answer to "I need one kernel for x86 and Arm without writing intrinsics four times" — [[tech-runtime-dispatch-and-multiversioning]].

Installed from the distribution here (`libhwy-dev`, version 1.0.7); the program below ran and chose `AVX3_SPR` on the Sapphire Rapids-class test VM, result correct.

## Dot product, verified (abridged: main() and the second export omitted)

```cpp
// highway_dot.cpp   build: g++ -O2 -std=c++17 -I. highway_dot.cpp -lhwy -o highway_dot
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "highway_dot.cpp"
#include "hwy/foreach_target.h"          // re-includes this file once per target
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace demo { namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

float DotImpl(const float* a, const float* b, size_t n) {
  const hn::ScalableTag<float> d;                  // vector width chosen by the target
  const size_t N = hn::Lanes(d);
  auto s0 = hn::Zero(d), s1 = hn::Zero(d);         // two independent accumulators
  size_t i = 0;
  for (; i + 2 * N <= n; i += 2 * N) {
    s0 = hn::MulAdd(hn::LoadU(d, a + i),     hn::LoadU(d, b + i),     s0);
    s1 = hn::MulAdd(hn::LoadU(d, a + i + N), hn::LoadU(d, b + i + N), s1);
  }
  float r = hn::ReduceSum(d, hn::Add(s0, s1));
  for (; i < n; ++i) r += a[i] * b[i];             // tail
  return r;
}
}}  // namespace demo::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace demo {
HWY_EXPORT(DotImpl);
float Dot(const float* a, const float* b, size_t n) { return HWY_DYNAMIC_DISPATCH(DotImpl)(a, b, n); }
}
#endif
```

## How to use it well

1. **Write against `ScalableTag<T>` and `Lanes(d)`**, never a fixed width — the same loop is then correct for 128-bit NEON, 256-bit AVX2/SVE and 512-bit AVX-512.
2. **Use masks or a scalar tail**; Highway provides `FirstN`, `MaskedLoad` and `BlendedStore` for the remainder (`LoadN`/`StoreN` since Highway 1.0.6).
3. **Pick `ReduceSum` once at the end**; it is the cross-lane operation and its rounding differs per target — [[tech-reductions-and-numerics]].
4. **Check the target list** your build enables (`HWY_TARGETS`; default compile set excludes the newest unless the compiler supports them) and what ran (`hwy::TargetName(HWY_TARGET)` inside the per-target function; outside it reports the static baseline).
5. **Accumulator pressure is still your problem:** Highway does not hide register allocation. Keep loops unrolled by hand with named vectors — [[ts-accumulator-spills-and-register-pressure]].
6. **Compile options:** Highway adds per-function target attributes; don't compile the file with `-march=native` or the dispatch benefit is lost, and don't pull per-target code into headers shared across targets without the `HWY_NAMESPACE` scheme.
7. Known ceiling: it exposes the common denominator plus many ISA-specific ops, but matrix units (AMX, SME) are not abstracted — use [[tech-amx-tiles]] / [[tech-arm-sme-streaming-mode]] or a library for those.

Alternatives: xsimd, `std::experimental::simd` (GCC 11+), ISPC; compiler auto-vectorization with `#pragma omp simd` — [[tech-autovectorization-and-compiler-flags]].
