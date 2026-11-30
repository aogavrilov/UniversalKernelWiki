---
id: tech-autovectorization-and-compiler-flags
type: technique
title: Auto-vectorization and compiler flags — what GCC/Clang/MSVC really generate, and how to check
architecture: [all]
tags: [auto-vectorization, compiler-flags, march, gcc, clang, msvc, fast-math, reduction, simd, portability, numerics]
confidence: high
evidence_basis: web-checked
see_also: [tech-simd-intrinsics-by-isa, tech-reductions-and-numerics, hw-cpu-toolchain-support, tech-runtime-dispatch-and-multiversioning, ts-denormal-slowdowns, ts-slower-than-blas-library]
---

# Auto-vectorization and flags

The compiler will not vectorize what you do not allow it to, and it will not tell you unless you ask. Ask first, write intrinsics only for the loops that stay slow.

## Ask the compiler what it did

| Compiler | Flags |
|---|---|
| GCC | `-O3 -fopt-info-vec-optimized -fopt-info-vec-missed` (or `-fopt-info-vec-all` for reasons) |
| Clang | `-O3 -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize` |
| MSVC | `/Qvec-report:2` |
| Any | `objdump -d --no-show-raw-insn a.out | grep -E 'ymm|zmm|v[a-z]+ps'`, or `perf annotate` on the hot loop |

## Tested: a float dot-product loop (GCC 13.3 / Clang 18.1, x86-64 AVX2+FMA)

```c
float dot(const float* a, const float* b, int n) { float s = 0; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s; }
```

| Build | What came out |
|---|---|
| GCC `-O3 -mavx2 -mfma` (no fast-math) | message says **"loop vectorized using 32 byte vectors"**, but the assembly still ends in a chain of scalar `vaddss`: only the multiplies were vectorized, the **summation stays in order** and serial. The remark is true and misleading |
| Clang `-O3 -mavx2 -mfma` | "loop not vectorized" (it will not reassociate FP adds) |
| `-ffast-math` (either) | reduction vectorized; **GCC emitted one vector accumulator** (latency bound, still no unroll), Clang interleaved four |
| `#pragma omp simd reduction(+:s)` with `-fopenmp-simd` | both vectorize the reduction **without** enabling the rest of fast-math; Clang interleaves accumulators |

Floating-point addition is not associative, so a compiler may reorder a reduction only if you permit it: `-ffast-math`, `-fassociative-math`, or the OpenMP `simd reduction` clause. The OpenMP pragma is the narrowest permission and the best first choice. Even then, a single accumulator limits you to one vector FMA per FMA-latency (4 cycles) — put independent accumulators in by hand (or `-funroll-loops` / interleave) for compute-bound loops — [[tech-simd-intrinsics-by-isa]].

## Flags that matter

**Targets.**
- x86 portable tiers: `-march=x86-64-v2` (SSE4.2), `-march=x86-64-v3` (AVX, AVX2, FMA, BMI1/2, F16C, LZCNT, MOVBE, XSAVE), `-march=x86-64-v4` (AVX-512 F/BW/CD/DQ/VL). Named CPUs: `-march=znver3/znver4`, `skylake-avx512`, `icelake-server`, `sapphirerapids`, `alderlake`; newer names (`znver5`, `arrowlake`) need a new compiler (GCC 13 rejected `znver5`).
- `-march=native` is fine for local builds; **never ship it** — [[ts-illegal-instruction-sigill]].
- Arm: `-mcpu=native`, `-mcpu=neoverse-v2`, `-mcpu=apple-m1/m4`, `-march=armv8.2-a+dotprod+fp16`, `-march=armv9-a+sve2`.
- MSVC: `/arch:AVX2`, `/arch:AVX512`; Arm64 MSVC has NEON by default.

**Vector width preference.** GCC/Clang may pick 256-bit vectors even when AVX-512 is available. In a test with GCC 13.3 on the dot/saxpy loops, `-march=skylake-avx512` and `-march=sapphirerapids` produced only ymm code while `-march=znver4` produced zmm. Check what you got (`grep zmm`) and override with `-mprefer-vector-width=512` (GCC/Clang) only after measuring — on cores that lower the clock for wide vectors or have a 256-bit datapath (Zen 4) 512-bit is not automatically faster. GCC ≥ 13 and Clang already default to 512-bit vectors for `znver4`/`znver5` (the zmm output above) and to 256-bit for skylake-avx512, icelake and sapphirerapids.

**FP semantics.**
- `-ffast-math` bundles reassociation, no-NaN/no-Inf assumptions, reciprocal approximations, flush-to-zero startup code (GCC links `crtfastmath.o` into executables — not into `-shared` libraries with GCC ≥ 13 or Clang — which sets FTZ/DAZ for the **whole process** at startup; `-mno-daz-ftz` disables it) and `-fno-math-errno`; this silently changes results and can break code that relies on `isnan`. Prefer the specific flags: `-fno-math-errno` (lets `sqrt` inline), `-fno-trapping-math`, `-fassociative-math -fno-signed-zeros` only where you accept reordering.
- `-ffp-contract`: GCC defaults to `fast` (fuses `a*b+c` into FMA across statements), Clang to `on` (within one expression). Results therefore differ between `-mfma` and non-FMA builds, and between x86 and Arm builds; use `-ffp-contract=off` if bit-exact cross-platform results matter — [[tech-reductions-and-numerics]].
- With `-ffast-math -O3` GCC vectorizes `expf` through glibc's libmvec (`_ZGVdN8v_expf` seen in the assembly). That is the quick path for transcendental loops; accuracy is documented as a few ulp — compare with your own implementation — [[tech-softmax-exp-elementwise-fusion]].

**Aliasing and alignment.** Mark non-overlapping pointers `restrict` (`__restrict` in C++) — otherwise the compiler emits runtime overlap checks or gives up. `__builtin_assume_aligned(p, 64)` removes peel loops. A loop with an early exit, a function call that is not inlinable, or indirect indexing usually does not vectorize.

**Link-time and CPU-specific tuning.** `-O3` (GCC ≥ 12 also vectorizes at `-O2`, with a cheaper cost model), `-flto` for cross-file inlining, `-funroll-loops` for small kernels, PGO for branchy code.

## Procedure

1. Build with the target flags, read the vectorization report for the hot loop.
2. If it failed: add `restrict`, `#pragma omp simd`, remove the early exit, hoist the call.
3. Look at the assembly: vector registers present? multiple accumulators? spills?
4. Measure against the roofline ([[pat-roofline-and-bandwidth-budget-cpu]]); if still short, write intrinsics ([[tech-simd-intrinsics-by-isa]]) or call a library ([[tech-libraries-and-when-not-to-write-kernels]]).

Per-ISA flags by CPU family and the build tiers are collected in [[hw-cpu-toolchain-support]].
