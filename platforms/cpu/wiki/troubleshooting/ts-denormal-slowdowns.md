---
id: ts-denormal-slowdowns
type: troubleshooting
title: Sudden 10–100x slowdown on tiny values — subnormal (denormal) arithmetic and FTZ/DAZ
architecture: [all]
tags: [denormals, numerics, fast-math, profiling, perf, simd, reduction]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-reductions-and-numerics, tech-autovectorization-and-compiler-flags, hw-intel-core-client, tech-profiling-perf-vtune-uprof]
---

# Subnormal slowdowns

**Symptom.** A filter, decaying accumulator, recurrent loop, softmax with very negative inputs or a normalization on sparse data runs normally for a while and then gets many times slower while the instruction count is unchanged. CPU time rises, no cache problem, results look fine (numbers near 1e-39 or below in fp32).

**Cause.** Values smaller than 1.18e-38 (fp32) or 2.2e-308 (fp64) are *subnormal*. Many cores handle them with a microcode assist or a slow path costing ~100+ cycles per operation instead of 1. The rate depends on the microarchitecture and operation: multiplication and addition of subnormals are the common slow cases; on current Intel cores they trigger FP assists, other vendors/cores vary — measure on the target.

## Measured

`examples/x86_denormals.cpp`: a 64 KB array that stays subnormal (1e-39f, multiplied by 0.999f over and over, AVX2) takes **0.178 s** with default MXCSR and **0.003 s** with FTZ+DAZ — **52x** (Sapphire Rapids-class VM).

## Diagnose

- `perf stat -e fp_assist.any` (Intel; event names vary by generation, `perf list | grep -i assist`) counts the slow-path events.
- Experiment: add a tiny constant offset (1e-30) to the suspect values, or clamp `|x| < 1e-30` to 0 — if time collapses, it was subnormals.
- Insert a check: `fpclassify(x) == FP_SUBNORMAL` in a debug build for suspect tensors.

## Fix (choose by correctness needs)

1. **Flush to zero for the thread** (fastest, changes semantics: tiny values become 0):

```cpp
#include <immintrin.h>
_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);          // FTZ: subnormal results -> 0
_MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);  // DAZ: subnormal inputs read as 0
// (equivalent: _mm_setcsr(_mm_getcsr() | 0x8040))
// AArch64: FPCR bit 24 (FZ):  mrs x0, fpcr; orr x0, x0, #(1<<24); msr fpcr, x0
```

   State is **per thread**: execute it in every worker thread (inside `#pragma omp parallel`), and restore the previous value if you're a library. `-ffast-math` does this for the whole process at startup in executables (`crtfastmath.o`; not for `-shared` libraries with GCC ≥ 13 / Clang). On Arm with FZ on, compares and printing of a subnormal also see zero: classify results by bit pattern — [[tech-reductions-and-numerics]].
2. **Avoid generating them:** add a small DC offset to recursive filters (the classic fix), clamp activations/probabilities below a threshold, or use a larger type for the accumulation.
3. **Change the data type:** bf16 has fp32's exponent range (same subnormal threshold); fp16 underflows sooner but has few subnormal-assist problems on cores with native fp16 — measure.
4. Only apply FTZ/DAZ where the numerical result may legitimately drop tiny values (audio, ML activations, most statistics); not where gradual underflow carries meaning (some numerical solvers).

Compilers: `-ffast-math` and `-Ofast` also link the startup code; see the flag notes in [[tech-autovectorization-and-compiler-flags]]. Profiling counters: [[tech-profiling-perf-vtune-uprof]].
