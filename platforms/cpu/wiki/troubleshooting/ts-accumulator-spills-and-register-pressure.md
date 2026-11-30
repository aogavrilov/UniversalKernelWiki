---
id: ts-accumulator-spills-and-register-pressure
type: troubleshooting
title: Micro-kernel 2–3x slower than expected — accumulators spilled to the stack (arrays of vectors, tile too big)
architecture: [x86-avx2, x86-avx512, arm-neon, arm-sve]
tags: [microkernel, gemm, simd, intrinsics, gcc, clang, profiling, fma]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-gemm-microkernel-and-blocking, pat-gemm-tile-configs-by-isa, tech-simd-intrinsics-by-isa, tech-profiling-perf-vtune-uprof, ts-slower-than-blas-library]
---

# Accumulator spills

**Symptom.** A register-tiled GEMM/conv micro-kernel runs at 30–50% of what the FMA units should deliver, the instruction count in the inner loop is higher than the FMA count, and the code "looks right".

**Cause.** The accumulator tile does not stay in vector registers across the K loop: the compiler stores and reloads some of them (`vmovups %ymm?, (%rsp)` inside the loop). Two ways to trigger it:

1. **Accumulators in an array** — `__m256 c[6][2]` — GCC 13 at `-O2` (and partly `-O3`) kept the array in memory and spilled inside the loop; Clang 18 handled the same source fine.
2. **Tile too large** for the register file: 6×16 uses 15 of 16 ymm; 7×16 would need 17 and spill by construction; AVX-512 14×32 uses 30 of 32 zmm.

## Measured (same kernel, one hot-L1 micro-kernel run per line; Sapphire Rapids-class VM, noisy)

| Kernel | Accumulators as array | As named variables |
|---|---|---|
| AVX2 6×16, GCC 13 `-O2` | 33 GFLOP/s | **75–100 GFLOP/s** |
| AVX2 6×16, GCC 13 | 33–63 (varies by flags) | 92–100 |
| AVX-512 14×32, GCC 13 `-O2` | 49 GFLOP/s | **188 GFLOP/s** |

2–3.5x from a source-level change (`examples/x86_sgemm_ukernel.cpp` prints both).

## Diagnose

```bash
g++ -O2 -mavx2 -mfma -S kernel.cpp -o - | awk '/ukernel/,/ret/' | grep -nE 'rsp|rbp'    # stores/loads to the stack frame in the loop
perf annotate --stdio -s ukernel_6x16 | less                                            # hot instructions: vmovups to (%rsp)?
```

In the K loop you should see only: B loads, A broadcasts, and `vfmadd231ps` — no stack traffic.

## Fix

```cpp
#define ROWS6(X) X(0) X(1) X(2) X(3) X(4) X(5)
#define LD(i) __m256 c##i##0 = _mm256_loadu_ps(C + i * ldc), c##i##1 = _mm256_loadu_ps(C + i * ldc + 8);
ROWS6(LD)                                   // named variables c00,c01,...,c50,c51: the register allocator keeps them
for (int k = 0; k < K; ++k) {
  __m256 b0 = ..., b1 = ...;
#define STEP(i) { __m256 a = _mm256_broadcast_ss(A + k * 6 + i); c##i##0 = _mm256_fmadd_ps(a, b0, c##i##0); c##i##1 = _mm256_fmadd_ps(a, b1, c##i##1); }
  ROWS6(STEP)
}
```

1. Use **named variables** (X-macros or hand-unrolled) for accumulators; never an indexed array inside the hot loop unless you verified the assembly.
2. Count registers: accumulators + B vectors + 1 broadcast ≤ file size ([[tech-gemm-microkernel-and-blocking]]). If the compiler still spills, shrink the tile one row.
3. Check **each compiler and version** — Clang and GCC differ, and `-O3`/`-funroll-loops` change the outcome. Re-check after compiler upgrades.
4. `#pragma GCC unroll N` or `-funroll-loops` can unroll an array version fully so it scalarizes, but is fragile; named variables are the reliable way.
5. Same issue with NEON (`float32x4_t c[8][3]`), SVE (sizeless types cannot be arrays at all) and AMX (tiles are explicit registers).
6. If you cannot get a stable kernel from intrinsics, write the loop in inline assembly or use a library micro-kernel — [[ts-slower-than-blas-library]].
