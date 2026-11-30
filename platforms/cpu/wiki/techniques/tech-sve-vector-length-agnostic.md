---
id: tech-sve-vector-length-agnostic
type: technique
title: SVE / SVE2 vector-length-agnostic loops — Graviton3 (256-bit), Graviton4 and Grace (128-bit)
architecture: [arm-sve]
tags: [sve, aarch64, graviton, neoverse, intrinsics, masks, simd, reduction, portability, gather]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [hw-arm-neoverse-graviton, tech-simd-intrinsics-by-isa, tech-runtime-dispatch-and-multiversioning, tech-reductions-and-numerics, tech-arm-sme-streaming-mode, tech-portable-simd-highway]
---

# SVE vector-length-agnostic (VLA) code

SVE vectors have an implementation-defined length (128–2048 bits in the architecture). Graviton3 (Neoverse V1) has 256-bit vectors; Graviton4 and NVIDIA Grace (Neoverse V2) have **128-bit SVE2**; Fujitsu A64FX has 512-bit. Apple M-series has **no SVE outside streaming mode** and Snapdragon X1 (Oryon v1) has none (X2 Elite adds SVE/SVE2) — [[hw-isa-comparison]]. A VLA loop asks the hardware for the length at run time and uses **predicates** for the tail, so one binary runs correctly and efficiently everywhere.

## The canonical loop (verified at 128/256/512 bits)

```c
#include <arm_sve.h>
static void saxpy(float a, const float* x, float* y, int64_t n) {
  for (int64_t i = 0; i < n; i += svcntw()) {          // svcntw() = 32-bit lanes per vector on THIS machine
    svbool_t pg = svwhilelt_b32(i, n);                 // active lanes: i .. min(i+VL, n)-1; no scalar epilogue
    svfloat32_t vx = svld1(pg, x + i), vy = svld1(pg, y + i);
    svst1(pg, y + i, svmla_n_f32_x(pg, vy, vx, a));
  }
}
static float dot(const float* x, const float* y, int64_t n) {
  svfloat32_t acc = svdup_f32(0.0f);
  for (int64_t i = 0; i < n; i += svcntw()) {
    svbool_t pg = svwhilelt_b32(i, n);
    acc = svmla_f32_m(pg, acc, svld1(pg, x + i), svld1(pg, y + i));   // _m: inactive lanes keep acc
  }
  return svaddv_f32(svptrue_b32(), acc);
}
```

`examples/arm_sve_vla.c` runs this under QEMU with `sve-max-vq=1,2,4` (128/256/512-bit): `saxpy` is bit-identical to the scalar reference at every length for n = 1003, and `dot` agrees to 1e-2.

## Rules

1. **Never hard-code the lane count.** Use `svcntw()`/`svcntb()`, predicates from `svwhilelt_*`, and pointers advanced by `svcntw()`.
2. **Accumulators use `_m`** (inactive lanes keep their old value). `_x` leaves inactive lanes undefined, which is fine for temporaries but wrong for an accumulator that is later reduced over all lanes; `_z` zeroes inactive lanes.
3. **Reduction order depends on the vector length**, so results differ in the last bits between Graviton3 and Graviton4 (and from NEON). For reproducible results, fix an order explicitly or accumulate in double — [[tech-reductions-and-numerics]].
4. **Sizeless types**: `svfloat32_t` cannot be a struct member or array element, and cannot be the type of a global. Arrays of accumulators do not exist; unroll with named variables. `-msve-vector-bits=N` only makes the compiler emit length-specific code and enables `typedef svfloat32_t v __attribute__((arm_sve_vector_bits(N)))`; `svfloat32_t` itself stays sizeless, and only such typedefs may be struct members, array elements or globals. The binary runs correctly only on N-bit hardware (e.g. 256 on Graviton3); check `prctl(PR_SVE_GET_VL) & PR_SVE_VL_LEN_MASK` (bytes) or `svcntb()`.
5. **128-bit SVE2 (Graviton4/Grace) gives little extra peak over NEON**: V2 has four 128-bit pipes for both. SVE still helps through predicates (no tails), gathers/scatters, `svdot`, `svtbl` and `svld1rq` (replicate a quadword), but it is not a width upgrade there. On Graviton3 (V1: four 128-bit NEON pipes or two 256-bit SVE pipes) plain NEON FMLA can issue on all four vector pipes and SVE-256 on two, so the FP32 FMA peak is identical (32 FLOP/cycle); published measurements put NEON at roughly 75–90% of SVE (University of Jena, Chips and Cheese). SVE's gain on V1 is fewer instructions and predication, not peak — still benchmark both.
6. **Unroll** two to four vectors per iteration for latency hiding; compilers do this for auto-vectorized loops (`-O3 -mcpu=neoverse-v1/v2`); with ACLE intrinsics you must do it.
7. **GEMM**: tile sizes in vectors, not floats: e.g. an `MR x (2·VL)` tile with `svmla_lane`/`svmla_n`; the number of SVE registers (32 Z) stays fixed while lanes vary, so the same register budget as NEON applies — [[tech-gemm-microkernel-and-blocking]].
8. **Detection**: `getauxval(AT_HWCAP) & HWCAP_SVE`, `HWCAP2_SVE2`; Linux `lscpu` flags `sve sve2`; query the length with `svcntb()` — [[hw-cpu-toolchain-support]].

## Build flags

`-march=armv8.2-a+sve` (SVE baseline), `-mcpu=neoverse-v1` (Graviton3), `-mcpu=neoverse-v2` (Graviton4/Grace), `-mcpu=native` on the machine itself. Cross-check with `-fopt-info-vec` that the hot loop really vectorizes with `whilelo`/predicated loads — [[tech-autovectorization-and-compiler-flags]].
