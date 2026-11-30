---
id: tech-gemm-microkernel-and-blocking
type: technique
title: SGEMM on a CPU — BLIS-style five loops, packing, register-tile micro-kernel
architecture: [x86-avx2, x86-avx512, arm-neon, arm-sve]
tags: [gemm, microkernel, blocking, packing, cache, l1, l2, l3, fma, blis, openblas, simd]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [pat-gemm-tile-configs-by-isa, tech-simd-intrinsics-by-isa, tech-cache-blocking-and-tiling, ts-accumulator-spills-and-register-pressure, ts-slower-than-blas-library, tech-libraries-and-when-not-to-write-kernels, tech-threading-openmp-affinity-numa, hw-cpu-memory-hierarchy]
---

# SGEMM structure on a CPU

High-performance GEMM on CPUs follows the Goto/BLIS design: three cache-blocking loops around **packed** panels, and a register-tile **micro-kernel** that does all the arithmetic. Everything else (packing, loop order) exists to keep the micro-kernel fed from L1.

```
for jc in 0..N step NC            # 5th loop: B panel KC x NC lives in L3 / L2
  for pc in 0..K step KC          # 4th loop: pack B panel into NR-wide slivers
    for ic in 0..M step MC        # 3rd loop: pack A block MC x KC (lives in L2)
      for jr in 0..nc step NR     # 2nd loop: one KC x NR sliver of B stays in L1
        for ir in 0..mc step MR   # 1st loop: micro-kernel C[MR x NR] += A_sliver * B_sliver
          ukernel(kc, A_packed, B_packed, C, ldc)
```

## Choosing the register tile (MR x NR)

Accumulators live in vector registers for the whole K loop. Budget = accumulators + the B vectors + one broadcast A value must fit the register file:

| ISA | Registers | Tile | Registers used |
|---|---|---|---|
| AVX2 | 16 ymm | 6 x 16 (6 rows x 2 ymm) | 12 acc + 2 B + 1 A = **15** |
| AVX-512 | 32 zmm | 14 x 32 (14 rows x 2 zmm) | 28 acc + 2 B = **30** (A folds into the FMA as a broadcast memory operand) |
| NEON | 32 q | 8 x 12 (the classic BLIS/OpenBLAS AArch64 shape; 8 rows x 3 q) | 24 acc + A + B vectors, uses lane-FMA (`vfmaq_laneq_f32`) |

Per-ISA starting values and the rule for wider/narrower vectors — [[pat-gemm-tile-configs-by-isa]]. The shape also has to hide FMA latency: at least latency x FMAs/cycle independent accumulators (about 8 on 2-FMA x86) — all of the above satisfy it.

## Cache-blocking parameters

- **KC x NR sliver of B in L1.** `KC*NR*4 B` must fit L1D together with the streaming A sliver and C; keep it at or below roughly 2/3 of L1D (L1D is 32–48 KB on x86, 64–128 KB on Apple). The tested code uses KC = 256, NR = 32 → a 32 KB sliver, which fits the 48 KB L1D of Sapphire Rapids but not a 32 KB L1D: use KC ≈ 128 there. **Re-tune KC per CPU.**
- **MC x KC block of A in L2**: `MC*KC*4 B` ≲ half of L2. Example: MC = 14*28 = 392, KC = 256 → 392 KB in a 2 MB L2.
- **KC x NC panel of B in L3 or L2**; NC mostly matters for large N and for sharing across threads.
- Avoid leading dimensions that are multiples of 4 KB (pad them): such strides alias in the same cache sets — [[tech-cache-blocking-and-tiling]].

## Verified code: the whole thing in 60 lines

Packing + five loops + the micro-kernel from `examples/x86_sgemm_blocked.cpp` (row-major, `M % MR == 0`, `N % NR == 0` for brevity; a library pads or uses edge micro-kernels):

```cpp
constexpr int KC = 256, MC = MR * 28, NC = 1024;
static void sgemm(int M, int N, int K, const float* A, const float* B, float* C) {
  std::vector<float> Ap((size_t)MC * KC), Bp((size_t)KC * NC);
  for (int jc = 0; jc < N; jc += NC) {
    int nc = std::min(NC, N - jc);
    for (int pc = 0; pc < K; pc += KC) {
      int kc = std::min(KC, K - pc);
      for (int j = 0; j < nc; j += NR)                       // pack B into NR-wide slivers
        for (int k = 0; k < kc; ++k)
          std::memcpy(&Bp[(size_t)j * kc + (size_t)k * NR], &B[(size_t)(pc + k) * N + jc + j], NR * sizeof(float));
      for (int ic = 0; ic < M; ic += MC) {
        int mc = std::min(MC, M - ic);
        for (int i = 0; i < mc; i += MR)                     // pack A into MR-wide slivers
          for (int k = 0; k < kc; ++k)
            for (int r = 0; r < MR; ++r) Ap[(size_t)i * kc + (size_t)k * MR + r] = A[(size_t)(ic + i + r) * K + pc + k];
        for (int jr = 0; jr < nc; jr += NR)
          for (int ir = 0; ir < mc; ir += MR)
            ukernel(kc, &Ap[(size_t)ir * kc], &Bp[(size_t)jr * kc], &C[(size_t)(ic + ir) * N + jc + jr], N);
      }
    }
  }
}
```

The micro-kernels (named accumulators generated with X-macros so GCC keeps them in registers):

```cpp
#define ROWS6(X) X(0) X(1) X(2) X(3) X(4) X(5)
void ukernel_6x16(int K, const float* A, const float* B, float* C, int ldc) {
#define LD(i) __m256 c##i##0 = _mm256_loadu_ps(C + i * ldc), c##i##1 = _mm256_loadu_ps(C + i * ldc + 8);
  ROWS6(LD)
  for (int k = 0; k < K; ++k) {
    __m256 b0 = _mm256_loadu_ps(B + k * 16), b1 = _mm256_loadu_ps(B + k * 16 + 8);
#define STEP(i) { __m256 a = _mm256_broadcast_ss(A + k * 6 + i); c##i##0 = _mm256_fmadd_ps(a, b0, c##i##0); c##i##1 = _mm256_fmadd_ps(a, b1, c##i##1); }
    ROWS6(STEP)
  }
#define ST(i) _mm256_storeu_ps(C + i * ldc, c##i##0); _mm256_storeu_ps(C + i * ldc + 8, c##i##1);
  ROWS6(ST)
}
```

The AVX-512 version replaces `ymm` with `zmm`, 6 with 14 rows and 8 with 16 lanes (`ukernel_14x32` in `examples/x86_sgemm_ukernel.cpp`).

## Measured (one shared Sapphire Rapids-class VM, GCC 13, single thread, noisy ±30%)

| Kernel | Result |
|---|---|
| AVX2 6x16 micro-kernel, hot L1 | ~75–115 GFLOP/s |
| AVX-512 14x32 micro-kernel, hot L1 | ~150–200 GFLOP/s |
| Same kernels with accumulators in an **array** | 2–3.5x slower (stack spills) — [[ts-accumulator-spills-and-register-pressure]] |
| Blocked SGEMM 1008x1024x1024, packing included | 120–168 GFLOP/s, max error 6.5e-6 |
| NumPy / OpenBLAS 0.3.34, same VM, one thread | 122.6 GFLOP/s |

So on this shape, hand-written code reached parity with OpenBLAS, not a win: libraries also handle edges, all shapes, threading, small matrices and per-CPU kernels. Use this code to learn or to build a missing special case, not to replace BLAS — [[tech-libraries-and-when-not-to-write-kernels]], [[ts-slower-than-blas-library]].

## Threading the five loops

Parallelize the **jc or ic loops** (each thread owns a disjoint C block); share the packed B panel across threads of one L2/CCX group, pack A privately; bind threads and allocate with first-touch — [[tech-threading-openmp-affinity-numa]].
