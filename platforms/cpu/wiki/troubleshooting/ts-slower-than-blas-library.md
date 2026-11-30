---
id: ts-slower-than-blas-library
type: troubleshooting
title: My CPU kernel is several times slower than OpenBLAS / MKL / Accelerate — a checklist
architecture: [all]
tags: [gemm, microkernel, openblas, mkl, blis, benchmarking, threading, compiler-flags, numerics, profiling]
confidence: high
evidence_basis: knowledge
see_also: [tech-gemm-microkernel-and-blocking, tech-libraries-and-when-not-to-write-kernels, ts-accumulator-spills-and-register-pressure, ts-denormal-slowdowns, tech-autovectorization-and-compiler-flags, tech-threading-openmp-affinity-numa, tech-benchmarking-methodology-cpu]
---

# Slower than the library: go down this list

For reference: on one square shape a 60-line BLIS-style SGEMM matched OpenBLAS single-thread (120–168 vs 122.6 GFLOP/s) — so the gap is almost always a specific, fixable mistake — [[tech-gemm-microkernel-and-blocking]].

1. **Is the comparison fair?** BLAS is multithreaded by default. Run it with `OPENBLAS_NUM_THREADS=1` / `MKL_NUM_THREADS=1` (and `OMP_NUM_THREADS=1`), then compare equal thread counts.
2. **Build flags.** `-O0/-O1`, no `-march` (SSE2 only), or no `-mfma` ⇒ 4–10x slower. Use `-O3 -march=native` locally — [[tech-autovectorization-and-compiler-flags]].
3. **Is the inner loop vectorized, with FMAs and no spills?** Read the assembly; count `vfmadd` per iteration vs loads/stores to the stack — [[ts-accumulator-spills-and-register-pressure]].
4. **Loop order and layout.** Naive `i-j-k` with column-strided B wastes cache lines: pack or transpose B; use the 5-loop structure with packed panels.
5. **Blocking for the wrong cache.** KC/MC from another CPU; B sliver larger than L1; A block larger than L2 — [[pat-gemm-tile-configs-by-isa]].
6. **Register tile too small** (1×8 or 4×8): the kernel is load-bound; need ≥ 8–12 accumulators with a tile like 6×16 / 14×32.
7. **Edge handling** that falls to scalar for sizes not divisible by the tile (n = 1003 etc.); library kernels have masked/edge kernels.
8. **Packing cost** not amortized: small K or small M,N make packing dominate; libraries switch algorithms for small sizes (and so should you).
9. **Denormals** in the data: add FTZ/DAZ — [[ts-denormal-slowdowns]].
10. **Threading problems:** shared output rows (false sharing), too fine grain, oversubscription, NUMA — [[tech-threading-openmp-affinity-numa]], [[ts-thread-oversubscription]].
11. **Measurement problems:** cold start included, frequency scaling, noisy VM, work optimized away — [[tech-benchmarking-methodology-cpu]].
12. **Compare against peak, not only against the library:** compute `achieved / peak` with `scripts/cpu_info.py`; a library at 85–95% means no room; yours at 25% means a structural problem — [[pat-roofline-and-bandwidth-budget-cpu]].

If after the list you are within ~10–20% of the library, stop: the remaining gap is per-CPU tuning that libraries already embody — [[tech-libraries-and-when-not-to-write-kernels]].
