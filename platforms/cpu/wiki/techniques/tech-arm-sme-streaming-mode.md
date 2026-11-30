---
id: tech-arm-sme-streaming-mode
type: technique
title: Arm SME on Apple M4/M5 — streaming mode, the ZA array and FMOPA outer products
architecture: [arm-sme]
tags: [sme, aarch64, apple-silicon, macos, gemm, microkernel, fp16, bf16, int8, intrinsics, kleidiai]
confidence: medium
evidence_basis: official-doc+knowledge
needs_verification: true
see_also: [hw-apple-silicon, hw-isa-comparison, tech-sve-vector-length-agnostic, tech-int8-vnni-dotprod-quantization, tech-libraries-and-when-not-to-write-kernels, pat-gemm-tile-configs-by-isa]
---

# Arm SME (Scalable Matrix Extension)

SME adds a 2D accumulator array **ZA** and **outer-product-accumulate** instructions (`fmopa` fp32, `bfmopa`, `fmopa` fp16, `smopa`/`umopa` int8). In Apple's M4 and M5 it is the matrix engine that general code can reach. Facts used here (web-checked against the Jena microbenchmark study of the M4 and Arm documentation; verify on your chip):

- M4 implements **SME/SME2 with a 512-bit streaming vector length (SVL)** and is **not** a normal-mode SVE machine: there is no SVE outside streaming mode.
- At SVL = 512 an fp32 ZA tile is 16 x 16, one `fmopa za0.s, p0/m, p0/m, z0.s, z1.s` does 256 FMAs (`ZA0[i][j] += a[i] * b[j]`).
- The matrix unit is a shared resource of a core cluster rather than a private unit per core (reported), so threads in one cluster compete for it; do not expect linear scaling inside a cluster.

## Modes

| State | Meaning | Rules |
|---|---|---|
| normal (non-streaming) | regular NEON + scalar | NEON usable; most SME instructions illegal (`smstart`/`smstop`, `rdsvl`, and ZA `ldr`/`str`/`zero` with ZA on are legal) |
| **streaming mode** (`PSTATE.SM=1`, `smstart sm`) | SVE-like instructions operate at SVL | Advanced SIMD vector instructions are illegal (no FA64 on M4), scalar FP is legal; only a subset of SVE/SVE2 ("streaming-compatible") |
| **ZA enabled** (`PSTATE.ZA=1`, `smstart za`) | ZA array accessible | `zero {za}`, `ldr`/`str` of ZA vectors; `fmopa` and `ld1w`/`st1w` to/from ZA tile slices additionally need SM=1 |

`smstart` enters both and `smstop` leaves both. **Entering or leaving streaming mode zeroes the vector and predicate registers** and the transition is not free: batch as much work as possible between `smstart` and `smstop` (a whole micro-panel or tile loop, not one multiply). The transition cost is non-trivial and has been measured in published M4 microbenchmarks; re-measure it for your problem sizes.

## Minimal FMOPA kernel (verified at SVL 128/256/512 under QEMU)

```c
// C[SVL/32 x SVL/32] = sum_k outer(a_k, b_k); a, b: K vectors of SVL/32 floats each
__asm__ volatile(
  "rdsvl x9, #1\n"                     // streaming vector length in bytes
  "smstart\n"
  "ptrue p0.s\n"
  "zero {za}\n"
  "mov x10, %[a]\n mov x11, %[b]\n mov x12, %[K]\n"
  "1:\n"
  "ld1w {z0.s}, p0/z, [x10]\n"
  "ld1w {z1.s}, p0/z, [x11]\n"
  "fmopa za0.s, p0/m, p0/m, z0.s, z1.s\n"     // ZA0[i][j] += a[i] * b[j]
  "add x10, x10, x9\n add x11, x11, x9\n"
  "subs x12, x12, #1\n b.ne 1b\n"
  "lsr x13, x9, #2\n mov w12, #0\n mov x14, %[c]\n"
  "2:\n"
  "st1w {za0h.s[w12, 0]}, p0, [x14]\n"        // store horizontal slice (row) w12
  "add x14, x14, x9\n add w12, w12, #1\n cmp x12, x13\n b.lo 2b\n"
  "smstop\n"
  : : [a] "r"(a), [b] "r"(b), [c] "r"(c), [K] "r"(K)
  : "x9","x10","x11","x12","x13","x14","memory","cc", "v0",...,"v31");   // smstart/smstop clobber all vector registers
```

The program checks against a scalar reference at three vector lengths; `examples/arm_sme_fmopa.c` has the full source and the build line (Clang `-march=armv9-a+sme`; native macOS `-mcpu=apple-m4`). QEMU proves the **semantics only**; M4 hardware timing was not measured here.

Hand-written assembly is for illustration. **Production code should use the ACLE**: `#include <arm_sme.h>`, functions marked `__arm_streaming` / `__arm_locally_streaming` and `__arm_new("za")`, with intrinsics like `svmopa_za32_f32_m` — the compiler then handles the mode switches and register save/restore.

## Detection and use on macOS

`sysctl hw.optional.arm.FEAT_SME` / `FEAT_SME2` (1 on M4/M5, 0 on M1–M3). Apple does not document its older private AMX instructions and discourages their direct use; SME is the supported route, and the **Accelerate** framework (BLAS, BNNS) already uses the matrix hardware on chips that have it — for GEMM, call Accelerate (`cblas_sgemm`) and compare before writing anything — [[tech-libraries-and-when-not-to-write-kernels]]. Arm's KleidiAI provides SME micro-kernels for int8/bf16/fp16 matmul.

## Rules

1. Only M4/M5 (and other Armv9.2 SME cores) have it; M1–M3, Graviton and Snapdragon X1 do not (Snapdragon X2 Elite reportedly does) — plan NEON fallbacks and dispatch at run time ([[tech-runtime-dispatch-and-multiversioning]]).
2. Do not call into NEON/libm functions while in streaming mode; keep the SME region self-contained.
3. Callee-saved `d8–d15` are zeroed by mode changes — a non-streaming caller must be told (ACLE attributes do it; inline asm needs the clobber list above).
4. Size problems to the 16 x 16 tile: for fp32 a 2 x 2 arrangement of tiles (ZA0–ZA3) lets one set of loads feed four `fmopa` — [[pat-gemm-tile-configs-by-isa]].
5. Reported peak (Jena microbenchmarks, one M4 P-core issuing `fmopa`): about 2 TFLOPS fp32, versus a measured 107 GFLOPS for NEON on one M4 P-core (same benchmarks), i.e. about 19x lower. Real GEMMs reach a fraction of the SME figure; the shared unit also means the peak is per cluster, not per core.
