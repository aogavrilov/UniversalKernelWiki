---
id: hw-apple-silicon
type: hardware
title: Apple Silicon M1–M5 — P/E cores, NEON, 128-byte lines, unified memory, AMX coprocessor and SME on M4+
architecture: [arm-neon, arm-sme]
tags: [apple-silicon, aarch64, neon, sme, dotprod, i8mm, bf16, cache-line, unified-memory, hybrid-cores, macos, rosetta, affinity]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-isa-comparison, tech-arm-sme-streaming-mode, tech-int8-vnni-dotprod-quantization, ts-false-sharing-and-line-size, ts-x86-emulation-on-arm, tech-threading-openmp-affinity-numa]
---

# Apple Silicon

| Chip | CPU cores (P + E) | Memory | Bandwidth | ISA / matrix |
|---|---|---|---|---|
| M1 | 4 + 4 | LPDDR4X-4266 | 68 GB/s | Armv8.5-class NEON, dotprod, fp16; private AMX |
| M1 Pro / Max | 8 + 2 | LPDDR5 | 200 / 400 GB/s | same |
| M2 | 4 + 4 | LPDDR5-6400 | 102 GB/s | + bf16, i8mm (Armv8.6) |
| M3 / M3 Max | 4 + 4 / 12 + 4 | LPDDR5-6400 | 102 / 300–400 GB/s | same as M2 |
| M4 | 4 + 6 | LPDDR5X-7500 | 120 GB/s | **Armv9.2-A, SME** (no SVE outside streaming mode) |
| M4 Pro / Max | 10 + 4 / 12 + 4 | LPDDR5X-8533 | 273 / 410–546 GB/s | same |
| M5 (Oct 2025) | 4 "super" + 6 efficiency | LPDDR5X-9600 | 153.6 GB/s | Armv9.2-A |
| M5 Pro / Max (Mar 2026) | 6 super + 12 "performance" | LPDDR5X-9600 | 307 / 460–614 GB/s | new mid-tier cores, not the old P-core |

Web-checked: M4/M5 core configurations, bandwidths and release dates (Wikipedia), M4 Armv9.2-A with SME but no SVE, SME streaming vector length 512 bits with 2008 GFLOPS single-P-core FP32 FMOPA, ~1950 GFLOPS sustained for large blocks, and, on M4, one SME unit shared by the 4 P-cores plus one for the E cluster (Pro/Max parts with several P-clusters are untested), multi-core FMOPA peaking near 2.3–2.4 TFLOPS (University of Jena microbenchmarks). Older rows and cache sizes are from background knowledge.

## Microarchitecture facts for kernels

1. **NEON only for general code:** P-cores have four 128-bit FP/NEON pipes, giving 32 FP32 FLOP/cycle/core (~100 GFLOPS per core at 3.2 GHz). Apple chips (before M4) have no SVE; M4+ exposes SME in *streaming mode* only — [[tech-arm-sme-streaming-mode]].
2. **128-byte cache lines, 16 KB pages.** Pad shared counters and queue indices to 128 B; align hot buffers to 128 B — [[ts-false-sharing-and-line-size]].
3. **Big caches:** L1D 128 KB per P-core; L2 12–16 MB shared by each P cluster; system-level cache 8–48+ MB. Block for L1/L2 sizes that are 2–4x larger than x86 desktop cores — [[hw-cpu-memory-hierarchy]], [[pat-gemm-tile-configs-by-isa]].
4. **Unified memory:** CPU, GPU and NPU share one pool. High peak bandwidth is only reached with many cores (a single core gets a fraction) and competes with the GPU. LLM decode on M-series Pro/Max is bandwidth-bound — [[pat-decode-gemv-memory-bound-cpu]].
5. **No SMT, and no hard thread pinning on macOS.** Placement is steered by quality-of-service classes: `QOS_CLASS_USER_INTERACTIVE` / `USER_INITIATED` go to P-cores, `UTILITY` / `BACKGROUND` tend to E-cores (`pthread_set_qos_class_self_np`); `USER_INTERACTIVE` threads beyond the P-core count spill to E-cores. Thread-affinity APIs are only hints — [[tech-threading-openmp-affinity-numa]].
6. **AMX (Apple's matrix coprocessor, M1–M4) is a private, undocumented ISA** (it still executes on M4 but is not architectural). Use it only through Accelerate / BNNS (`cblas_sgemm`, vDSP). M4+ replaced the practical entry point with architectural SME. Do not emit AMX instructions yourself.
7. **Feature detection:** `sysctl hw.optional.arm.FEAT_DotProd`, `FEAT_I8MM`, `FEAT_BF16`, `FEAT_SME`; counts from `hw.perflevel0.physicalcpu` (P) and `hw.perflevel1.physicalcpu` (E) — [[hw-identify-your-cpu]].
8. **Low Power Mode and fanless designs (MacBook Air)** lower sustained clocks; long benchmarks throttle — [[ts-cpu-laptop-power-thermal]].
9. **Rosetta 2** translates x86-64 binaries. Early versions had no AVX; current macOS releases (reported from macOS 15 on) expose AVX and AVX2 but **not AVX-512** (`sysctl hw.optional.avx512f`). Emulated code is still much slower than native NEON, and x86 wheels or Docker images (`linux/amd64`) run slowly — build `arm64`. Apple has announced the wind-down of Rosetta (full support through macOS 27 in fall 2026, reduced after) — [[ts-x86-emulation-on-arm]].
10. **Tools:** Instruments (Time Profiler, CPU Counters), `powermetrics`, `sample` — [[tech-profiling-perf-vtune-uprof]]. Clang: `-mcpu=apple-m1` … `apple-m4`.
