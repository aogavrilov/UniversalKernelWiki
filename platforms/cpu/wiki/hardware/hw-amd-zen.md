---
id: hw-amd-zen
type: hardware
title: AMD Zen 1 to Zen 5 — CCD/CCX topology, AVX-512 on Zen 4/5, X3D cache, EPYC NPS modes
architecture: [x86-avx2, x86-avx512]
tags: [zen, x86, avx2, avx512, ccd, cache, numa, smt, bandwidth, laptop]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-isa-comparison, hw-cpu-memory-hierarchy, tech-threading-openmp-affinity-numa, ts-numa-and-ccd-misplacement, tech-simd-intrinsics-by-isa]
---

# AMD Zen

| Gen | Products | SIMD datapath | FP32 FLOP/cycle/core | L1D / L2 per core | L3 domain |
|---|---|---|---|---|---|
| Zen 1 / Zen+ | Ryzen 1000/2000, EPYC 7001 | 128-bit (AVX2 as 2 halves) | 16 | 32 KB / 512 KB | 8 MB per 4-core CCX |
| Zen 2 | Ryzen 3000, EPYC 7002 | 256-bit | 32 | 32 KB / 512 KB | 16 MB per 4-core CCX; chiplet CCDs + I/O die |
| Zen 3 | Ryzen 5000, EPYC 7003 | 256-bit | 32 | 32 KB / 512 KB | **32 MB per 8-core CCX/CCD** |
| Zen 4 | Ryzen 7000, EPYC 9004, Threadripper 7000 | 256-bit, **AVX-512 as two 256-bit passes** | 32 | 32 KB / 1 MB | 32 MB per CCD (X3D 96 MB) |
| Zen 5 | Ryzen 9000, EPYC 9005 | **512-bit** (desktop/server) | 64 | **48 KB** / 1 MB | 32 MB per CCD (X3D 96 MB) |
| Zen 5 mobile / 5c | Ryzen AI 300 (Strix Point), EPYC 9965 | mobile: 256-bit FP pipes (AVX-512 double-pumped); 5c on server: 512-bit | 32 mobile / 64 server | same | Strix Point L3: 16 MB (Zen 5) + 8 MB (Zen 5c) |

Web-checked: Zen 5 L1D 48 KB 12-way, L2 1 MB 16-way, 32 MB L3 per CCD with 96 MB on X3D, 512-bit datapath on Ryzen 9000/EPYC 9005 and 256-bit on Ryzen AI 300; EPYC 9755 128 cores and 9965 192 Zen 5c cores; Strix Point's FP units being 256-bit with four ports (2 FMA + 2 FADD), so AVX-512 is double-pumped and FP32 FMA peak is 32 FLOP/cycle (Chips and Cheese, uops.info; an early article claiming halved pipe counts was not borne out; Strix Halo and Fire Range not verified); Zen 6 listed as upcoming (datacenter expected Q4 2026, desktop 2027 per the source) with AVX512_BMM / AVX512_FP16 / AVX-VNNI-INT8 additions expected. Zen 1–4 numbers are from background knowledge.

## Kernel consequences

1. **Zen 4 AVX-512 does not raise FP32 peak** (two 256-bit passes) but keeps clocks high (no license downclock) and brings 32 registers, masks and new permutes. Use AVX-512 for convenience and instruction count, expect ≈ AVX2 peak — [[tech-simd-intrinsics-by-isa]]. **Zen 5 desktop/server doubles peak** with true 512-bit units.
2. **Instruction quirks (uops.info; verify on your SKU):** AMD gathers stay slow through Zen 4 (ymm `vpgatherdd` ≈ 8 cycles throughput since Zen 3, 16 on Zen 2; zmm ≈ 16.5 on Zen 4; Intel 3–5 for ymm), Zen 5 improves modestly (≈ 5.7 ymm, ≈ 12 zmm); `vpcompress*` to a **memory** destination is ≈ 72 cycles / 144 µops on Zen 4 (≈ 3 on Zen 5), the register form is fast — [[tech-simd-intrinsics-by-isa]].
3. **CCD is the cache-sharing unit.** Threads that share data should sit on the same CCD (Zen 3+: 8 cores); crossing CCDs goes through the I/O die and costs tens of ns more. On X3D, only one CCD has the big L3 on dual-CCD parts (7950X3D, 9950X3D; the 9950X3D2 has V-Cache on both CCDs): schedule cache-hungry threads on it — [[tech-threading-openmp-affinity-numa]].
4. **One CCD cannot saturate DRAM** (fabric link limit): bandwidth benchmarks need threads across CCDs — [[hw-cpu-memory-hierarchy]].
5. **EPYC NPS1/2/4** change NUMA nodes per socket (memory interleaving across channels); NPS4 gives lowest latency but requires NUMA-aware code — [[ts-numa-and-ccd-misplacement]].
6. **SMT:** gives 20–30% on branchy/latency-bound code, little or negative effect for GEMM-like kernels that already saturate FMA and L1/L2. Benchmark with `OMP_NUM_THREADS` = cores vs threads.
7. **Threadripper (non-PRO)** has only 4 DDR5 channels for up to 64 cores: bandwidth per core is low — [[pat-roofline-and-bandwidth-budget-cpu]].
8. **Zen 5c** cores are the same ISA at lower clocks with smaller caches per core (dense cloud/server); Strix Point mixes Zen 5 and 5c with separate L3 arrays.
9. Compiler targets: `-march=znver3/4/5`; GCC ≥ 13 and Clang default to 512-bit vectors for `znver4`/`znver5` (and to 256-bit for skylake-avx512, icelake, sapphirerapids) — test `-mprefer-vector-width=256` if short loops regress — [[hw-cpu-toolchain-support]].
