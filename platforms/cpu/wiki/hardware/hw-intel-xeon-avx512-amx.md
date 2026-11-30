---
id: hw-intel-xeon-avx512-amx
type: hardware
title: Intel Xeon — Skylake-SP to Granite Rapids: AVX-512 license effects, VNNI, bf16/fp16 and AMX tiles
architecture: [x86-avx512, x86-amx]
tags: [xeon, x86, avx512, vnni, amx, bf16, fp16, mesh, numa, cache, bandwidth]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-isa-comparison, tech-amx-tiles, tech-int8-vnni-dotprod-quantization, tech-threading-openmp-affinity-numa, hw-cpu-memory-hierarchy]
---

# Intel Xeon (server / workstation)

| Family (year) | Core | Cores (max) | Memory | New SIMD / matrix features |
|---|---|---|---|---|
| Skylake-SP (2017) | Skylake | 28 | 6 x DDR4-2666 | AVX-512 F/CD/BW/DQ/VL; 2 FMA units on Platinum, Gold 6xxx and Gold 5122 (1 on other Gold 5xxx, Silver, Bronze; check ARK "AVX-512 FMA units") |
| Cascade Lake (2019) | Skylake | 28–56 | 6 x DDR4-2933 | **AVX512-VNNI** (`vpdpbusd`) |
| Cooper Lake | Skylake | 28 | 6 x DDR4-3200 | AVX512-BF16 |
| Ice Lake-SP (2021) | Sunny Cove | 40 | 8 x DDR4-3200 | VBMI2, GFNI, VAES, IFMA; smaller AVX-512 frequency penalty |
| Sapphire Rapids (2023) | Golden Cove | 60 | 8 x DDR5-4800 (Max: HBM2e) | **AMX** (tiles, int8/bf16), AVX512-FP16, AVX-VNNI |
| Emerald Rapids (2023) | Raptor Cove | 64 | 8 x DDR5-5600 | same ISA, larger caches |
| Granite Rapids / Xeon 6 P (2024; 6900P — 6500P/6700P have ≤ 86 cores and 8 channels) | Redwood Cove | 128 | 12 x DDR5-6400 (MRDIMM up to 8800) | **AMX-FP16**, AVX512-FP16 |
| Sierra Forest / Xeon 6 E (2024) | Crestmont | 288 | 12 channels | **no AVX-512, no AMX** (AVX2 + AVX-VNNI, AVX-VNNI-INT8, IFMA, NE-CONVERT) |

Web-checked: Granite Rapids launch (Sep 2024), up to 128 cores / 12 DDR5 channels, DDR5-6400 and MRDIMM up to 8800 MT/s, 504 MB L3 on the 6980P (≈ 3.9 MB per core), AMX with FP16 acceleration, AVX512-FP16, TDP up to 500 W. Older rows are from background knowledge.

## AMX in one paragraph

Eight 1 KB tile registers (16 rows x 64 bytes). One `tdpbf16ps` multiplies 16x32 bf16 by 32x16 bf16 into a 16x16 fp32 tile (8192 MACs); Intel quotes 1024 bf16 ops/cycle/core and 2048 int8 ops/cycle/core. Linux requires a per-process permission request, and the tile config must be loaded before use — [[tech-amx-tiles]] has verified code. In a test on a Sapphire Rapids-class VM a simple 2x2-tile bf16 kernel reached ~530 GFLOP/s on one thread, about 2.7x the AVX-512 fp32 micro-kernel on the same machine (see `examples/`).

## Server-specific kernel advice

1. **Two 512-bit FMA units** give 64 FP32 FLOP/cycle on Platinum, Gold 6xxx and Gold 5122; other Gold 5xxx, Silver and Bronze have one — check the ARK "AVX-512 FMA units" field.
2. **AVX-512 license (Skylake-SP / Cascade Lake):** heavy 512-bit instructions can lower the core clock and affect neighbors on the same core. Ice Lake and later reduced this; Sapphire Rapids and later show far less. Measure sustained clock under your kernel (perf stat, `turbostat`) rather than assuming — [[tech-benchmarking-methodology-cpu]].
3. **int8:** `vpdpbusd` computes u8 x s8 without saturation; `vpmaddubsw` (AVX2 path) saturates — [[tech-int8-vnni-dotprod-quantization]].
4. **NUMA:** two sockets (UPI) plus sub-NUMA clustering (SNC2/SNC4) on Sapphire Rapids and later split each socket into nodes. First-touch placement and `numactl`/`OMP_PROC_BIND` decide whether you see 300 GB/s or half — [[tech-threading-openmp-affinity-numa]], [[ts-numa-and-ccd-misplacement]].
5. **Cache:** L2 is 1–2 MB per core and L3 is non-inclusive; blocking should target L2 — [[pat-gemm-tile-configs-by-isa]].
6. **Hyper-Threading** rarely helps FMA/AMX-saturating kernels and can hurt via L1/L2 sharing; on most Intel/AMD clouds the `vCPU` unit is a hyperthread, not a core (AWS C7a/M7a/R7a are an exception) — [[tech-threading-openmp-affinity-numa]].
7. **Cloud VMs** may hide AVX-512/AMX flags; verify with `lscpu` inside the instance — [[hw-identify-your-cpu]].
