---
id: hw-cpu-memory-hierarchy
type: hardware
title: Cache, line size, page size and DRAM bandwidth per CPU family
architecture: [all]
tags: [cache, l1, l2, l3, cache-line, tlb, huge-pages, bandwidth, latency, numa, unified-memory, ccd, mesh]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-cpu-spec-lookup, tech-cache-blocking-and-tiling, tech-prefetch-nontemporal-and-huge-pages, tech-threading-openmp-affinity-numa, pat-roofline-and-bandwidth-budget-cpu]
---

# Memory hierarchy

| Family | L1D (per core) | L2 | L3 / last level | Cache line | Notes |
|---|---|---|---|---|---|
| Zen 2 / Zen 3 | 32 KB | 512 KB / core | 16 MB per 4-core CCX (Zen 2); 32 MB per 8-core CCX (Zen 3) | 64 B | L3 is a victim cache per CCX/CCD |
| Zen 4 | 32 KB | 1 MB / core | 32 MB per 8-core CCD (X3D: 96 MB) | 64 B | |
| Zen 5 | **48 KB**, 12-way | 1 MB / core, 16-way | 32 MB per CCD (X3D: 96 MB) | 64 B | web-checked; L1D 4-cycle, L2 14-cycle on the mobile part |
| Skylake-SP / Cascade Lake | 32 KB | **1 MB** / core | 1.375 MB per core, non-inclusive, mesh | 64 B | |
| Ice Lake-SP | 48 KB | 1.25 MB | 1.5 MB per core | 64 B | |
| Golden Cove (Alder Lake, Sapphire Rapids) | 48 KB | 1.25 MB client / **2 MB** server | client ring L3; SPR 1.875 MB per core | 64 B | |
| Raptor Cove | 48 KB | 2 MB | 36 MB on the 13900K | 64 B | |
| Lion Cove (Arrow Lake) | 48 KB L0 + 192 KB mid-level | 3 MB (Lunar Lake 2.5 MB) | 36 MB on the 285K | 64 B | web-checked; L0 is 4 cycles |
| Granite Rapids | 48 KB | 2 MB | 3 MB per core (504 MB on the 6980P) | 64 B | web-checked L3 |
| Apple M1–M4 P-core | **128 KB** | 12–16 MB **shared per cluster** | SLC 8–48 MB | **128 B** | no SMT; 16 KB pages |
| Neoverse N1 / V1 / V2 | 64 KB | 0.5–1 MB (N1), 1 MB (V1), 1–2 MB (V2) | 32 MB class, mesh | 64 B | Graviton4: 2 MB L2 per core (web-checked) |
| Oryon v1 | 96 KB | 12 MB per 4-core cluster | – | 64 B | 42 MB total cache on X Elite (web-checked) |
| Cortex-A76 (Pi 5) | 64 KB | 512 KB / core | 2 MB | 64 B | |

Latencies are version- and clock-dependent; typical orders of magnitude are L1 4–5 cycles, L2 12–16, L3 40–50+ cycles (mesh and multi-CCD parts higher), DRAM 80–120 ns. Measure with a pointer-chase benchmark rather than trusting a table.

## Line and page size gotchas

- **Apple Silicon has 128-byte cache lines and 16 KB pages.** Pad shared counters to 128 B, align hot buffers to 128 B, and do not assume 4 KB-page tricks (`mmap` alignment, guard pages) — [[ts-false-sharing-and-line-size]] (see also [[tech-threading-openmp-affinity-numa]]).
- Linux on Arm servers may use 4 KB, 16 KB or 64 KB base pages depending on the distribution kernel; query `getconf PAGESIZE`.
- x86 hardware prefetchers often fetch adjacent 64 B line pairs, so effective false-sharing granularity can be 128 B there too.
- Huge pages (2 MB x86, 2 MB/32 MB Arm) cut TLB misses for large buffers — [[tech-prefetch-nontemporal-and-huge-pages]].

## DRAM bandwidth

Peak GB/s = transfer rate (MT/s) x bytes per transfer / 1000: one 64-bit DDR channel moves 8 B per transfer, so DDR5-5600 gives 44.8 GB/s per channel and 89.6 GB/s in dual channel. LPDDR5X-7500 on a 128-bit bus gives 120 GB/s. Examples from `data/cpu-specs.csv`:

| Class | Typical spec bandwidth | Per core |
|---|---|---|
| Desktop dual-channel DDR5 | 80–100 GB/s | 3–6 GB/s with all cores busy |
| Threadripper 4-channel | 166 GB/s | 2.6 GB/s (64 cores) |
| Server 8–12 channel DDR5 | 300–615 GB/s | 3–5 GB/s |
| Apple M4 / M4 Pro / M4 Max | 120 / 273 / 546 GB/s | 12–34 GB/s |
| Raspberry Pi 5 | 17 GB/s | 4 GB/s |

Reachable bandwidth with a STREAM-style kernel is usually 60–90% of spec and needs many cores on servers (a single core reaches only tens of GB/s). On Apple chips the full bandwidth is shared with the GPU. Large-core-count x86 servers split memory across NUMA domains — [[tech-threading-openmp-affinity-numa]].

## Consequences

1. Anything with arithmetic intensity below ridge point (FLOP/B = peak FLOPS / bandwidth, typically 5–25 on these CPUs) is memory-bound — [[pat-roofline-and-bandwidth-budget-cpu]].
2. L2 fits the A or B panel of a GEMM, L1 the micro-panels — [[pat-gemm-tile-configs-by-isa]].
3. Benchmarks with buffers that fit in a 96–512 MB L3 (X3D, EPYC, Granite Rapids) measure the cache, not DRAM — [[tech-benchmarking-methodology-cpu]].
