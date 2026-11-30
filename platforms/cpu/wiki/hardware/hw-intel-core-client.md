---
id: hw-intel-core-client
type: hardware
title: Intel Core client CPUs — Skylake to Panther Lake: AVX2/AVX-512 history, hybrid P/E cores, no-SMT generations
architecture: [x86-avx2, x86-avx512]
tags: [intel-core, x86, avx2, avx512, avx-vnni, hybrid-cores, smt, cache, power, laptop, windows]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-isa-comparison, hw-intel-xeon-avx512-amx, ts-avx512-missing-on-hybrid-intel, tech-threading-openmp-affinity-numa, ts-cpu-laptop-power-thermal]
---

# Intel Core client

| Generation | Core (P / E) | Vector ISA | Notes |
|---|---|---|---|
| 6th–10th (Skylake … Comet Lake) | Skylake | AVX2, 2 x 256-bit FMA (Cannon Lake, Ice Lake mobile and Skylake-X HEDT have AVX-512) | 4–10 cores, ring bus, 256 KB L2/core |
| 11th (Rocket Lake, Tiger Lake U) | Cypress / Willow Cove | **AVX-512** (one 512-bit FMA unit), VNNI | smaller frequency penalty than server; FP32 peak equals AVX2 |
| 12th Alder Lake | Golden Cove / Gracemont | AVX2, **AVX-512 disabled**, AVX-VNNI | hybrid; 1.25 MB L2 per P-core; DDR5 or DDR4 |
| 13th/14th Raptor Lake | Raptor Cove / Gracemont | AVX2 + AVX-VNNI | 2 MB L2 per P-core; up to 8P+16E |
| Core Ultra 1 (Meteor Lake) | Redwood Cove / Crestmont (+2 LP-E) | AVX2 + AVX-VNNI | chiplet SoC |
| Core Ultra 2 (Arrow Lake S, Lunar Lake) | **Lion Cove** / Skymont | AVX2, AVX-VNNI, AVX-VNNI-INT8, AVX-IFMA, AVX-NE-CONVERT; **AVX-512 not exposed** | **no Hyper-Threading**; 3 MB (Arrow) / 2.5 MB (Lunar) L2 |
| Core Ultra 3 (Panther Lake, Jan 2026) | Cougar Cove / Darkmont | AVX2, AVX-VNNI, AVX-IFMA (AVX-512 not listed) | up to 16 cores (4P+8E+4LP-E); LPDDR5X-9600 or DDR5-7200; no HT |
| Nova Lake (expected late 2026) | Coyote Cove / Arctic Wolf | **unverified**: AVX10.2 and APX are expected; AVX-512 status reported inconsistently | do not rely on it |

Web-checked: Arrow Lake core split, absence of HT, AVX-512 not exposed (whether Lion Cove silicon contains it is not documented), 3 MB L2 and 36 MB L3 on the 285K, DDR5 speeds; Lion Cove FP ports (2 multiply/FMA + 2 add) and 4-cycle 48 KB L0; Panther Lake launch and core types; Nova Lake as "expected". Earlier generations are from background knowledge.

## What matters for kernels

1. **Peak FP32 is 32 FLOP/cycle per P-core on every generation** here (two 256-bit FMA ports); AVX-512 on 11th gen does not raise it. Gains come from fewer instructions, masking, and VNNI — [[tech-simd-intrinsics-by-isa]].
2. **No AVX-512 on 12th gen and newer client parts.** Dispatch to AVX2 (+ AVX-VNNI for int8) — [[ts-avx512-missing-on-hybrid-intel]], [[tech-runtime-dispatch-and-multiversioning]].
3. **E-cores are slower and narrower** (Gracemont executes 256-bit ops as two 128-bit halves; Skymont is reported to have four 128-bit vector pipes). A statically partitioned parallel loop is limited by the slowest thread: use dynamic scheduling or run on P-cores only — [[tech-threading-openmp-affinity-numa]].
4. **No Hyper-Threading from Arrow Lake / Lunar Lake / Panther Lake on:** logical CPUs = cores. Do not assume `threads = 2 x cores`.
5. **Denormal assists are expensive** on Intel (about 130 cycles on Lion Cove per Chips and Cheese) — [[tech-reductions-and-numerics]], [[ts-denormal-slowdowns]].
6. **Memory is dual-channel**: 90–150 GB/s. Anything below ~20 FLOP/B is bandwidth-bound — [[pat-roofline-and-bandwidth-budget-cpu]]. Arrow Lake DRAM latency is high (over 560 core cycles at DDR5-8000 in a Chips and Cheese 7-Zip test), so prefetching and long streams matter.
7. **Power limits, not the spec sheet, set clocks**: PL1/PL2 and laptop TGP — [[ts-cpu-laptop-power-thermal]].
8. Windows 11 uses Thread Director hints to place threads; background/low-priority threads may land on E-cores. Pin latency-critical benchmark threads and record P/E layout — [[tech-benchmarking-methodology-cpu]].
