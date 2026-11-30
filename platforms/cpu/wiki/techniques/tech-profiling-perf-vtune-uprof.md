---
id: tech-profiling-perf-vtune-uprof
type: technique
title: Profiling CPU kernels — perf, top-down analysis, VTune, AMD uProf, Instruments, likwid
architecture: [all]
tags: [profiling, perf, vtune, uprof, instruments, benchmarking, linux, windows, macos, cache, bandwidth, roofline]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [tech-benchmarking-methodology-cpu, pat-roofline-and-bandwidth-budget-cpu, ts-accumulator-spills-and-register-pressure, ts-false-sharing-and-line-size, ts-numa-and-ccd-misplacement]
---

# Profiling

Profile after the benchmark is stable ([[tech-benchmarking-methodology-cpu]]). Questions in order: is the time where I think it is (hotspot)? is it compute-, cache- or memory-bound? is the generated code what I intended?

## Linux `perf` (all architectures)

```bash
perf stat -e cycles,instructions,task-clock ./app                       # IPC and average GHz
perf stat -e cache-references,cache-misses,branch-misses,dTLB-load-misses ./app
perf record -F 999 -g -- ./app && perf report                           # hotspots with call graph (build with -fno-omit-frame-pointer or --call-graph dwarf)
perf annotate --stdio -s <symbol>                                       # instructions of the hot loop: spills? vector width? vzeroupper?
perf stat -d ./app                                                      # adds L1/LLC load stats
```

- **IPC** (instructions/cycle) of a well-vectorized FMA loop is low in instruction count but the *FLOP rate* is what matters: compute GFLOP/s from your own flop count and compare with [[hw-cpu-spec-lookup]] peak.
- **Top-down** (retiring / bad speculation / frontend / backend-memory / backend-core): Intel `perf stat --topdown` / `-M TopdownL1,TopdownL2` on recent kernels, AMD Zen 4+ `-M PipelineL1`. Backend-memory-bound ⇒ blocking, prefetch, NT stores, huge pages; backend-core-bound ⇒ port pressure, dependency chains, divides.
- `perf_event_paranoid` may need `sysctl kernel.perf_event_paranoid=1`; **many cloud VMs do not expose the PMU** (cycles may exist, cache events do not) — fall back to timing and static analysis.
- **Verify the instruction mix** with `perf annotate` or `objdump -d`: look for stores to `(%rsp)` in the inner loop (accumulator spills — [[ts-accumulator-spills-and-register-pressure]]), `vzeroupper`, scalar `vaddss` chains in a "vectorized" reduction, `vgather` in the hot path.

## Memory-bandwidth and cache-line problems

- Uncore counters report DRAM traffic — Intel client (Sandy Bridge–Comet Lake): `uncore_imc/data_reads/`, `data_writes/` (MiB); Alder/Meteor Lake: `data_read`/`data_write`; Xeon: `uncore_imc_*/cas_count_read/`, `cas_count_write/` (× 64 B); names vary, check `perf list`; compare with the bytes your algorithm should move.
- False sharing: `perf c2c record/report` (Linux; Intel, AMD IBS except Zen 3, Arm64 with SPE) lists cache lines with cross-core contention — [[ts-false-sharing-and-line-size]].
- NUMA: `numastat -p <pid>`, `perf stat -e node-loads,node-load-misses` — [[ts-numa-and-ccd-misplacement]].

## Vendor tools

| Tool | Platform | Use |
|---|---|---|
| Intel VTune Profiler | Windows/Linux, Intel (limited on AMD) | hotspots, microarchitecture exploration (top-down), memory access, threading; free |
| AMD uProf | Windows/Linux, AMD | IBS-based sampling, power, cache and DRAM bandwidth; also works for CPU hot spots on Intel with less detail |
| Apple Instruments | macOS | Time Profiler, CPU Counters (limited, chip-dependent event set), Power Profiler; `xctrace` for scripting |
| Arm Streamline / Linux perf | Arm servers, Android | PMU-based sampling; Graviton exposes the standard Neoverse PMU on bare-metal and most instance types (check) |
| likwid (`likwid-perfctr -g FLOPS_SP`, `MEM`) | Linux x86 (partial Arm) | hardware counters per core with ready-made groups for FLOP rate, memory bandwidth, cache |
| Windows Performance Analyzer / ETW | Windows | system-wide sampling, context switches, scheduler/affinity problems |

## Workflow

1. Time the whole thing; find the top function (`perf record`) — optimize only what dominates.
2. `perf stat` the hot function in isolation (micro-benchmark): IPC, cache and TLB misses, GHz.
3. Decide bound type using the roofline — [[pat-roofline-and-bandwidth-budget-cpu]].
4. Change one thing; re-measure with the same harness; keep the table of results.

Per-OS counter availability and event names change between kernels and CPU generations, so the commands above are starting points — consult `perf list` on the target.
