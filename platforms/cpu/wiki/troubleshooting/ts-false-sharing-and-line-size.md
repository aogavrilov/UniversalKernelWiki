---
id: ts-false-sharing-and-line-size
type: troubleshooting
title: False sharing — threads slow each other down on adjacent data (64 B x86, 128 B Apple)
architecture: [all]
tags: [false-sharing, cache-line, threading, atomics, openmp, profiling, apple-silicon, alignment]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-threading-openmp-affinity-numa, hw-cpu-memory-hierarchy, hw-apple-silicon, tech-profiling-perf-vtune-uprof]
---

# False sharing

**Symptom.** A parallel loop gets slower, or scales negatively, as threads are added, although the threads touch *different* variables: per-thread counters, partial sums in an array indexed by thread id, adjacent flags, a struct whose fields are written by different threads. `perf` shows many cache-miss/`HITM` events; CPU time is high and useful work low.

**Cause.** Cores keep data coherent in whole cache lines (64 bytes on x86 and most Arm cores; **128 bytes on Apple Silicon**). Two threads writing different words in the same line force the line to bounce between their L1 caches on every write, even though no data is logically shared.

## Measured

`examples/false_sharing.cpp` — two threads, each incrementing its own `volatile long` 200M times (shared 2-vCPU VM; absolute numbers noisy):

| Layout | Time |
|---|---|
| counters adjacent (same line) | 0.48–0.55 s |
| padded to 64 B | 0.06–0.08 s |
| padded to 128 B | 0.07–0.08 s (no further gain on this VM) |

About **6–8x** from padding alone (three runs). Padding to 128 B costs nothing and also covers the adjacent-line prefetcher (Intel pairs two 64-byte lines in L2) and Apple's 128-byte line.

## Fix

```cpp
struct alignas(128) PaddedCounter { std::atomic<long> v; };      // one per thread; 128 covers x86 pairs + Apple
std::vector<PaddedCounter> counters(nthreads);                   // vector of an over-aligned type needs C++17 aligned new
// C++17: std::hardware_destructive_interference_size (GCC warns it is ABI-unstable; a fixed 128 is the safer constant)
```

1. **Accumulate in locals/registers** and write the result once at the end of the loop (`#pragma omp parallel for reduction(+:sum)` does this); a shared array of partial sums with `sum[tid]` updated inside the loop is the classic trap.
2. **Pad or align** per-thread structs to 128 bytes; keep read-mostly data (read by all, written rarely) away from frequently written data.
3. **Partition output arrays by contiguous chunks** (>= several lines per thread) rather than interleaving elements `i % nthreads`; chunk boundaries should be multiples of 128 bytes.
4. **Atomics make it worse**, not better: contended atomic increments on one line serialize; use per-thread counters and combine.

## Diagnose

- `perf c2c record -- ./app` then `perf c2c report` lists shared cache lines with cross-core `HITM` and the code addresses involved (Linux; Intel, AMD IBS except Zen 3, Arm64 with SPE).
- Intel VTune Microarchitecture Exploration (Contested Accesses), then Memory Access; AMD uProf; on macOS Instruments counters are limited.
- Quick experiment: run with 1 thread vs 2: if 2 threads take longer than 1 for the same total work, and padding changes the time, it is false sharing.

See also the memory-system overview — [[hw-cpu-memory-hierarchy]] — and the threading checklist — [[tech-threading-openmp-affinity-numa]]. Profiling workflow: [[tech-profiling-perf-vtune-uprof]].
