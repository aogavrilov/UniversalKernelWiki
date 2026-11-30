---
id: tech-benchmarking-methodology-cpu
type: technique
title: Benchmarking CPU kernels — frequency, warm-up, noise, pinning, dead-code elimination
architecture: [all]
tags: [benchmarking, profiling, power, thermal, linux, windows, macos, laptop, roofline, affinity]
confidence: high
evidence_basis: knowledge
see_also: [tech-profiling-perf-vtune-uprof, hw-cpu-spec-lookup, ts-cpu-laptop-power-thermal, pat-roofline-and-bandwidth-budget-cpu, tech-threading-openmp-affinity-numa]
---

# Benchmarking CPU kernels

A single timing is an anecdote. In this wiki's own test VM the same binary varied by ±30% between runs; the ratios were stable, the digits were not. The checklist below is what keeps conclusions honest.

## Before measuring

1. **Know the machine:** model, cores, SMT, the ISA tier — [[hw-identify-your-cpu]]; the theoretical FP32 peak and bandwidth — `python3 scripts/cpu_info.py "<model>"` ([[hw-cpu-spec-lookup]]).
2. **Fix the frequency if you can.** Linux: `cpupower frequency-set -g performance` and note turbo (`/sys/devices/system/cpu/intel_pstate/no_turbo`); Windows: High-performance power plan; laptops: plugged in, cool — [[ts-cpu-laptop-power-thermal]]. macOS has no governor control: let the machine cool between runs and report the observed behavior.
3. **Measure the actual clock**, not the label. A dependent chain of N one-cycle adds takes N cycles; `f = N / time`. The test VM calibrated to ~3.5 GHz this way. `perf stat` also reports `cycles` / `task-clock` = average GHz.
4. **Pin threads** (`taskset -c 2`, `OMP_PROC_BIND=close`) to P-cores on hybrid CPUs and away from busy cores — [[tech-threading-openmp-affinity-numa]].
5. **Quiesce:** close browsers, disable background indexing, check `steal` time in `top`/`mpstat` on cloud VMs (non-zero steal = noisy neighbors).

## Harness rules

```cpp
template <class F> double best_of(int reps, F&& f) {
  f();                                                 // warm-up: page faults, caches, branch predictors, lazy init, AMX permission
  double best = 1e30;
  for (int r = 0; r < reps; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    f();
    asm volatile("" ::: "memory");                     // stop the compiler from hoisting/removing the work
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  return best;
}
```

- **Report the minimum or median of ≥ 5 runs**, plus the spread; the minimum estimates the cost without interference, the median what users see.
- **Use the result** (checksum, volatile sink) or the optimizer may delete the loop. Check the assembly if a time looks too good.
- **Hot vs cold cache** answers different questions: a micro-kernel in L1 shows peak throughput (150–200 GFLOP/s AVX-512 SGEMM here), the same kernel on a big matrix shows what a user gets. Report which one you measured.
- **Size sweeps** (n = 1, 8, 64, 1K, 32K, 1M, 128M) reveal cache cliffs; one size hides them.
- **Allocate once** outside the timed region, 64-byte aligned (128 for Apple); page-fault cost is otherwise inside the number — pre-touch or use `MAP_POPULATE`.
- **Check correctness in the same binary** (reference comparison) so a "fast" wrong kernel can't pass.
- Compare against a **library baseline** (OpenBLAS/MKL/Accelerate/oneDNN/NumPy) and the **roofline** (achieved ÷ peak) rather than against your previous version only — [[pat-roofline-and-bandwidth-budget-cpu]].

## Interpreting

| Observation | Likely meaning |
|---|---|
| GFLOP/s > theoretical peak | wrong peak (FMA counted as 1 flop? wrong core count/clock) or the loop was optimized away |
| ~50% of AVX2 peak with perfect-looking code | one FMA unit active, 4 accumulators on a 2×FMA core, or frequency drop |
| Time doubles when threads double | oversubscription or bandwidth wall — [[ts-thread-oversubscription]] |
| First run slow, later runs fast | page faults, THP promotion, lazy library init, AMX/permission setup, boost ramp |
| Fast on AC, slow on battery | power limits — [[ts-cpu-laptop-power-thermal]] |
| Results differ by ±30% run-to-run | shared VM/noisy host: use more reps, min, and report ratios not absolutes |

## What to record with every result

CPU model + microcode/OS, compiler + version + flags, thread count and pinning, frequency governor/power mode, input sizes, cold or hot, min/median/spread. A number without those cannot be reproduced.

The wiki's own examples print the build line, the checks and the timing together so the evidence travels with the claim (`examples/README.md`).
