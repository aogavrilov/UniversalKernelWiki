---
id: tech-threading-openmp-affinity-numa
type: technique
title: Threading — OpenMP placement, first-touch, NUMA/CCD/SNC, hybrid P/E cores, SMT and cloud vCPUs
architecture: [all]
tags: [threading, openmp, affinity, numa, smt, ccd, hybrid-cores, memory-bound, linux, windows, macos, bandwidth]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [ts-numa-and-ccd-misplacement, ts-thread-oversubscription, ts-false-sharing-and-line-size, hw-cpu-memory-hierarchy, hw-amd-zen, hw-intel-xeon-avx512-amx, hw-intel-core-client, hw-apple-silicon, tech-benchmarking-methodology-cpu]
---

# Threading and placement

Two problems decide multi-thread scaling on CPUs: **where the threads run** (cores, SMT siblings, CCDs, sockets, P vs E cores) and **where the memory lives** (which NUMA node/channel pages were first touched on).

## Environment recipe (OpenMP)

```bash
export OMP_NUM_THREADS=<physical cores you want>      # not nproc on SMT machines (see below)
export OMP_PLACES=cores                                 # one place per physical core (SMT siblings share a place)
export OMP_PROC_BIND=close                              # pack threads near each other (share L3/CCX); 'spread' for bandwidth-bound across sockets
# Intel runtime: KMP_AFFINITY=granularity=fine,compact,1,0 ;  GNU: GOMP_CPU_AFFINITY="0-15"
# (alternatives, not additions: KMP_AFFINITY overrides OMP_PLACES/OMP_PROC_BIND; OMP_PLACES overrides GOMP_CPU_AFFINITY)
numactl --cpunodebind=0 --membind=0 ./app               # single-socket run; or --interleave=all for shared irregular data
```

Check the result: `OMP_DISPLAY_AFFINITY=TRUE`, or `ps -L -o psr,tid -p <pid>`, `lscpu -e`, `lstopo`. Platform detail — [[hw-identify-your-cpu]].

## First-touch: initialize with the same threads/schedule that compute

Linux places a page on the NUMA node of the thread that first writes it. A serial `memset` or `malloc`+loop in the main thread puts the whole array on one node and every other node then reads remotely.

```cpp
double* a = (double*)aligned_alloc(64, n * sizeof(double));      // untouched: no pages yet
#pragma omp parallel for schedule(static)
for (size_t i = 0; i < n; ++i) a[i] = 0.0;                       // pages land near the thread that will use them
#pragma omp parallel for schedule(static)                          // same static schedule => same thread owns same range
for (size_t i = 0; i < n; ++i) a[i] = f(a[i]);
```

`std::vector` and `memset` touch the pages serially (a large `calloc` does not touch them) — allocate raw and touch in parallel, or use `numa_alloc_interleaved`. Details and diagnosis in [[ts-numa-and-ccd-misplacement]].

## Topology units

| Platform | Locality domains to respect |
|---|---|
| AMD Zen 2–5 desktop/server | **CCD** (8 cores Zen 3+) with its own L3 slice; cross-CCD traffic goes through the IO die. EPYC `NPS1/2/4` splits memory channels into NUMA nodes; in NPS1 interleaving spreads one page over all channels — [[hw-amd-zen]] |
| Intel Xeon | socket (UPI) and, with SNC2/SNC4 (Sub-NUMA Clustering) on Sapphire Rapids+, 2–4 nodes per socket; mesh latency grows with distance — [[hw-intel-xeon-avx512-amx]] |
| Intel client (Alder Lake+) | **hybrid**: P-cores (with SMT), E-core clusters, LP-E; no NUMA — [[hw-intel-core-client]] |
| Apple Silicon | P cluster, E cluster, one unified memory; **no hard core pinning** — [[hw-apple-silicon]] |
| Graviton / Grace / Altra | one or two NUMA nodes (Altra Max, 2-socket Graviton instances); **no SMT**: vCPU = core — [[hw-arm-neoverse-graviton]] |

## SMT (Hyper-Threading)

- For FMA- or AMX-saturating kernels, one thread per physical core is usually best; the sibling only shares ports, L1 and L2. Memory-latency-bound code (pointer chasing, gather, sparse) often gains 10–30% from SMT.
- **Cloud vCPU on most x86 instances = one hyperthread** (except AWS M7a/C7a/R7a, where a vCPU is a core), so an "8 vCPU" instance usually has 4 physical cores. On Graviton a vCPU is a full core. `nproc` therefore means different amounts of compute per thread — normalize benchmarks per physical core — [[hw-cpu-spec-lookup]].
- Linux lists SMT siblings in `/sys/devices/system/cpu/cpu0/topology/thread_siblings_list`; `OMP_PLACES=cores` already groups them.

## Hybrid Intel (P + E) and Apple (P + E)

- Statically scheduled loops finish at the speed of the slowest thread; an E-core is roughly half a P-core for vector math (and lacks AVX-512 even where P-cores have it). Use `schedule(dynamic, chunk)` / `guided`, a work-stealing pool, or restrict to P-cores (`OMP_PLACES="{0}:8:2"` style lists, `taskset -c`, Windows `SetThreadAffinityMask`, and EcoQoS: `SetThreadInformation`/ThreadPowerThrottling pushes background threads toward E-cores, so opt latency-critical threads out with ControlMask set and StateMask 0).
- macOS: you cannot pin to cores; steer with QoS: `QOS_CLASS_USER_INITIATED`/`USER_INTERACTIVE` threads are normally scheduled on P-cores and `BACKGROUND` threads on E-cores (a scheduler policy, not a guarantee). Thread counts above the number of P-cores spill onto E-cores and may slow barrier-heavy code.

## Windows specifics

Before Windows 11 / Server 2022, more than 64 logical processors are split into **processor groups** (newer Windows lets a process span all groups by default); legacy affinity APIs act inside one group, so a 128-thread machine may run a naive pool on half of its cores. Use the group-aware APIs (`SetThreadGroupAffinity`) or a runtime that does (recent OpenMP, oneTBB). Power plan "Balanced" vs "High performance" changes sustained clocks — [[ts-cpu-laptop-power-thermal]].

## BLAS / framework threads

BLAS libraries (OpenBLAS, MKL, BLIS) and PyTorch/NumPy create their own thread pools. Calling BLAS from inside an OpenMP parallel region, or running several processes each with `nproc` threads, oversubscribes the machine: set `OPENBLAS_NUM_THREADS=1` / `MKL_NUM_THREADS=1` inside parallel regions and divide cores among processes — [[ts-thread-oversubscription]].

## Scaling checklist

1. Memory-bound kernels stop scaling at the **bandwidth wall** — often at 25–50% of the cores of a server socket; measure the scaling curve and stop adding threads there — [[pat-roofline-and-bandwidth-budget-cpu]].
2. Give each thread a disjoint block of the output; shared counters are false-sharing bait — [[ts-false-sharing-and-line-size]].
3. Parallelize the outer loop with large grains (fork/join costs microseconds); avoid nested parallel regions.
4. Make timings repeatable: fixed frequency governor, threads pinned, same cores each run — [[tech-benchmarking-methodology-cpu]].
