---
id: ts-numa-and-ccd-misplacement
type: troubleshooting
title: Multi-socket / multi-CCD scaling stalls — NUMA first-touch, interleaving, SNC/NPS modes, VM topology
architecture: [x86-avx2, x86-avx512, x86-amx, arm-neon, arm-sve]
tags: [numa, ccd, threading, memory-bound, bandwidth, affinity, openmp, xeon, zen, graviton, latency, linux, windows]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-threading-openmp-affinity-numa, hw-amd-zen, hw-intel-xeon-avx512-amx, hw-arm-neoverse-graviton, pat-decode-gemv-memory-bound-cpu, pat-roofline-and-bandwidth-budget-cpu]
---

# NUMA and chiplet misplacement

**Symptom.** A memory-bound kernel (STREAM triad, decode GEMV, large reductions) reaches only 30–60% of the machine's bandwidth; scaling stops at one socket or one CCD worth of threads; the same job is 2x faster when pinned to one NUMA node; run-to-run variance is large; `top` shows all threads busy but `numastat` shows most pages on one node.

## Causes

1. **Serial initialization:** one thread allocates and zeros (or reads a model file into) the arrays, so Linux's first-touch policy places **all pages on its node**; other nodes then read remotely over the inter-socket/inter-die link — [[tech-threading-openmp-affinity-numa]].
2. **Threads migrate** between sockets/CCDs because no affinity is set (`OMP_PROC_BIND` off), so data and compute drift apart.
3. **Wrong NUMA mode in firmware:** EPYC `NPS1` interleaves memory across all channels (good bandwidth, higher average latency); `NPS4` makes four nodes and needs NUMA-aware code. Xeon SNC2/SNC4 splits each socket into nodes similarly — [[hw-amd-zen]], [[hw-intel-xeon-avx512-amx]].
4. **Chiplet L3 islands:** on Zen each CCD has its own L3; threads sharing data across CCDs pay IO-die latency. Threads on one CCD reading data produced on another miss in L3.
5. **VMs and containers hide topology:** a guest sees a flat UMA machine while its vCPUs hop between physical nodes; cgroup `cpuset` restricts cores but not always memory nodes.
6. **Transparent huge pages / NUMA balancing** moving pages after the fact (`kernel.numa_balancing`) adds jitter in HPC-style runs.

## Diagnose

```bash
lscpu | grep -i numa ; numactl --hardware           # nodes, distances, memory per node
numastat -p <pid>                                    # where this process's pages actually are
perf stat -e node-loads,node-load-misses ./app       # remote accesses (event availability varies)
OMP_DISPLAY_AFFINITY=TRUE ./app                      # which core each thread is on
```

Test: run with `numactl --cpunodebind=0 --membind=0` (single node) and `--interleave=all`; compare throughput. If the single-node run per node is near half the all-node run's bandwidth but the all-node run is *not* twice a node's, placement is wrong.

## Fix

1. **Parallel first-touch** with the same static schedule that the compute uses (code in [[tech-threading-openmp-affinity-numa]]); avoid `std::vector` value-initialization for large arrays or touch in parallel after allocation.
2. **Bind threads:** `OMP_PLACES=cores OMP_PROC_BIND=close` (or `spread` to use all sockets' bandwidth), `numactl`, `taskset`, Windows processor-group APIs.
3. **Shared read-only data** (model weights): interleave (`numactl --interleave=all`, `set_mempolicy`) or keep one replica per node when memory allows; per-node shards with threads bound to their shard are best for decode — [[pat-decode-gemv-memory-bound-cpu]].
4. **Check firmware NPS/SNC** for the workload: NPS1/SNC off for bandwidth-bound code that is not NUMA-aware; NPS4/SNC4 for NUMA-aware code that wants low latency.
5. **Size thread teams to the L3 domain**: one team per CCD (8 cores on Zen 3+); don't share mutable data across teams.
6. In VMs, expose topology (vNUMA) or pin vCPUs; in Kubernetes use the topology-aware CPU/memory manager (`static` CPU policy, `Topology Manager`).

Reference numbers for what to expect: [[pat-roofline-and-bandwidth-budget-cpu]].
