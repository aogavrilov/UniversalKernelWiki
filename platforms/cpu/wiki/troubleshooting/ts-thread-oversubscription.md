---
id: ts-thread-oversubscription
type: troubleshooting
title: Too many threads — BLAS x OpenMP nesting, container CPU quotas, cloud vCPUs, spin-waiting
architecture: [all]
tags: [threading, openmp, smt, affinity, openblas, mkl, pytorch, linux, benchmarking]
confidence: high
evidence_basis: knowledge
see_also: [tech-threading-openmp-affinity-numa, tech-benchmarking-methodology-cpu, ts-slower-than-blas-library, hw-identify-your-cpu]
---

# Oversubscription

**Symptom.** Adding threads makes the program slower; `top` shows 100% CPU on many cores but little progress; high *system* time; throughput varies wildly between runs; latency of a service spikes under load; a Python job using NumPy/PyTorch in multiple processes slows down as processes are added.

## Common sources

| Source | Mechanism |
|---|---|
| **Nested pools** | OpenMP region calls a BLAS function that starts its own thread pool: T × T threads. Same for PyTorch intra-op threads inside DataLoader workers, or joblib/multiprocessing × NumPy |
| **Several processes × all cores** | each process sizes its pool to `nproc`; four processes ⇒ 4x oversubscription |
| **Container CPU quota** | `nproc`/`os.cpu_count()` report the host's cores while the cgroup limits CPU time (`cpu.max`): 64 threads run on a quota of 4 CPUs and get throttled (`cpu.stat: nr_throttled`) |
| **SMT / cloud vCPU** | on most x86 clouds a vCPU is a hyperthread (not on AWS C7a/M7a/R7a): 16 threads on 8 vCPUs = 8 cores' FMA throughput |
| **Spin-waiting runtimes** | OpenMP/MKL busy-wait at barriers (`OMP_WAIT_POLICY=active`); when threads outnumber cores, waiting threads steal the slot of working threads |
| **Hybrid CPUs** | extra threads land on E-cores and become stragglers at barriers — [[tech-threading-openmp-affinity-numa]] |

## Diagnose

```bash
top -H -p <pid>                    # per-thread CPU; count threads vs cores
cat /sys/fs/cgroup/cpu.max ; grep -E 'nr_throttled|throttled_usec' /sys/fs/cgroup/cpu.stat
python3 -c "import os; print(os.cpu_count(), len(os.sched_getaffinity(0)))"      # host cores vs allowed cores
perf stat -e context-switches,cpu-migrations ./app                                          # many switches/migrations = oversubscribed
```

## Fix

1. **One owner of parallelism.** Either the outer OpenMP/multiprocessing level or the BLAS level: `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(n)`, `VECLIB_MAXIMUM_THREADS=1` (macOS Accelerate) inside parallel workers; use `threadpoolctl` in Python.
2. **Size pools to the allowed CPUs**, not the host: `len(os.sched_getaffinity(0))` and the cgroup quota (`cpu.max`, quota/period — affinity does not reflect `--cpus` or Kubernetes limits), `omp_get_max_threads()` after the container is configured; set `OMP_NUM_THREADS` explicitly in container entrypoints.
3. **Count physical cores** (`lscpu`: cores per socket × sockets) for compute-bound code; on x86 clouds halve vCPUs. Graviton vCPUs are cores — [[hw-identify-your-cpu]].
4. **Pin** (`OMP_PROC_BIND`, `taskset`) when running several jobs: give each job a disjoint core set.
5. **Passive waiting** when sharing a machine: `OMP_WAIT_POLICY=passive`, `KMP_BLOCKTIME=0`.
6. **Benchmark with the production concurrency**, not an idle machine — [[tech-benchmarking-methodology-cpu]].
