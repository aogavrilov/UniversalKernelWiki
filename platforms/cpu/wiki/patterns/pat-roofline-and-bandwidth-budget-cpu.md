---
id: pat-roofline-and-bandwidth-budget-cpu
type: pattern
title: CPU roofline — peak FLOPs, memory bandwidth, ridge points and how to budget a kernel
architecture: [all]
tags: [roofline, bandwidth, memory-bound, cpu-specs, cache, benchmarking, latency, numa]
confidence: medium
evidence_basis: knowledge
see_also: [hw-cpu-spec-lookup, hw-cpu-memory-hierarchy, pat-decode-gemv-memory-bound-cpu, tech-benchmarking-methodology-cpu, tech-prefetch-nontemporal-and-huge-pages, tech-threading-openmp-affinity-numa]
---

# CPU roofline

Attainable performance = `min(peak_FLOPs, arithmetic_intensity × bandwidth)`, where intensity = FLOPs per byte moved from the memory level that limits you. The **ridge point** `peak / bandwidth` is the intensity needed to become compute-bound.

```bash
python3 scripts/cpu_info.py "Ryzen 9 7950X" "Apple M4 Pro" "AWS Graviton4"     # peak, ridge, per-core bandwidth from the table
python3 scripts/cpu_info.py --arch sve --model-gb 4.5                          # + bandwidth-bound decode ceiling
```

## Ridge points (computed from `data/cpu-specs.csv`; P-cores at boost clock, spec DRAM bandwidth)

| CPU | FP32 peak | DRAM bandwidth | Ridge (FLOP/byte) | GB/s per core |
|---|---|---|---|---|
| Ryzen 9 5950X (Zen 3) | 2.5 TFLOPS | 51 GB/s | 49 | 3.2 |
| Ryzen 9 7950X (Zen 4) | 2.9 | 83 | 35 | 5.2 |
| Ryzen 9 9950X (Zen 5) | 5.8 | 90 | 65 | 5.6 |
| Core i9-14900K | 1.5 | 90 | 17 | 11.2 |
| Core Ultra 9 285K | 1.5 | 102 | 14 | 12.8 |
| Xeon Platinum 8480+ | 13.6 | 307 | 44 | 5.5 |
| EPYC 9654 | 11.4 | 461 | 25 | 4.8 |
| Apple M1 | 0.41 | 68 | 6.0 | 17 |
| Apple M4 Pro | 1.44 | 273 | 5.3 | 27 |
| Apple M4 Max | 1.73 | 546 | 3.2 | 46 |
| AWS Graviton3 / 4 | 5.3 / 8.6 | 307 / 538 | 17 / 16 | 4.8 / 5.6 |
| Snapdragon X Elite | 1.5 | 135 | 11 | 11 |
| Raspberry Pi 5 | 0.15 | 17 | 9 | 4.3 |

Peaks assume full FMA throughput at the stated boost clock on P-cores only; all-core AVX clocks are lower (pass `--ghz <measured>`), matrix units (AMX/SME/i8mm) are not included. Spec bandwidth is a ceiling: STREAM-like kernels reach ~60–90% of it. Basis marks (web / mixed / knowledge) are in the CSV.

**Reading the table:** a kernel needs ≥ 15–65 FLOP/byte *from DRAM* to be compute-bound on x86/Graviton, but only ≥ 3–6 on Apple Max/Pro chips — bandwidth-rich designs reach their FLOP peak with far less blocking. Server chips deliver only ~5 GB/s per core: 8 cores of a 96-core part already saturate the pipe for streaming code, so scaling stops early — [[tech-threading-openmp-affinity-numa]].

## Intensity of typical kernels (fp32)

| Kernel | FLOP/byte | Bound |
|---|---|---|
| vector add / copy / triad (`a=b+s*c`: 2 FLOP / 12 B) | 0.08–0.17 | memory |
| dot, axpy, GEMV (2 FLOP per 4 B of matrix) | 0.17–0.5 | memory |
| softmax / layernorm row (a few passes) | < 1 | memory (L1/L2 if the row is resident) |
| GEMM with tile `MR×NR` kept in registers: `2·MR·NR / (4·(MR+NR))` per k step | 6×16: 2.2; 14×32: 4.9 (L1 → registers) | compute **only** if blocking keeps operands in L1/L2 — [[tech-gemm-microkernel-and-blocking]] |
| large blocked GEMM, intensity from L3/DRAM ≈ block size/2 | 50–500 | compute |
| int8 GEMV (2 FLOP-equivalent per byte) | 2 | memory |

## Budgeting procedure

1. **Count bytes and FLOPs** of the algorithm (not the implementation): bytes that must cross each cache boundary at minimum.
2. Compute `t_mem = bytes / B_measured` and `t_comp = FLOPs / P_measured`; the larger is the floor. Use **measured** B (STREAM triad; here 13–17 GB/s one thread, 26–34 GB/s two threads on a small VM) and measured P (a hot GEMM micro-kernel; here 75–200 GFLOP/s per core), not the spec numbers.
3. Compare your kernel's time with the floor. Within 80% → done. Far above the floor → find the bottleneck with counters — [[tech-profiling-perf-vtune-uprof]].
4. Levels matter: replace "DRAM bandwidth" with L2/L3 bandwidth when the data fit — a kernel streaming a 1 MB buffer from L2 sees 10x the bandwidth of DRAM — [[hw-cpu-memory-hierarchy]].
5. **Single-thread bandwidth is concurrency-limited**: required in-flight requests = latency × bandwidth (90 ns × 40 GB/s = 3.6 KB ≈ 56 lines), more than one core's line-fill buffers allow; so one core reaches a fraction of the socket's bandwidth (x86 servers) while Apple cores reach far more. Therefore bandwidth-bound code needs several threads **spread across memory controllers/CCDs/NUMA nodes**, not one fast thread.
6. Software levers when memory-bound: NT stores, huge pages, prefetch for irregular access, smaller types (bf16/int8), fusion of passes — [[tech-prefetch-nontemporal-and-huge-pages]], [[tech-softmax-exp-elementwise-fusion]].
