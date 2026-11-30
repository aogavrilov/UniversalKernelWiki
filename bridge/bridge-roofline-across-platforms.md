---
id: bridge-roofline-across-platforms
type: bridge
title: One roofline across CPUs, small GPUs and datacenter GPUs — ridge points, like-for-like peaks, crossover batch size
platforms: [hopper-blackwell, small-nvidia, cpu]
tags: [roofline, ridge-point, arithmetic-intensity, memory-bound, compute-bound, peak-flops, bandwidth, specs]
confidence: medium
evidence_basis: synthesis+computed
see_also: [bridge-llm-decode-bandwidth-ceiling, bridge-evidence-and-confidence]
---

# One roofline across all three platforms

`attainable FLOP/s = min(peak_compute, bandwidth × arithmetic_intensity)`; the **ridge point** `peak / bandwidth` (FLOP per byte) is the threshold intensity above which a kernel can become compute-bound. The formula is the same on a Raspberry Pi and a B200; what differs is *which peak* and *which bandwidth* go into it. Per-platform detail: [[small-nvidia:pat-roofline-and-bandwidth-budget]], [[cpu:pat-roofline-and-bandwidth-budget-cpu]], [[hopper-blackwell:pattern-memory-bound]], [[hopper-blackwell:pattern-compute-bound]].

```bash
python3 scripts/kw.py compare "V100 SXM2" T4 "RTX 4090" "H100 SXM5" B200 "EPYC 9654" "Ryzen 9 7950X" "M4 Max" --model-gb 4.5
```

## Values computed from the three spec tables (spec bandwidth; boost clocks)

| Target | Platform | Mem BW GB/s | FP32 peak TFLOPS | FP32 ridge FLOP/B | Dense FP16 tensor TFLOPS | Tensor ridge FLOP/B | Row basis |
|---|---|---|---|---|---|---|---|
| Tesla V100 SXM2 | small | 900 | 15.7 | 17 | 125 (wiki page) | ~139 | web |
| Tesla T4 | small | 320 | 8.1 | 25 | 65 (wiki page) | ~203 | web |
| RTX 4090 | small | 1008 | 82.6 | 82 | not tabulated | – | mixed |
| RTX 5090 | small | 1792 | 104.8 | 58 | not tabulated | – | web |
| H100 SXM5 80GB | hopper-blackwell | 3350 | 67 (NVIDIA-published; boost clock not in the table) | ~20 | 989.5 | 295 | web |
| H200 SXM 141GB | hopper-blackwell | 4800 | – | – | 989.5 | 206 | web |
| B200 (HGX, per GPU) | hopper-blackwell | 7700 | – | – | 2250 | 292 | mixed (SM count from a third party) |
| EPYC 9654 (96 cores) | cpu | 461 | 11.4 | 25 | AMX / SME not tabulated | – | knowledge |
| Xeon Platinum 8480+ | cpu | 307 | 13.6 | 44 | AMX not tabulated | – | knowledge |
| Ryzen 9 7950X | cpu | 83 | 2.9 | 35 | – | – | mixed |
| Apple M4 Max (16-core bin) | cpu | 546 | 1.7 | 3 | SME not tabulated | – | web |

Basis of each column: the datacenter tensor numbers are NVIDIA's published *sparse* figures divided by 2 (`data/dc-gpu-specs-sources.md`; empty cells are values NVIDIA does not publish, and cells filled from other sources are flagged by the row's `basis`); the small-GPU and CPU rows come from their own tables whose `basis` column (repeated in the last column above) says whether a value was fetched from a page (`web`), partly recalled (`mixed`) or recalled only (`knowledge`). V100 and T4 tensor figures are from the small-GPU roofline page, not from a table row.

## Rules that make the numbers comparable

1. **Compare like with like.** "FP32 peak" is CUDA-core / SIMD-FMA math on every platform; it excludes tensor cores, AMX, SME and i8mm. A GEMM that uses the matrix unit has a much higher peak and ridge than the FP32 one (about 8× for V100 and T4 in the table: 139 vs 17 and 203 vs 25 FLOP/B), so putting a CPU FP32 ridge next to a GPU tensor ridge says nothing.
2. **Clock is a parameter.** Peaks assume boost clocks; laptops, passively cooled T4s and AVX-heavy all-core loads run lower. Recompute with a measured clock: `kw.py info "RTX 4090" --mhz 2200` (GPU, SM clock) or `kw.py info "EPYC 9654" --ghz 3.0` (CPU, all-core clock) — [[small-nvidia:tech-benchmarking-methodology]], [[cpu:tech-benchmarking-methodology-cpu]].
3. **Bandwidth is a ceiling, not a measurement.** Copy / STREAM-style kernels reach roughly 60–90 % of spec on both CPUs and GPUs. Use a measured number for the final verdict.
4. **The memory level matters.** Ada and consumer Blackwell cards have 24–128 MB of L2 ([[small-nvidia:hw-ada-sm89]], [[small-nvidia:hw-blackwell-consumer-sm120]]); big server CPUs have up to a few hundred MB of L3 (EPYC 9654 384 MB, Xeon 6980P 504 MB; the Xeon Platinum 8480+ has 105 MB) ([[cpu:hw-cpu-memory-hierarchy]]): a working set that fits there sees far more than DRAM bandwidth. Say which level the bytes come from.
5. **One thread is not the socket.** A single x86 core reaches only a fraction of socket bandwidth (line-fill-buffer limits — [[cpu:pat-roofline-and-bandwidth-budget-cpu]], [[cpu:hw-cpu-memory-hierarchy]]), while a GPU needs enough resident warps to cover latency ([[small-nvidia:tech-occupancy-registers-smem]]); both are *concurrency* requirements, and thread placement matters on top — [[cpu:tech-threading-openmp-affinity-numa]].

## Which regime is an operation in?

| Operation (fp16/bf16 data unless stated) | Intensity FLOP/B | Regime on every platform in the table |
|---|---|---|
| elementwise, copy, triad | 0.08–0.5 | memory-bound |
| softmax / layernorm row | ~1–3 | memory-bound (a row resident in L1 / shared memory is limited by that level instead) |
| GEMV, batch-1 decode, attention decode | ~1 for fp16, 2 for int8, about 4 for int4 weights | memory-bound on every platform in the table except M4 Max FP32 (ridge 3.2 against ~4 FLOP/B for int4) — [[bridge-llm-decode-bandwidth-ceiling]] |
| GEMM, large M = N = K | hundreds to ~1300 | compute-bound — if it uses the matrix unit |

**Crossover batch.** For weights streamed once per step, the number of rows (tokens) M at which a weight-streaming GEMM turns compute-bound is about `ridge × bytes_per_weight / 2` — the same formula in [[small-nvidia:pat-roofline-and-bandwidth-budget]] and [[cpu:pat-decode-gemv-memory-bound-cpu]]. Computed from the table above (a rough guide; real crossovers depend on tiles, scale loads and clocks):

| Target / weights | Ridge used | M ≈ |
|---|---|---|
| H100 SXM5, fp16 weights, dense fp16 tensor | 295 | ~295 |
| B200, fp16 weights, dense fp16 tensor | 292 | ~290 |
| Ryzen 9 7950X, int4 weights (0.5 B), fp32 SIMD | 35 | ~9 |
| Apple M4 Max, int4 weights, fp32 NEON | 3 | ~1 |

## What to do with the verdict

- **Memory-bound:** only reducing bytes helps — fusion, narrower types, wider loads; extra instruction-level tuning will not. GPU: [[small-nvidia:tech-coalescing-vectorized-loads]], [[hopper-blackwell:technique-vectorized-loads]]. CPU: [[cpu:tech-prefetch-nontemporal-and-huge-pages]], [[cpu:tech-softmax-exp-elementwise-fusion]].
- **Compute-bound and below peak:** check that the matrix unit is used and fed — GPU: [[small-nvidia:ts-low-tensor-core-utilization]], [[hopper-blackwell:pattern-compute-bound]]; CPU: [[cpu:ts-slower-than-blas-library]], [[cpu:tech-gemm-microkernel-and-blocking]].
