---
id: pat-roofline-and-bandwidth-budget
type: pattern
title: Roofline numbers and bandwidth budgets for V100 / T4 / RTX 3080 Laptop
architecture: [all]
tags: [roofline, memory-bound, compute-bound, benchmarking, hbm2, gddr6]
confidence: medium
evidence_basis: knowledge
see_also: [hw-memory-hierarchy-legacy, tech-benchmarking-methodology, pat-decode-gemv-memory-bound]
---

# Roofline

`attainable FLOP/s = min(peak_compute, bandwidth x arithmetic_intensity)`; the ridge point is `peak / bandwidth`.

| GPU | Peak FP32 | Peak tensor FP16 (FP32 acc) | DRAM BW (spec) | Ridge FP32 | Ridge tensor |
|---|---|---|---|---|---|
| V100 SXM2 | 15.7 TFLOPS | 125 TFLOPS | 900 GB/s | ~17 FLOP/B | ~139 FLOP/B |
| T4 | 8.1 TFLOPS (boost) | 65 TFLOPS | 320 GB/s | ~25 | ~203 |
| 3080L @ 1.5 GHz | ~18 TFLOPS | ~37 TFLOPS (est.) | 448 GB/s (384 on some) | ~41 | ~82 |

Spec peaks assume boost clocks; T4 and laptop parts usually run below them — **recompute with measured clocks** (`peak = lanes x 2 x f`) and **measured bandwidth** (copy kernel).

## Arithmetic intensity of common ops (FP16 tensors)

| Op | FLOP/B (approx.) | Regime |
|---|---|---|
| Elementwise add / activation | 0.25–0.5 | memory-bound everywhere |
| Softmax / LayerNorm | 1–3 | memory-bound |
| GEMV (batch 1) | ~1 | memory-bound |
| GEMM M=N=K=4096 | ~1300 | compute-bound |
| GEMM with M=16 (small batch), N=K=4096 | ~16 | memory-bound until batch ≳ ridge |
| Attention prefill (long seq, fused) | high | compute-bound |
| Attention decode | ~1 | memory-bound (KV cache) |

Rule: batch size at which a weight-streaming GEMM turns compute-bound ≈ ridge point x bytes/element / 2. For FP16 weights on T4 (tensor ridge ~200) that is ~100+ rows; on V100 ~70; on 3080L ~40–80.

```python
def roofline(flops, bytes_, peak_flops, bw):
    t_compute = flops / peak_flops; t_mem = bytes_ / bw
    return max(t_compute, t_mem), ("compute" if t_compute > t_mem else "memory")
```

## Using it

1. Compute FLOPs and minimum bytes for the op.
2. Look up measured peaks on the target GPU.
3. If time ≈ memory bound, only reduce bytes (fusion, quantization, vector loads); extra tensor-core tuning will not help — [[tech-coalescing-vectorized-loads]].
4. If compute-bound, check tensor-pipe utilization and clocks — [[ts-low-tensor-core-utilization]], [[ts-t4-clock-throttling]].

## More GPUs (FP32 peak at reference boost; spec bandwidth)

| GPU | FP32 peak | DRAM BW | FP32 ridge | L2 |
|---|---|---|---|---|
| Tesla P100 SXM2 16GB | 10.6 TFLOPS | 732 GB/s | ~14 FLOP/B | 4 MB |
| GTX 1080 Ti | 11.3 TFLOPS | 484 GB/s | ~23 FLOP/B | 2.75 MB |
| Tesla P40 | 11.8 TFLOPS | 345.6 GB/s | ~34 FLOP/B | 3 MB |
| RTX 3090 | 35.6 TFLOPS | 936 GB/s | ~38 FLOP/B | 6 MB |
| RTX A6000 | 38.7 TFLOPS | 768 GB/s | ~50 FLOP/B | 6 MB |
| L4 | 30.3 TFLOPS | 300 GB/s | ~101 FLOP/B | 48 MB |
| RTX 4090 | 82.6 TFLOPS | 1008 GB/s | ~82 FLOP/B | 72 MB |
| RTX 5090 | 104.8 TFLOPS | 1792 GB/s | ~58 FLOP/B | 96 MB |

On Ada and SM120 (L2 of 24–96 MB) the DRAM bandwidth in the table is not the ceiling for working sets that fit in L2 — see [[hw-ada-sm89]]. Pascal GTX 10xx FP16 runs at 1/64 rate; use INT8 (dp4a) or FP32 — [[hw-pascal-sm60-sm61]].

Generate any other row with `python3 scripts/gpu_info.py <name>` — [[hw-gpu-spec-lookup]].
