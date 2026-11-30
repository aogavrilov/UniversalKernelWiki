---
id: hw-gpu-spec-lookup
type: hardware
title: GPU spec table and gpu_info.py — how to look up SMs, bandwidth, FP32 peak and ridge point
architecture: [all]
tags: [gpu-specs, roofline, feature-matrix, laptop]
confidence: medium
evidence_basis: web-checked
see_also: [hw-arch-comparison, pat-roofline-and-bandwidth-budget, tech-split-k-stream-k-and-wave-quantization]
---

# `data/gpu-specs.csv` and `scripts/gpu_info.py`

About 80 GPUs from Pascal to consumer Blackwell: Tesla P100/P40/P4, V100, T4, GTX 10/16, RTX 20/30/40/50, RTX A-series, A2/A10/A30/A40, L4/L40/L40S, RTX 6000 Ada, RTX PRO 6000 Blackwell, A100 (reference) and several laptop parts.

```
python3 scripts/gpu_info.py a6000                     # one card, full details
python3 scripts/gpu_info.py 4090 3090 p100 --compact  # several cards, one line each
python3 scripts/gpu_info.py --arch ada --class gaming # filter by architecture family or class
python3 scripts/gpu_info.py "3080 laptop" --mhz 1400  # laptop: pass your measured SM clock
```

Output: SMs, CUDA cores, tensor cores (and an explicit **NONE** for Pascal/GTX 16xx), memory, bandwidth, L2, power, FP32 peak (= cores x 2 x clock) and the FP32 ridge point (FLOP/B).

## Data quality (column `basis`)

- `web` — SM count, cores and bandwidth read from fetched pages (Wikipedia GeForce/Tesla tables, NVIDIA's Pascal/Ada tuning guides, Notebookcheck).
- `mixed` — SMs/cores from the web, bandwidth/capacity/L2/TDP partly from background knowledge, or vice versa.
- `knowledge` — background knowledge only (lowest confidence).
- Core counts are checked against the per-SM lane count of each architecture (64 or 128), so SM/core mismatches would be caught; bandwidth, L2, power and reference boost clocks are **not** independently verified for every row. Use `nvidia-smi -q` / `deviceQuery` for the actual board.
- Known inconsistency: L4's datasheet lists 240 tensor cores while 7424 cores implies 58 SMs.

## What it deliberately omits

Tensor-core peaks: they depend on the accumulate mode, GeForce-vs-professional rate limits, sparsity and clocks — measure a large cuBLAS GEMM instead and record it in your notes. Laptop FP32 peaks need the measured clock — [[ts-laptop-3080-power-thermal]].

## Using the numbers

1. Compute wave quantization from `sms` — [[tech-split-k-stream-k-and-wave-quantization]].
2. Compute memory-bound ceilings from `bw_gbs` — [[pat-decode-gemv-memory-bound]], [[pat-roofline-and-bandwidth-budget]].
3. Pick the page for the architecture family — [[hw-arch-comparison]].
