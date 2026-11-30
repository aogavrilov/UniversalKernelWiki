---
id: bridge-llm-decode-bandwidth-ceiling
type: bridge
title: LLM decode ceiling — tokens/s = bandwidth / bytes read, on a CPU, a 24 GB card and an HBM GPU
platforms: [hopper-blackwell, small-nvidia, cpu]
tags: [llm-inference, decode, gemv, memory-bound, bandwidth, quantization, kv-cache, roofline, batch]
confidence: medium
evidence_basis: synthesis+computed
see_also: [bridge-roofline-across-platforms, bridge-quantization-ladders]
---

# Decode is a bandwidth problem on every platform

At batch 1 each generated token reads every weight once and does ~2 FLOP per weight. Intensity is 1 FLOP/B for fp16 weights, 2 for int8, about 4 for int4 — at or below every ridge point in [[bridge-roofline-across-platforms]] except the M4 Max FP32 ridge (3.2), which int4 just exceeds. Therefore

```
tokens/s  <=  B_achievable / (weight_bytes + kv_cache_bytes_read_per_token)
```

and real systems reach roughly 50–80 % of the 100 % figure (the per-platform pages quote 50–80 % on GPUs and 60–80 % on CPUs). Nothing below was measured on a model: these are upper bounds computed from spec bandwidth, banded at 60–80 % for CPUs and 50–80 % for GPUs. Per-platform detail: [[small-nvidia:pat-decode-gemv-memory-bound]], [[cpu:pat-decode-gemv-memory-bound-cpu]], [[hopper-blackwell:pattern-memory-bound]].

```bash
python3 scripts/kw.py compare "V100 SXM2" "RTX 4090" "RTX 5090" "H100 SXM5" "H200 SXM" B200 "EPYC 9654" "Ryzen 9 7950X" "M4 Max" Graviton4 --model-gb 4.5
python3 scripts/kw.py info "H100 SXM5" --model-gb 4.5       # per-device block with a decode-ceiling line (checks that the weights fit)
```

## Ceiling for a 7B-parameter model at 4-bit (4.0–4.5 GB incl. scales; the table uses 4.5 GB), 100 % of spec bandwidth

| Target | Platform | Spec BW GB/s | Ceiling tok/s | Band (CPU 60–80 %, GPU 50–80 %) |
|---|---|---|---|---|
| Ryzen 9 7950X (dual-channel DDR5) | cpu | 83 | 18 | 11–15 |
| EPYC 9654 (12 channels) | cpu | 461 | 102 | 61–82 |
| Apple M4 Max (16-core CPU bin) | cpu | 546 | 121 | 73–97 |
| AWS Graviton4 | cpu | 538 | 119 | 72–96 |
| Tesla V100 SXM2 | small-nvidia | 900 | 200 | 100–160 |
| RTX 4090 | small-nvidia | 1008 | 224 | 112–179 |
| RTX 5090 | small-nvidia | 1792 | 398 | 199–319 |
| H100 SXM5 80GB | hopper-blackwell | 3350 | 744 | 372–596 |
| H200 SXM 141GB | hopper-blackwell | 4800 | 1067 | 533–853 |
| B200 (HGX, per GPU) | hopper-blackwell | 7700 | 1711 | 856–1369 |

Spec-table basis of the rows (see [[bridge-evidence-and-confidence]]): `knowledge` EPYC 9654; `mixed` Ryzen 9 7950X, Graviton4, RTX 4090, B200; `web` M4 Max, V100, RTX 5090, H100, H200.

Memory capacity is a separate gate: 7B at fp16 (≈14 GB) does not fit an 8–12 GB card, and a 16 GB card is tight once the KV cache and the CUDA context are counted — [[small-nvidia:pat-decode-gemv-memory-bound]]. CPUs are limited by system RAM instead, but their spec bandwidth is shared by every thread and every neighbour on a cloud host.

## Levers, in the order they pay (the same ladder everywhere)

1. **Fewer bytes per weight.** fp16 → int8 → int4 / fp8 / fp4 with grouped scales: halving the bytes doubles the ceiling — [[bridge-quantization-ladders]].
2. **Touch every memory channel.** CPU: thread placement, first-touch and NUMA / CCD interleave decide whether you see well under half or 60–90 % of the pins (the CPU pages quote 30–60 % symptoms for misplaced memory and 60–90 % for STREAM-like kernels) — [[cpu:tech-threading-openmp-affinity-numa]], [[cpu:ts-numa-and-ccd-misplacement]]. GPU: coalesced 128-bit loads with enough warps in flight — [[small-nvidia:tech-coalescing-vectorized-loads]], [[hopper-blackwell:technique-vectorized-loads]].
3. **Shrink the other bytes.** KV-cache traffic per token is `2 · layers · kv_heads · head_dim · context · bytes`; at long context it rivals the weights. Grouped-query models, int8 / fp8 KV and a layout that is contiguous per head help on both sides. Attention kernels: [[small-nvidia:tech-attention-on-legacy-gpus]] (which kernels run where on Volta / Turing / Ampere), [[hopper-blackwell:kernel-flashmla]] (MLA decode and prefill on SM90 / SM100).
4. **Cut per-token overheads.** GPU: fuse RMSNorm / residual, use CUDA Graphs for launch latency (worse on laptops and WSL2) — [[small-nvidia:ts-wsl2-windows-cuda-gotchas]]. CPU: avoid thread oversubscription and spin-waiting — [[cpu:ts-thread-oversubscription]].
5. **Raise intensity: batch or speculate.** M tokens per weight read moves the kernel toward the ridge; the crossover M is in [[bridge-roofline-across-platforms]]. GPU kernels then become tensor-core GEMMs with a small N tile; CPU kernels switch to int8 dot-product or matrix-unit paths — [[cpu:tech-int8-vnni-dotprod-quantization]], [[cpu:tech-amx-tiles]].
6. **Prefill is the opposite regime** (large M, compute-bound): use the matrix unit and libraries rather than the decode kernel.

## One trap specific to low-bit weights

At 4 bits the *arithmetic* can become the limit before bandwidth does if dequantization runs in fp32 inside the inner loop: 7B parameters × 2 FLOP × 60 tok/s ≈ 0.84 TFLOP/s is already 60 % of an M4 Pro's NEON fp32 peak ([[cpu:pat-decode-gemv-memory-bound-cpu]]). Keep the dot product in the narrow integer or tensor-core format and dequantize in the epilogue. For a hardware-specific NVFP4 GEMV on Blackwell see [[hopper-blackwell:kernel-nvfp4-gemv]] (source-reported contest kernels; stages changed several things at once, so no universal order is implied).
