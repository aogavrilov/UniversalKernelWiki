---
id: pat-decode-gemv-memory-bound-cpu
type: pattern
title: LLM decode on CPU — tokens/s is a bandwidth budget (weights + KV cache), not a FLOPs budget
architecture: [all]
tags: [llm-inference, decode, memory-bound, bandwidth, quantization, roofline, numa, llama-cpp, cpu-specs]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [pat-roofline-and-bandwidth-budget-cpu, hw-cpu-spec-lookup, tech-int8-vnni-dotprod-quantization, tech-threading-openmp-affinity-numa, tech-prefetch-nontemporal-and-huge-pages, tech-bf16-fp16-mixed-precision-cpu, hw-apple-silicon, hw-snapdragon-x-and-small-arm]
---

# Decode is GEMV: the bandwidth budget

Generating one token at batch 1 multiplies a vector by every weight matrix: each weight byte is read **once** and used for 2 FLOPs per weight. Intensity is therefore 2 FLOP per weight-element, i.e. 1 FLOP/B for fp16, 2 for int8, 4 for int4 — below the ridge of every CPU in [[pat-roofline-and-bandwidth-budget-cpu]] (ridges are 3–65 FLOP/B). So:

```
tokens/s  ≤  B_achievable / (weight_bytes + kv_cache_bytes_read_per_token)
```

```bash
python3 scripts/cpu_info.py "Apple M4 Pro" --model-gb 4.5      # 60.7 tokens/s at 100% of spec bandwidth, real ≈ 36–49 (60–80%)
python3 scripts/cpu_info.py --class server --model-gb 4.5       # compare all servers
```

The tool prints the 100% ceiling and a 60–80% "real" band: sustained bandwidth from threads running a real kernel is rarely above that. It is an upper bound; no tokens/s number in this wiki was measured on a model.

## Worked example (computed, not measured)

7B-parameter model, 4-bit weights ≈ 4.0–4.5 GB; Apple M4 Pro, 273 GB/s: ceiling ≈ 61–68 tokens/s at 100%, ≈ 36–54 realistic. Compute need at that rate: 2 × 7e9 FLOP × 60 tok/s ≈ 0.84 TFLOP/s — 60% of the NEON fp32 peak (1.44 TFLOPS, 10 P-cores). So **at 4-bit the arithmetic starts to matter**: dequantize-to-fp32 inner loops become compute-bound before bandwidth; compute in int8 with `sdot`/`smmla` and keep the dequantization in the epilogue — [[tech-int8-vnni-dotprod-quantization]].

The same model on a dual-channel desktop (Zen 4, 83 GB/s): ceiling ≈ 18 tokens/s at 100% (≈ 11–15 realistic); on a 12-channel server (EPYC 9654, 461 GB/s) ≈ 100+ at 100% if the threads spread across all channels (they usually do not by default — [[ts-numa-and-ccd-misplacement]]).

## Levers, in the order they pay

1. **Fewer bytes per weight:** int8 → int4 → grouped scales; bf16/fp16 only if quality demands — [[tech-bf16-fp16-mixed-precision-cpu]]. Halving bytes doubles the ceiling.
2. **Use all memory controllers:** one thread per CCD/NUMA node is enough to touch every channel only with correct placement: interleave (`numactl --interleave=all`) or allocate weight shards per node and bind threads to them — [[tech-threading-openmp-affinity-numa]].
3. **Right thread count:** bandwidth saturates with a subset of the cores. One x86 server core pulls only a fraction of the socket's bandwidth (concurrency-limited), so you need several threads spread over the memory controllers; Apple cores pull far more each, so a handful saturate a laptop. Threads beyond saturation add contention, and E-cores add stragglers — [[pat-roofline-and-bandwidth-budget-cpu]].
4. **KV cache traffic:** per token the attention reads `2 · layers · kv_heads · head_dim · context · bytes` — at long context it rivals the weights; use grouped-query models, int8/fp8 KV, and a layout contiguous per head.
5. **Page-fault and TLB behavior:** map weights once, pre-fault (`MAP_POPULATE`, or touch in parallel), prefer huge pages for large static weights — [[tech-prefetch-nontemporal-and-huge-pages]].
6. **Batching / speculative decoding** raise intensity (M tokens per weight read): with M ≥ ridge × bytes_per_weight / 2 the GEMM becomes compute-bound; e.g. int4 weights (0.5 B) need only M ≈ 2 on an M4 Pro (ridge 5.3) but M ≈ 16 on a Zen 5 desktop (ridge 65) before the FLOP side matters.
7. **Prefill (prompt processing) is the opposite:** large-M GEMM, compute-bound; use the matrix units (AMX on Sapphire Rapids+, SME on M4/M5, i8mm) and libraries — [[tech-amx-tiles]], [[tech-libraries-and-when-not-to-write-kernels]].

## Platform notes

- **Apple Silicon:** unified memory, 100–546 GB/s depending on chip — the best bandwidth per core among CPUs here; but P-core count limits compute — [[hw-apple-silicon]].
- **Snapdragon X / Raspberry Pi:** 135 GB/s and 17 GB/s; the Pi 5 ceiling for a 4 GB model is ~4 tokens/s — [[hw-snapdragon-x-and-small-arm]].
- **Most cloud x86 vCPUs** are hyperthreads (not AWS C7a/M7a/R7a): 8 vCPUs ≈ 4 cores' worth of bandwidth demand; instance bandwidth is shared with neighbours — [[hw-identify-your-cpu]].
- Laptop sustained numbers drop after minutes (thermals/power limits) — [[ts-cpu-laptop-power-thermal]].
