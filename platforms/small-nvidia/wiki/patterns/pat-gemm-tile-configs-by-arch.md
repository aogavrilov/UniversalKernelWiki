---
id: pat-gemm-tile-configs-by-arch
type: pattern
title: Starting GEMM tile configurations for V100, T4 and RTX 3080 Laptop (FP16 in, FP32 acc)
architecture: [all]
tags: [gemm, tensor-core, shared-memory, pipelining, occupancy, cutlass]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [tech-async-pipelining-without-cp-async, tech-cp-async-sm86, tech-split-k-stream-k-and-wave-quantization, tech-cutlass-cute-on-legacy]
---

# Starting configurations (autotune from here)

These are **starting points derived from shared-memory/register budgets and common CUTLASS defaults**, not measured optima. Always autotune on the actual device and compare with cuBLAS.

Stage bytes (FP16) = `(BM*BK + BK*BN) * 2`.

| GPU | Threadblock BMxBNxBK | Warp tile | Warps | Stages | Smem | Notes |
|---|---|---|---|---|---|---|
| V100 (SM70) | 128x128x32 | 64x64x32 | 4 | 2 | 32 KB | 2–3 blocks/SM possible; mma `m8n8k4` |
| V100 (SM70) | 256x128x32 | 64x64x32 | 8 | 2 | 48 KB | needs opt-in >48 KB only if padded |
| T4 (SM75) | 128x256x32 | 64x64x32 | 8 | 2 | 48 KB | 1 block/SM (64 KB limit); `m16n8k8` + `ldmatrix` |
| T4 (SM75) | 128x128x32 | 64x64x32 | 4 | 2 | 32 KB | 2 blocks/SM; preferred for small/medium problems |
| T4 (SM75) | 64x128x32 | 32x64x32 | 4 | 2 | 24 KB | for M ≤ 512 or low tile counts |
| 3080L (SM86) | 128x128x32 | 64x64x32 | 4 | 3 | 48 KB | 2 blocks/SM; `cp.async` + `m16n8k16` |
| 3080L (SM86) | 128x256x32 | 64x64x32 | 8 | 4 | 96 KB | 1 block/SM; near 99 KB limit |
| 3080L (SM86) | 128x128x64 | 64x64x64 | 4 | 3 | 96 KB | fewer barriers per MAC; 1 block/SM |
| 3080L (SM86) | 64x128x32 | 32x64x32 | 4 | 4 | 48 KB | small-M and decode batches |

Increase accumulator tile per warp (64x64) until registers hit ~200 without spills; then reduce.

## Selection heuristic

```python
def pick(M, N, K, sms, tile_options):
    best = None
    for (BM, BN, bps) in tile_options:                 # bps = blocks/SM for that config
        T = -(-M//BM) * -(-N//BN)
        w = -(-T // (sms * bps)); eff = T / (w * sms * bps)
        score = eff * (BM * BN) ** 0.25                # prefer larger tiles when waves are balanced
        best = max(best, (score, BM, BN)) if best else (score, BM, BN)
    return best
```

Add split-K when `T < sms` and K ≥ 4096 — [[tech-split-k-stream-k-and-wave-quantization]].

## Per-arch mainloop

- SM70/SM75: register-staged double buffering, 1 barrier per k-tile — [[tech-async-pipelining-without-cp-async]].
- SM86: 3-stage `cp.async` — [[tech-cp-async-sm86]].
- Use CUTLASS templates to avoid hand-writing fragment layouts — [[tech-cutlass-cute-on-legacy]].

## Epilogue

Fuse bias, activation and residual into the epilogue (keep accumulators in registers, convert to FP16 on store, 128-bit stores via a shared-memory transpose when the C layout needs it).

## Other architectures (starting points; derived from shared-memory/register budgets — autotune)

| GPU | Threadblock BMxBNxBK | Warp tile | Stages | Smem | Notes |
|---|---|---|---|---|---|
| P100 / GTX 10xx FP32 (SIMT) | 128x128x8 | 8x8 per thread, 256 threads | 2 (register double buffer) | 8 KB | CUDA cores; see [[tech-cuda-core-paths-no-tensor-cores]] |
| A100 / A30 (SM80) | 128x256x64 | 64x64x64 | 3–4 | 96–128 KB | 163 KB available; reference for CUTLASS defaults |
| RTX 4090 / L40S / 6000 Ada (SM89) | 128x128x32 | 64x64x32 | 3 | 48 KB | same 99 KB limit as SM86; large L2 favors rasterized block order; FP8: BK=64 or 128 |
| RTX 4060–4080 (SM89) | 128x128x32 or 64x128x32 | 64x64x32 | 3 | 24–48 KB | 24–76 SMs: check waves |
| RTX 5090 / RTX 5080 (SM120) | 128x128x32 (FP16) | 64x64x32 | 3 | 48 KB | 99 KB limit; use CUTLASS SM120 collectives for FP8/FP4 — [[hw-blackwell-consumer-sm120]] |
| A6000 / A40 / RTX 3090 (SM86) | 128x128x32 | 64x64x32 | 3 | 48 KB | 82–84 SMs; as 3080 Laptop but more waves |
| RTX 2060–2080 Ti (SM75) | 128x128x32 | 64x64x32 | 2 | 32 KB | as T4; 30–68 SMs |
