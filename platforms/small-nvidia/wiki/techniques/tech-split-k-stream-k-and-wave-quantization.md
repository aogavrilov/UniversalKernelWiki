---
id: tech-split-k-stream-k-and-wave-quantization
type: technique
title: Wave quantization, split-K and stream-K for 80 / 40 / 48 SM GPUs
architecture: [all]
tags: [wave-quantization, split-k, gemm, occupancy]
confidence: high
evidence_basis: knowledge
see_also: [pat-gemm-tile-configs-by-arch, tech-occupancy-registers-smem]
---

# Wave quantization

A GEMM with `T = ceil(M/BM) * ceil(N/BN)` output tiles runs in `waves = ceil(T / (SMs * blocks_per_SM))`. The last wave may be mostly empty.

Concurrent blocks (1 block/SM): V100 = 80, T4 = 40, 3080L = 48. With 2 blocks/SM: 160 / 80 / 96.

Efficiency of the last wave: `T / (waves * slots)`.

```python
import math
def wave_eff(M, N, BM, BN, sms, bps=1):
    T = math.ceil(M/BM) * math.ceil(N/BN); slots = sms * bps
    w = math.ceil(T / slots); return T, w, T / (w * slots)

for name, sms in [("V100", 80), ("T4", 40), ("3080L", 48)]:
    print(name, wave_eff(2048, 2048, 128, 128, sms))
# V100: 256 tiles, 4 waves, 80% ; T4: 256 tiles, 7 waves, 91% ; 3080L: 256 tiles, 6 waves, 89%
```

## Remedies

1. **Change the tile** (64x128 doubles tile count) so `T` is closer to a multiple of the slot count.
2. **Split-K**: partition K across `s` blocks per output tile and reduce (atomics in FP32, or a second reduction kernel). Helps when `M*N` is small and K is large (skinny GEMMs, small-batch inference). Cost: extra workspace and reduction traffic; avoid FP16 atomics for accuracy.
3. **Stream-K** (CUTLASS 2.x/3.x): assign each persistent block an equal share of the total MAC-iteration space; best for awkward sizes. Present in CUTLASS 3.x schedulers (verify per version).
4. **Persistent kernel** with a tile scheduler: launch `SMs * blocks_per_SM` blocks, loop over tiles.

## When it matters

Small/medium GEMMs (hidden size ≤ 2048, batch ≤ 512) on T4 and 3080L where `T < 4 * slots`; large GEMMs amortize the tail.

Rasterize block order (e.g. swizzle blockIdx in groups of 8) to improve L2 reuse — particularly valuable on the 4 MB L2 of T4 and 3080L — [[hw-memory-hierarchy-legacy]].

## SM counts for other GPUs

Look up any card with `python3 scripts/gpu_info.py <name>` ([[hw-gpu-spec-lookup]]). Examples: P100 56, GTX 1080 Ti 28, P40 30, RTX 2080 Ti 68, A10 72, RTX 3090 82, A6000/A40 84, RTX 4090 128, L40S/RTX 6000 Ada 142, RTX 5090 170, RTX 5060 30. Odd SM counts (e.g. 46, 58, 66, 70) interact badly with power-of-two tile grids — try tiles whose count is close to a multiple of `SMs * blocks_per_SM`.
