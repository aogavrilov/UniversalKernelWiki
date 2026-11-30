---
id: pat-decode-gemv-memory-bound
type: pattern
title: LLM decode as a bandwidth-bound GEMV — ceilings and kernel shape for V100 / T4 / 3080 Laptop
architecture: [all]
tags: [gemv, llm-inference, memory-bound, quantization, roofline, coalescing]
confidence: medium
evidence_basis: knowledge
see_also: [pat-roofline-and-bandwidth-budget, tech-int8-int4-quantization-turing, tech-attention-on-legacy-gpus]
---

# Decode ceilings

For batch-1 decode, every weight is read once per token: `tokens/s ≤ bandwidth / weight_bytes` (plus KV-cache bytes). Real kernels reach roughly 50–80% of this bound.

| Model (7B params) | Weight bytes | V100 ~900 GB/s | T4 ~320 GB/s | 3080L 384–448 GB/s |
|---|---|---|---|---|
| FP16 (~14 GB) | 14 GB | ≤ ~64 tok/s | ≤ ~23 tok/s (tight in 16 GB) | ≤ ~27–32 tok/s (16 GB card only) |
| INT8 (~7 GB) | 7 GB | ≤ ~128 | ≤ ~46 | ≤ ~55–64 |
| INT4 (~4 GB incl. scales) | 4 GB | ≤ ~225 | ≤ ~80 | ≤ ~96–112 |

These are theoretical upper bounds from spec bandwidth, computed with the formula above; measured copy bandwidth is lower — substitute your measured number.

8 GB 3080 laptops cannot hold FP16/INT8 7B models plus KV cache; INT4 (or smaller models) is required.

## Kernel shape

```cpp
// y[N] = W[N,K] (FP16, row-major) * x[K]; one warp per output row, 128-bit loads
__global__ void gemv_f16(const half* __restrict__ W, const half* __restrict__ x, half* __restrict__ y, int N, int K) {
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= N) return;
  const uint4* w = reinterpret_cast<const uint4*>(W + (size_t)row * K);
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  float acc = 0.f;
  for (int i = lane; i < K / 8; i += 32) {
    uint4 a = w[i], b = xv[i];
    const half2* ha = reinterpret_cast<const half2*>(&a);
    const half2* hb = reinterpret_cast<const half2*>(&b);
    #pragma unroll
    for (int j = 0; j < 4; ++j) { float2 f = __half22float2(__hmul2(ha[j], hb[j])); acc += f.x + f.y; }
  }
  acc = warp_sum(acc);                                   // see tech-warp-shuffle-reductions
  if (lane == 0) y[row] = __float2half(acc);
}
```

- `x` is small and shared by all rows: cache it in shared memory/L1.
- For batch ≥ ~8–16 the kernel becomes compute-visible; switch to tensor-core GEMM with a small `N` tile (e.g. 16–32).
- Quantized weights: dequantize in registers per [[tech-int8-int4-quantization-turing]]; keep scales group-aligned (128 elements).
- KV-cache reads grow with context length: at long context the attention part may dominate — [[tech-attention-on-legacy-gpus]].
- Fuse RMSNorm/residual into neighboring kernels to cut launches; use CUDA Graphs for per-token launch overhead (important on laptops/WSL2 where launch latency is higher).

## More GPUs: 7B-parameter ceilings (spec bandwidth; INT4 ≈ 4 GB, FP16 ≈ 14 GB; upper bounds)

| GPU | VRAM | BW | INT4 ceiling | FP16 ceiling |
|---|---|---|---|---|
| Tesla P100 SXM2 16GB | 16 GB | 732 GB/s | ≤ ~183 tok/s | ≤ ~52 tok/s |
| GTX 1080 Ti | 11 GB | 484 GB/s | ≤ ~121 tok/s | does not fit |
| RTX 3060 12GB | 12 GB | 360 GB/s | ≤ ~90 tok/s | does not fit |
| RTX 4060 Ti | 16 GB | 288 GB/s | ≤ ~72 tok/s | ≤ ~21 tok/s |
| L4 | 24 GB | 300 GB/s | ≤ ~75 tok/s | ≤ ~21 tok/s |
| RTX A6000 | 48 GB | 768 GB/s | ≤ ~192 tok/s | ≤ ~55 tok/s |
| RTX 3090 | 24 GB | 936 GB/s | ≤ ~234 tok/s | ≤ ~67 tok/s |
| RTX 4090 | 24 GB | 1008 GB/s | ≤ ~252 tok/s | ≤ ~72 tok/s |
| RTX 5090 | 32 GB | 1792 GB/s | ≤ ~448 tok/s | ≤ ~128 tok/s |

Ceiling = bandwidth / weight bytes; real kernels reach roughly 50–80%. KV cache, activations and CUDA context also need VRAM (so 16 GB cards are tight for FP16 7B). On Ada/SM120 small working sets may exceed spec DRAM bandwidth because of L2 — [[hw-ada-sm89]].
