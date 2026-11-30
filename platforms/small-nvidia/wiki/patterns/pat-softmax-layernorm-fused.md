---
id: pat-softmax-layernorm-fused
type: pattern
title: Fused row softmax and LayerNorm in FP16 with FP32 statistics
architecture: [all]
tags: [softmax, layernorm, reduction, warp-shuffle, fp16, memory-bound]
confidence: high
evidence_basis: knowledge
see_also: [tech-warp-shuffle-reductions, tech-coalescing-vectorized-loads, tech-fp16-bf16-numerics-legacy]
---

# Fused softmax / LayerNorm

Both are bandwidth-bound: read each element once, write once. One block (or warp) per row; keep the row in registers to avoid a second global read.

## Row softmax (row length ≤ ~4096, FP16 in/out)

```cpp
template<int VEC = 8>
__global__ void softmax_rows(const half* __restrict__ x, half* __restrict__ y, int cols) {
  const half* xr = x + (size_t)blockIdx.x * cols;
  half*       yr = y + (size_t)blockIdx.x * cols;
  float m = -INFINITY;
  for (int i = threadIdx.x * VEC; i < cols; i += blockDim.x * VEC)
    for (int j = 0; j < VEC; ++j) m = fmaxf(m, __half2float(xr[i + j]));
  m = block_max(m);                      // __shfl_xor_sync tree + smem (see warp-shuffle page)
  float s = 0.f;
  for (int i = threadIdx.x * VEC; i < cols; i += blockDim.x * VEC)
    for (int j = 0; j < VEC; ++j) s += __expf(__half2float(xr[i + j]) - m);
  s = block_sum(s);
  float inv = 1.f / s;
  for (int i = threadIdx.x * VEC; i < cols; i += blockDim.x * VEC)
    for (int j = 0; j < VEC; ++j) yr[i + j] = __float2half(__expf(__half2float(xr[i + j]) - m) * inv);
}
```

(Re-reading `xr` hits L1/L2 for rows that fit; for rows that fit in registers, load once into a register array and reuse.)

## Online softmax (for attention tiles; no full-row pass)

```
m_new = max(m_old, rowmax(S_tile))
l_new = l_old * exp(m_old - m_new) + rowsum(exp(S_tile - m_new))
O     = O * exp(m_old - m_new) + exp(S_tile - m_new) @ V_tile
```
Keep `m`, `l`, and the output accumulators in FP32.

## LayerNorm

Compute mean and variance in FP32 with Welford (or two-pass if the row is in registers), then `y = (x - mean) * rsqrt(var + eps) * gamma + beta`; load `gamma/beta` with 128-bit loads.

## Choices per GPU

- Block size 128–256; one block per row for cols ≥ 1024, one warp per row for cols ≤ 512.
- `__expf` (fast intrinsic) is fine for FP16 outputs; use `expf` if you need full FP32 accuracy.
- SM70/SM75: `half2` math for scaling; SM86: bf16x2 math is native if the model uses bf16 — [[tech-fp16-bf16-numerics-legacy]].
- Throughput target: ≥ 80% of measured copy bandwidth — [[tech-coalescing-vectorized-loads]].
