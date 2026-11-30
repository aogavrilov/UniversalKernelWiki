---
id: tech-warp-shuffle-reductions
type: technique
title: Warp shuffle reductions and independent thread scheduling (Volta+ rules)
architecture: [all]
tags: [warp-shuffle, reduction, softmax, layernorm, cuda-cpp]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [pat-softmax-layernorm-fused, hw-v100-sm70]
---

# Warp shuffle reductions

Since Volta, warps no longer execute in implicit lock-step. All warp-level primitives take an explicit mask and must be called by every lane named in the mask.

```cpp
__device__ inline float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;                                     // all lanes hold the sum
}
__device__ inline float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// block reduction: warp sums -> shared -> first warp
__device__ float block_sum(float v) {
  __shared__ float red[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) red[wid] = v;
  __syncthreads();
  v = (threadIdx.x < (blockDim.x >> 5)) ? red[lane] : 0.f;
  if (wid == 0) v = warp_sum(v);
  return v;                                      // valid in warp 0
}
```

## Rules

- Never use the legacy `__shfl()` / `__ballot()` (removed from CUDA 9+ for Volta+); use `*_sync`.
- If threads diverge before the shuffle, either reconverge with `__syncwarp()` or pass the correct active mask (`__activemask()` is a snapshot, not a guarantee).
- `__reduce_add_sync` / `__reduce_max_sync` (integer reductions) exist on SM80+ only → SM86; use shuffles on SM70/75.
- FP32 sums are not associative: shuffle trees give run-to-run stable results only with a fixed block size and order.
- Reductions across more than one block need atomics (`atomicAdd` on FP32 is fine on all three; FP16 `atomicAdd(half)` is SM70+, `__nv_bfloat16` atomics SM80+) or a second pass.

Used in [[pat-softmax-layernorm-fused]].
