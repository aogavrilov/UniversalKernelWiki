---
id: tech-coalescing-vectorized-loads
type: technique
title: Coalescing and vectorized (128-bit) loads for bandwidth-bound kernels
architecture: [all]
tags: [coalescing, vectorized-loads, memory-bound, fp16, cuda-cpp, roofline]
confidence: high
evidence_basis: knowledge
see_also: [pat-roofline-and-bandwidth-budget, pat-softmax-layernorm-fused, pat-decode-gemv-memory-bound]
---

# Coalescing and vector loads

A warp's 32 loads coalesce into the fewest 32-B sectors (128-B lines). Best case: consecutive lanes read consecutive addresses; each lane loads 16 B, so a warp moves 512 B per instruction.

```cpp
// Elementwise add of FP16 vectors, 8 halves (16 B) per thread. n % 8 == 0 and pointers 16-B aligned.
__global__ void add_f16(const half* __restrict__ a, const half* __restrict__ b, half* __restrict__ c, size_t n) {
  size_t i = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * 8;
  size_t stride = (size_t)gridDim.x * blockDim.x * 8;
  for (; i < n; i += stride) {
    uint4 va = *reinterpret_cast<const uint4*>(a + i);
    uint4 vb = *reinterpret_cast<const uint4*>(b + i);
    const half2* ha = reinterpret_cast<const half2*>(&va);
    const half2* hb = reinterpret_cast<const half2*>(&vb);
    uint4 vc; half2* hc = reinterpret_cast<half2*>(&vc);
    #pragma unroll
    for (int j = 0; j < 4; ++j) hc[j] = __hadd2(ha[j], hb[j]);
    *reinterpret_cast<uint4*>(c + i) = vc;
  }
}
```

## Rules

- Align base pointers to 16 B (PyTorch tensors normally are; slices/views may not be — check `data_ptr() % 16`).
- Grid-stride loops with ~4–8 blocks per SM saturate DRAM: V100 80 SMs, T4 40, 3080L 48.
- Use `__restrict__` and `const` so the compiler can use read-only cache paths (`__ldg`).
- Prefer `half2`/`__hfma2` arithmetic for FP16 CUDA-core work (2x throughput); bf16 `__nv_bfloat162` math is native only on SM80+ (SM86) — [[tech-fp16-bf16-numerics-legacy]].
- Tail handling: process the vector body, then a scalar tail; never read out of bounds for the sake of alignment.

## Expected ceilings

Achievable copy bandwidth is typically ~80–90% of the spec number (e.g. ~700–800 GB/s on V100, ~230–270 GB/s on T4 when clocks are healthy). Measure with a plain device-to-device copy kernel and use *that* number as the roofline for your kernel — [[pat-roofline-and-bandwidth-budget]]. Percentages are typical ranges (confidence medium), not guarantees.
