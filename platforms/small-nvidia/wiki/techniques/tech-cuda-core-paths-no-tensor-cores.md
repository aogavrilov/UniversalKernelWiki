---
id: tech-cuda-core-paths-no-tensor-cores
type: technique
title: Kernels without tensor cores — Pascal (P100, GTX 10xx, P40) and GTX 16xx: FP32, half2 and dp4a
architecture: [sm60, sm61, sm75]
tags: [cuda-core, dp4a, fp16, int8, gemm, registers, cuda-cpp]
confidence: medium
evidence_basis: official-doc+knowledge
needs_verification: true
see_also: [hw-pascal-sm60-sm61, hw-turing-geforce-sm75, tech-async-pipelining-without-cp-async, tech-int8-int4-quantization-turing]
---

# CUDA-core-only GPUs

Which math to use:

| GPU | Best precision on CUDA cores |
|---|---|
| P100 (SM60) | FP16 `half2` (2x FP32 rate), or FP32; FP64 at 1/2 rate |
| GTX 10xx, Titan X/Xp, P40, P4 (SM61) | FP32; **INT8 via `__dp4a`** (4 MACs/lane); avoid FP16 math (1/64 rate) |
| GTX 1650–1660 (TU116/117, SM75, no tensor cores) | FP16 `half2` (dedicated FP16 units, ~2x FP32), INT8 via `dp4a` |

## Register-tiled SGEMM structure (all of them)

Each thread computes an `8x8` micro-tile in registers; a block of 256 threads covers 128x128; K is consumed 8 at a time with double-buffered shared memory.

```cpp
// Core of the inner loop: outer product of an 8-vector of A and an 8-vector of B into 64 accumulators.
float acc[8][8] = {};
for (int kk = 0; kk < BK; ++kk) {
  float a[8], b[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) a[i] = As[kk][ty * 8 + i];       // As stored k-major to get 128-bit LDS
  #pragma unroll
  for (int j = 0; j < 8; ++j) b[j] = Bs[kk][tx * 8 + j];
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
}
```
Global→shared transfers use register staging ([[tech-async-pipelining-without-cp-async]]); 64 accumulators + prefetch registers fit in ~128 regs/thread. cuBLAS SGEMM is usually near peak on these chips — write your own only for fused epilogues.

## FP16 on P100 / GTX 16xx: always `half2`

```cpp
__global__ void saxpy_h2(const __half2* x, __half2* y, __half2 a, int n2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n2) y[i] = __hfma2(a, x[i], y[i]);      // 2 FMAs per instruction; scalar __half math gives no speedup
}
```

## INT8 on SM61+: `__dp4a`

```cpp
// y[row] = dot(W_int8[row, :], x_int8[:])  — K multiple of 4, 32-bit packed loads
int acc = 0;
const int* w = reinterpret_cast<const int*>(W + (size_t)row * K);
const int* xv = reinterpret_cast<const int*>(x);
for (int i = lane; i < K / 4; i += 32) acc = __dp4a(w[i], xv[i], acc);   // 4 INT8 MACs, INT32 accumulate
acc = warp_sum_int(acc);                                                 // __shfl_xor_sync tree
```
P40 peak INT8 ~47 TOPS (4 x FP32 lane rate). cuBLAS `cublasGemmEx` with `CUDA_R_8I` inputs works on SM61+ (dimensions multiples of 4). Keep scales in FP32 and apply them after the INT32 accumulation — [[tech-int8-int4-quantization-turing]].

## Caching and bandwidth on SM61

Global loads are cached in L2 only by default; for kernels that reuse data through L1, add `-Xptxas -dlcm=ca` or use `__ldg` for read-only data. Use 128-bit loads — [[tech-coalescing-vectorized-loads]].

## What not to attempt

`mma.sync`/WMMA (no tensor cores on Pascal; no benefit on GTX 16xx), `cp.async`, `ldmatrix`, bf16. See [[hw-arch-comparison]].
