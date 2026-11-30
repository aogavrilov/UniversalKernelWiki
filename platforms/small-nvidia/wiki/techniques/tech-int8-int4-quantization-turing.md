---
id: tech-int8-int4-quantization-turing
type: technique
title: INT8 / INT4 on T4, V100 and 3080 Laptop — dp4a, IMMA, weight-only quantization
architecture: [sm61, sm70, sm75, sm80, sm86, sm89, sm120]
tags: [int8, int4, quantization, tensor-core, tensorrt, gemm, llm-inference]
confidence: medium
evidence_basis: official-doc+knowledge
needs_verification: true
see_also: [pat-decode-gemv-memory-bound, tech-tensor-core-mma-by-arch, hw-t4-sm75]
---

# Integer paths

| Path | V100 | T4 | 3080 Laptop |
|---|---|---|---|
| `dp4a` (4x INT8 dot on CUDA cores) | yes (SM61+) | yes | yes |
| INT8 tensor cores (IMMA) | no | yes, ~130 TOPS | yes |
| INT4 tensor cores | no | yes, ~260 TOPS | yes |

## W8A8 (activation + weight INT8)

- Best fit for **T4** (compute-rich in INT8, bandwidth-limited): TensorRT INT8 or cuBLASLt `CUBLAS_COMPUTE_32I` GEMM with INT8 inputs, INT32 accumulate, per-channel/per-tensor scales applied in the epilogue.
- cuBLASLt INT8 needs dimensions multiples of 4 for correctness and 16 for tensor-core speed, and a specific layout (TN or `CUBLASLT_ORDER_COL32`-style) depending on version — check the cuBLASLt docs for your toolkit.
- On V100 there are no INT8 tensor cores; INT8 gives memory savings (bandwidth) but `dp4a` throughput is only 4x FP32 lane rate. Prefer FP16 tensor cores unless memory-bound.

## Weight-only INT4/INT8 for LLM decode

Decode is bandwidth-bound ([[pat-decode-gemv-memory-bound]]): keep weights in INT4/INT8 in DRAM, dequantize to FP16 in registers, run FP16 math. Speedup ≈ bytes saved, up to 4x for INT4.

```cpp
// Dequantize 8 packed INT4 (one 32-bit word) -> 8 half, with per-group scale/zero. SM70+ (no special instruction needed).
__device__ inline void dequant_int4x8(uint32_t q, half2 scale, half2 zero, half2 (&out)[4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned lo = (q >> (8*i))     & 0xF;
    unsigned hi = (q >> (8*i + 4)) & 0xF;
    half2 v = __halves2half2(__int2half_rn(lo), __int2half_rn(hi));
    out[i] = __hfma2(v, scale, zero);        // zero here stored premultiplied: -zp*scale
  }
}
```

Production kernels use bit tricks (`lop3` + magic-number conversion) instead of the int→half converts.

## Library support by GPU (version-dependent — verify)

| Library / kernel family | Typical minimum arch | Note |
|---|---|---|
| TensorRT INT8 | SM61+; IMMA on SM75+ | T4 is its reference inference GPU |
| bitsandbytes 8-bit/4-bit | SM75+ commonly | verify installed version |
| AWQ / GPTQ GPU kernels | often SM75+ | several backends; check each |
| Marlin-style INT4 GEMM | SM80+ | **not** V100/T4; works on 3080 Laptop |
| llama.cpp CUDA | any CUDA arch it was built for | selects dp4a vs tensor-core paths by arch |

Treat the table as a starting point: package support changes quickly (`needs_verification: true`).

## Accuracy checklist

1. Calibrate on representative data; compare perplexity/accuracy before/after.
2. Use per-channel (weights) / per-token or per-tensor (activations) scales; outlier channels in LLM activations break naive W8A8.
3. Keep embeddings, final norm/LM head, and attention softmax in FP16/FP32 unless proven safe.

## Other GPUs

| GPU | INT8 | INT4 tensor | Note |
|---|---|---|---|
| P40, P4, GTX 10xx (SM61) | `dp4a` on CUDA cores (P40 spec ~47 TOPS) | no | no tensor cores; `cublasGemmEx` INT8 works on SM61+ — [[tech-cuda-core-paths-no-tensor-cores]] |
| P100 (SM60) | no dp4a | no | use FP16 `half2` |
| GTX 16xx | `dp4a` | no | no tensor cores |
| RTX 20xx / Titan RTX (SM75) | tensor cores | yes | same as T4 |
| RTX 30xx / A-series (SM86), A100/A30 (SM80) | tensor cores | yes | Marlin-style INT4 GEMM supported here |
| RTX 40xx / L-series (SM89) | tensor cores | yes | plus FP8 — [[tech-fp8-fp4-ada-blackwell-consumer]] |
| RTX 50xx (SM120) | tensor cores | **INT4 tensor ops not listed for 12.0** in the CUDA guide | prefer FP8/FP4 paths — [[hw-blackwell-consumer-sm120]] |
