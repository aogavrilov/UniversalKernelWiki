---
id: tech-fp8-fp4-ada-blackwell-consumer
type: technique
title: FP8 on Ada (SM89) and FP8/FP6/FP4 block-scaled formats on consumer Blackwell (SM120)
architecture: [sm89, sm120]
tags: [fp8, fp4, block-scaled, quantization, tensor-core, mma-sync, llm-inference, pytorch]
confidence: low
evidence_basis: official-doc+knowledge
needs_verification: true
see_also: [hw-ada-sm89, hw-blackwell-consumer-sm120, tech-int8-int4-quantization-turing, tech-tensor-core-mma-by-arch]
---

# Low-precision floats on the newest small cards

| Format | Pascal–Ampere (SM60–86) | Ada SM89 | Blackwell consumer SM120 |
|---|---|---|---|
| FP8 E4M3 / E5M2 tensor math | no | **yes** | yes |
| FP6 / FP4 tensor math | no | no | listed 10.0+ (includes SM120) |
| INT4 tensor math | Turing/Ampere yes | yes | **not listed for 12.0** |

(CUDA programming guide, tensor-core input table: FP8 from 8.9, FP6/FP4 from 10.0, INT4 for 7.5–8.9.)

## FP8 (SM89, also usable on SM120)

PTX shape: `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (and `e5m2` variants), FP32 accumulate. Fragment registers hold four 8-bit values each; use CUTLASS/CuTe SM89 atoms rather than hand-written fragment maps — [[tech-cutlass-cute-on-legacy]].

Recipe:
1. Weights and activations in E4M3, gradients in E5M2 (training); keep norms, softmax and residual accumulations in FP16/FP32.
2. Per-tensor (or per-channel) scale = `amax / 448` for E4M3 (max finite value 448); recompute activation scales dynamically or from calibration.
3. Accumulate in FP32, apply scales in the epilogue, convert output to FP16/bf16.
4. PyTorch: `torch._scaled_mm` (FP8 GEMM with scale tensors) targets SM89+ — API names and constraints change by version; NVIDIA Transformer Engine wraps the full recipe.

Weights in FP8 halve decode bandwidth vs FP16 — [[pat-decode-gemv-memory-bound]]. Compare against INT8/INT4 weight-only quantization, which also works on Turing/Ampere — [[tech-int8-int4-quantization-turing]].

Illustrative device code (SM89+; fragment layout for `m16n8k32` follows the PTX ISA figure for 8-bit types):

```cpp
// D(16x8, f32) += A(16x32, e4m3) * B(32x8, e4m3).  A: 4 regs, B: 2 regs, C/D: 4 floats. Build with -arch=sm_89 or newer.
__device__ inline void mma_e4m3_16x8x32(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Scale handling stays in the epilogue: out = acc * (scale_a * scale_b)
```

## FP4 / block-scaled (SM120)

- **MXFP4**: E2M1 values with a shared 8-bit (E8M0) scale per 32-element block. **NVFP4**: E2M1 with an E4M3 scale per 16-element block plus a per-tensor FP32 scale. About 4x smaller than FP16.
- The hardware path is warp-level `mma.sync` with block-scale operands (PTX "kind::mxf4 / mxf4nvf4 / mxf8f6f4" forms, `sm_120a` target) — exact syntax, shapes and layout are version-specific; read the PTX ISA for your CUDA release, or use CUTLASS (`-DCUTLASS_NVCC_ARCHS=120a`), cuBLASLt or vendor kernels rather than hand-rolling.
- Library support for SM120 FP4 (FlashInfer, vLLM, TensorRT-LLM, PyTorch) was still maturing in public issue trackers; check release notes before depending on it. Confidence: low.
- Accuracy: FP4 needs calibration/QAT and per-block scaling; validate with task metrics, not only perplexity.

## Fallbacks

- SM75/SM86 (T4, 30xx, A-series): INT8/INT4 weight-only + FP16 compute.
- SM60/61: INT8 via dp4a — [[tech-cuda-core-paths-no-tensor-cores]].
