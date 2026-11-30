---
id: tech-cutlass-cute-on-legacy
type: technique
title: CUTLASS and CuTe on SM70 / SM75 / SM86
architecture: [all]
tags: [cutlass, cute, gemm, tensor-core, mma-sync, cuda-cpp]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [tech-tensor-core-mma-by-arch, pat-gemm-tile-configs-by-arch, hw-cuda-toolchain-support]
---

# CUTLASS / CuTe

| Component | SM70 | SM75 | SM86 |
|---|---|---|---|
| CUTLASS 2.x GEMM (`cutlass::gemm::device::Gemm`) | `arch::Sm70`, OpMultiplyAdd tensor op | `arch::Sm75` | `arch::Sm80` (SM86 runs SM80 kernels) |
| CuTe MMA atoms | `SM70_8x8x4_F32F16F16F32_TN` | `SM75_16x8x8_F32F16F16F32_TN` | `SM80_16x8x16_F32F16F16F32_TN`, bf16/tf32 variants |
| Copy atoms | LDS/STS | + `ldmatrix` (`SM75_U32x4_LDSM_N`) | + `cp.async` (`SM80_CP_ASYNC_*`) |
| CUTLASS 3.x collective builders | limited | limited | primary legacy target (SM80 mainloops) |
| CUTLASS 4 Python DSL (CuTe DSL) | verify | verify | typically Ampere+ |

Build for SM86 with `-DCUTLASS_NVCC_ARCHS=86`; for T4 `75`; V100 `70` (CUDA ≤ 12.x only — [[hw-cuda-toolchain-support]]).

## CUTLASS 2.x GEMM example (FP16 in, FP32 acc)

```cpp
#include <cutlass/gemm/device/gemm.h>
using Gemm = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor,       // A
    cutlass::half_t, cutlass::layout::ColumnMajor,    // B
    cutlass::half_t, cutlass::layout::RowMajor,       // C
    float,                                            // accumulator
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75,                              // Sm70 for V100, Sm80 for 3080 Laptop
    cutlass::gemm::GemmShape<128,128,32>,             // threadblock tile
    cutlass::gemm::GemmShape<64,64,32>,               // warp tile
    cutlass::gemm::GemmShape<16,8,8>>;                // instruction shape: 8x8x4 (Sm70), 16x8x8 (Sm75), 16x8x16 (Sm80)
```

`Stages` defaults to 2 for Sm70/Sm75 and 3+ for Sm80. Reduce stages if the kernel exceeds 99 KB on SM86 (CUTLASS then fails at `cudaFuncSetAttribute`).

## Choosing a starting tile

Use [[pat-gemm-tile-configs-by-arch]]. Profile with the CUTLASS profiler (`cutlass_profiler --operation=gemm --m=4096 --n=4096 --k=4096`) to pick among the generated kernels, then compare with cuBLAS — cuBLAS is often already within a few percent for large square GEMM.

## Guidance

- Prefer CUTLASS 2.x device-level templates on SM70/75; the 3.x collective mainloops are tuned for SM80+/90+.
- For custom epilogues (bias + activation + residual) use `cutlass::epilogue::thread::LinearCombination*` variants or visitor-tree epilogues.
- Do not copy Hopper/Blackwell CUTLASS examples; they use TMA/wgmma/clusters.

## Other architectures

| Arch | CUTLASS notes |
|---|---|
| SM60 / SM61 | 2.x SIMT GEMM; `arch::Sm60` HGEMM (`half2`) on P100; `arch::Sm61` int8 GEMM with `dp4a` on GTX 10xx/P40/P4 (CUDA ≤ 12.x only) |
| SM80 | primary legacy target (163 KB shared memory, 3–5 stage pipelines) |
| SM89 | Ada FP8 tensor ops; build with `-DCUTLASS_NVCC_ARCHS=89` |
| SM120 | consumer Blackwell; build with `-DCUTLASS_NVCC_ARCHS=120` (or `120a` for block-scaled features); `sm_100a` kernels are incompatible; CUTLASS docs recommend CUDA 12.8 |

The CUTLASS architecture overview lists Volta (SM70/72) as the minimum for tensor ops; Pascal is supported only via SIMT/dp4a paths.
