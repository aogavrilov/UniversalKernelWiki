---
id: tech-tensor-core-mma-by-arch
type: technique
title: Tensor-core instructions per architecture — WMMA and mma.sync shapes, dtypes, fragment sizes
architecture: [sm70, sm75, sm80, sm86, sm89, sm120]
tags: [tensor-core, wmma, mma-sync, ptx, fp16, bf16, tf32, int8, int4]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [hw-arch-comparison, tech-ldmatrix-and-smem-layout, ts-low-tensor-core-utilization]
---

# Tensor-core instructions per architecture

## What exists where

| Instruction (PTX) | Types (A,B → C/D) | SM70 V100 | SM75 T4 | SM86 3080L |
|---|---|---|---|---|
| `mma.sync.m8n8k4` | f16 → f16/f32 | native, full speed | works, **reduced performance** | works, reduced performance |
| `mma.sync.m16n8k8` | f16 → f16/f32 | no | **yes** | yes |
| `mma.sync.m16n8k16` | f16 → f16/f32 | no | no | **yes** |
| `mma.sync.m16n8k16` | bf16 → f32 | no | no | yes |
| `mma.sync.m16n8k8` | tf32 → f32 | no | no | yes |
| `mma.sync.m8n8k16` | s8/u8 → s32 | no | yes | yes |
| `mma.sync.m16n8k32` | s8/u8 → s32 | no | no | yes |
| `mma.sync.m8n8k32` | s4/u4 → s32 | no | yes | yes |
| sparse `mma.sp` (2:4) | f16/bf16/tf32/int8 | no | no | yes |

If a build must run on several GPUs, dispatch on `__CUDA_ARCH__` (see [[hw-cuda-toolchain-support]]).

## WMMA (the portable C++ API)

`nvcuda::wmma` works on all three with shapes 16x16x16, 32x8x16, 8x32x16 for `half`. Fragments are opaque, so you cannot control the shared-memory-to-register layout — fine for prototypes, but high-performance kernels use `mma.sync` + `ldmatrix`.

```cpp
#include <mma.h>
using namespace nvcuda;
// 16x16x16 half tile, float accumulate (SM70+)
wmma::fragment<wmma::matrix_a, 16,16,16, half, wmma::row_major> a;
wmma::fragment<wmma::matrix_b, 16,16,16, half, wmma::col_major> b;
wmma::fragment<wmma::accumulator, 16,16,16, float> c;
wmma::fill_fragment(c, 0.f);
wmma::load_matrix_sync(a, A_smem, lda);   // lda multiple of 8 halves (16 B)
wmma::load_matrix_sync(b, B_smem, ldb);
wmma::mma_sync(c, a, b, c);
wmma::store_matrix_sync(C_smem, c, ldc, wmma::mem_row_major);
```

Pointers passed to `load_matrix_sync` must be 256-bit (32 B) aligned and the leading dimension a multiple of 16 bytes.

## Raw PTX examples

```cpp
// SM70 (Volta): 8x8x4, FP16 in, FP32 acc. A: 2 regs, B: 2 regs, C/D: 8 float regs. Quad-pair thread mapping.
asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
  "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
  : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3),"+f"(d4),"+f"(d5),"+f"(d6),"+f"(d7)
  : "r"(a0),"r"(a1),"r"(b0),"r"(b1));

// SM75+ : 16x8x8, FP16 in, FP32 acc. A: 2 regs, B: 1 reg, C/D: 4 float regs.
asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
  "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
  : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
  : "r"(a0),"r"(a1),"r"(b0));

// SM80/86: 16x8x16, FP16 in, FP32 acc. A: 4 regs, B: 2 regs, C/D: 4 float regs.
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
  "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
  : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
  : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
// bf16 variant (SM80+): .f32.bf16.bf16.f32
```

Each `r` register packs two 16-bit values. Fragment thread mappings differ per shape — take them from the PTX ISA "Matrix fragments for mma.m16n8k16" figures, or let CUTLASS/CuTe MMA atoms (`SM70_8x8x4_F32F16F16F32_TN`, `SM75_16x8x8_F32F16F16F32_TN`, `SM80_16x8x16_F32F16F16F32_TN`) do the mapping — see [[tech-cutlass-cute-on-legacy]].

## Rules that apply on all three

- Accumulate in FP32 unless you have measured that FP16 accumulation is accurate enough ([[tech-fp16-bf16-numerics-legacy]]).
- GeForce Ampere (SM86) runs FP16×FP16→FP32 tensor math at **half** the FP16-accumulate rate; V100/T4 do not have that split. If SM86 throughput is the goal and accuracy allows, FP16 accumulation can double peak — measure.
- Dimensions must be multiples of 8 (FP16) or 16 (INT8) for cuBLAS/cuDNN tensor-core paths; powers of two near 64 or 128 are best — [[ts-low-tensor-core-utilization]].
- Do not benchmark SM70-only `m8n8k4` code on T4/3080 and conclude those GPUs are slow; compile the right shape.

## Other architectures

- The SM86 column also describes **SM80** (A100/A30) and, for FP16/bf16/TF32/INT8 shapes, **SM89** and **SM120**.
- **SM89 (Ada)** adds FP8: `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (and `e5m2`) — [[tech-fp8-fp4-ada-blackwell-consumer]].
- **SM120 (consumer Blackwell)** adds FP6/FP4 and block-scaled forms; INT4 tensor ops are not listed for 12.0 in the CUDA guide — [[hw-blackwell-consumer-sm120]].
- **SM60/SM61 (Pascal) and GTX 16xx (TU116/117)** have **no tensor-core instructions**; use CUDA-core paths — [[tech-cuda-core-paths-no-tensor-cores]].
- Accumulate-rate caveat: GeForce Turing and GeForce Ampere run FP16 tensor math with FP32 accumulate at half the FP16-accumulate rate; professional parts (T4, Titan RTX, RTX A6000, A40, A10) run it at full rate. Ada/Blackwell consumer behavior: check the SKU datasheet and measure.
