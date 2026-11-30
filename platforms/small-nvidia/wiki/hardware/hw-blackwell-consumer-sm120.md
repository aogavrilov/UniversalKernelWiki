---
id: hw-blackwell-consumer-sm120
type: hardware
title: Consumer / workstation Blackwell SM120 — RTX 5050–5090 and RTX PRO 6000 Blackwell
architecture: [sm120]
tags: [fp8, fp4, block-scaled, tensor-core, gddr6, l2-cache, gpu-specs, workstation, cuda-version, shared-memory]
confidence: low
evidence_basis: web-checked
needs_verification: true
see_also: [tech-fp8-fp4-ada-blackwell-consumer, hw-ada-sm89, ts-no-kernel-image-available, hw-gpu-spec-lookup]
---

# SM120 (compute capability 12.0) — **not** the same as SM100 (B200)

NVIDIA's CUDA GPU list: RTX 5090, 5080, 5070, 5060 and RTX PRO 6000 Blackwell (Workstation, Max-Q, Server) are **12.0**; B200 is 10.0.

## Verified facts (CUDA programming guide table, CUTLASS docs)

| Item | SM120 |
|---|---|
| Max threads / warps per SM | 1536 / 48 |
| Resident blocks / SM | 24 |
| Registers | 64K x 32-bit/SM, 255 per thread |
| Max shared memory per SM / per block | 100 KB / 99 KB (CUTLASS docs: 101,376 B) |
| Unified L1+shared | 128 KB |
| Tensor-core input types | FP16, bf16, TF32, INT8, **FP8**; **FP6/FP4 are listed from 10.0 on**; **INT4 tensor ops are listed only for 7.5–8.9**, i.e. not for 12.0 |
| Datacenter-only Blackwell features | UMMA (`tcgen05`) + TMEM are SM100-family; CUTLASS docs: kernels compiled for `sm_100a` are incompatible with SM120, build with `-DCUTLASS_NVCC_ARCHS=120` |
| Minimum toolkit | CUDA 12.8 (first with Blackwell); PyTorch/Triton/libraries need matching cu128+ builds |

Shared memory (99 KB) is a quarter of B200's 227 KB, so SM100 tile configs do not transfer.

## Specs (`python3 scripts/gpu_info.py "rtx 50" --compact`)

RTX 5090: 170 SMs, 21,760 CUDA cores, 680 5th-gen tensor cores, 32 GB GDDR7 512-bit, 1,792 GB/s, L2 listed 98 MB (= 96 MiB), 575 W. 5080: 10,752 cores (84 SMs), 256-bit; 5070 Ti: 8,960 cores; 5070: 6,144 cores, 192-bit; 5060 Ti: 4,608 cores, 128-bit; 5060: 3,840 cores, 128-bit (cores web-checked; bandwidth/L2/TDP of the smaller SKUs from background knowledge). 50-series laptop GPUs are not tabulated here.

## What to assume (low confidence — verify on the card)

- Programming model resembles Ada: warp-level `mma.sync`, `ldmatrix`, `cp.async`, 99 KB shared memory, **plus** new low-precision tensor types (FP8, FP6, FP4 and block-scaled MX/NV formats) — [[tech-fp8-fp4-ada-blackwell-consumer]].
- No `tcgen05`/TMEM; `wgmma` is a Hopper instruction and is not expected on SM120. TMA and clusters are listed under 9.0+ in the programming guide; consumer-Blackwell support/limits (e.g. cluster size) must be checked in the PTX ISA for your CUDA version.
- Big L2 (tens of MB) like Ada: benchmark with large buffers — [[hw-ada-sm89]].
- Library readiness changes monthly (FlashAttention, FlashInfer, vLLM FP4 kernels, cuBLASLt): check release notes for "SM120" / "sm_120a" before choosing a stack.

## Practical build flags

```
nvcc -O3 -gencode arch=compute_120,code=sm_120 kernel.cu          # CUDA 12.8+
# block-scaled FP4/FP6 paths may require the architecture-specific variant: compute_120a / sm_120a
export TORCH_CUDA_ARCH_LIST="12.0"                                  # PyTorch cu128+ wheels
```

If you see `no kernel image is available`, the wheel/binary predates SM120 — [[ts-no-kernel-image-available]].
