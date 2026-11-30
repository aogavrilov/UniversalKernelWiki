---
id: ts-no-kernel-image-available
type: troubleshooting
title: "no kernel image is available for execution on the device" and arch mismatches
architecture: [all]
tags: [nvcc, compile-flags, cuda-version, pytorch, ptx]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [hw-cuda-toolchain-support]
---

# Symptom

`CUDA error: no kernel image is available for execution on the device` (or "invalid device function", or PyTorch: "CUDA capability sm_70 is not compatible with the current PyTorch installation").

## Cause

The binary has neither SASS for the GPU's compute capability nor compatible PTX it can JIT.

## Diagnose

```
nvidia-smi --query-gpu=name,compute_cap --format=csv        # 7.0 / 7.5 / 8.6
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list(), torch.cuda.get_device_capability())"
cuobjdump --list-elf your_binary_or_lib.so                  # SASS targets present
cuobjdump --list-ptx your_binary_or_lib.so                  # PTX targets present
```

## Fix by situation

| Situation | Fix |
|---|---|
| Custom kernel built with the wrong `-arch` | add `-gencode arch=compute_XX,code=sm_XX` for each target — [[hw-cuda-toolchain-support]] |
| PyTorch extension | `export TORCH_CUDA_ARCH_LIST="7.0;7.5;8.6"` then rebuild |
| **Pascal (P100, GTX 10xx, P40) or V100 with CUDA 13 wheels/toolkit** | CUDA 13.0 removed Maxwell/Pascal/Volta offline compilation and library support; install CUDA 12.x builds (cu12x wheels/containers) |
| **RTX 50xx (`sm_120`) with an older wheel/toolkit** | needs CUDA 12.8+ / cu128+ builds; rebuild with `compute_120/sm_120` — [[hw-blackwell-consumer-sm120]] |
| Library prebuilt without your arch (flash-attn, xformers, bitsandbytes) | install a build that targets your arch, or build from source with the arch list; check the library's minimum arch first |
| Built on SM86 and run on T4/V100 | SASS is not portable downward: compile for each target or ship PTX |
| Docker image built for another arch list | rebuild; pass `--gpus all` and confirm `nvidia-smi` works inside |

Also check `CUDA_VISIBLE_DEVICES` and that you are not running on an integrated GPU on a laptop (see [[ts-laptop-3080-power-thermal]]).
