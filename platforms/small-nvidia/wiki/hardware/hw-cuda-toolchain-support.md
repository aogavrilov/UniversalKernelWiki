---
id: hw-cuda-toolchain-support
type: hardware
title: CUDA toolkit, driver, nvcc arch flags and framework wheels for sm_60 … sm_120
architecture: [all]
tags: [cuda-version, nvcc, compile-flags, pytorch, ptx]
confidence: high
evidence_basis: web-checked
see_also: [ts-no-kernel-image-available, hw-arch-comparison]
---

# Toolchain support

## CUDA 13 dropped Maxwell, Pascal and Volta (web-checked)

NVIDIA's CUDA Features Archive: architecture support for Maxwell, Pascal and Volta is feature-complete, and **offline compilation and library support for these architectures were removed in CUDA Toolkit 13.0**; CUDA 13.0 supports architectures from Turing through Blackwell.

| GPU family | CUDA 11.x | CUDA 12.x | CUDA 13.x |
|---|---|---|---|
| Pascal `sm_60/61` (P100, GTX 10xx, P40, P4) | yes | yes (last major) | **no** |
| Volta `sm_70` (V100, Titan V) | yes | yes (last major) | **no** |
| Turing `sm_75` (T4, RTX 20xx, GTX 16xx) | yes | yes | yes (floor) |
| Ampere `sm_80` / `sm_86` | 11.0+ / 11.1+ | yes | yes |
| Ada `sm_89` | 11.8+ | yes | yes |
| Consumer Blackwell `sm_120` | no | **12.8+** | yes |

For Pascal/Volta pin CUDA 12.x and framework builds labelled cu12x. A wheel built only against CUDA 13 cannot contain `sm_60/61/70` code. For RTX 50xx you need cu128 or newer builds. Which wheels carry which arch is version-dependent: check `torch.cuda.get_arch_list()`.

## nvcc flags

```
# Single target
nvcc -O3 -gencode arch=compute_61,code=sm_61 k.cu     # GTX 10xx / P40 / P4   (CUDA <= 12.x)
nvcc -O3 -gencode arch=compute_60,code=sm_60 k.cu     # P100                  (CUDA <= 12.x)
nvcc -O3 -gencode arch=compute_70,code=sm_70 k.cu     # V100                  (CUDA <= 12.x)
nvcc -O3 -gencode arch=compute_75,code=sm_75 k.cu     # T4 / RTX 20xx / GTX 16xx
nvcc -O3 -gencode arch=compute_80,code=sm_80 k.cu     # A100 / A30
nvcc -O3 -gencode arch=compute_86,code=sm_86 k.cu     # RTX 30xx / RTX A / A10 / A40
nvcc -O3 -gencode arch=compute_89,code=sm_89 k.cu     # RTX 40xx / L4 / L40 / 6000 Ada   (CUDA 11.8+)
nvcc -O3 -gencode arch=compute_120,code=sm_120 k.cu   # RTX 50xx                          (CUDA 12.8+)

# Fat binary for a mixed fleet (CUDA 12.8 example) + PTX for forward compatibility
nvcc -O3 \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120 k.cu

# PyTorch extensions
export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;12.0"      # add 6.1;7.0 only with a CUDA 12.x toolkit
```

- `sm_XX` = SASS for that architecture; `compute_XX` embeds PTX that the driver JIT-compiles for newer GPUs.
- SASS runs only on the same major version with equal-or-higher minor (e.g. `sm_80` on SM86/89; not `sm_86` on SM80, not `sm_75` on SM70).
- Architecture-specific feature variants (`sm_120a`, `sm_100a`) are not forward-compatible: `sm_100a` binaries do not run on SM120.
- Use `-lineinfo` (not `-G`) for profiling builds; `--ptxas-options=-v` shows registers/spills/smem; `__launch_bounds__` caps registers — [[tech-occupancy-registers-smem]].

## Guarding architecture-specific code

```cpp
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  // Ada / SM120: FP8 mma.sync paths
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // SM80/86: cp.async + m16n8k16
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  // Turing: m16n8k8 + ldmatrix (GTX 16xx: no tensor cores — use CUDA-core path)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  // Volta: m8n8k4
#else
  // Pascal: CUDA cores (+ dp4a on 610)
#endif
```

Host side: `cudaGetDeviceProperties(&p, 0); p.major*10 + p.minor` → 60, 61, 70, 75, 80, 86, 89, 120. Note that `__CUDA_ARCH__` is 610 / 700 / 750 / 800 / 860 / 890 / 1200 in device code.

## Drivers

A newer driver runs older toolkits' binaries; an older driver cannot run kernels built with a newer toolkit unless forward-compatibility packages are used. `CUDA driver version is insufficient for CUDA runtime version` → update the driver (on laptops use the OEM/Studio/Game Ready package). Pascal/Volta drivers keep working for CUDA 12.x workloads, but check NVIDIA's driver support notes for your branch. See also [[ts-no-kernel-image-available]].
