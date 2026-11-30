---
id: ts-wsl2-windows-cuda-gotchas
type: troubleshooting
title: CUDA on Windows and WSL2 with a laptop GPU — TDR, drivers, profiling counters, VRAM
architecture: [all]
tags: [wsl2, windows, laptop, profiling, nsight]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [ts-laptop-3080-power-thermal, tech-profiling-nsight-legacy]
---

# Gotchas

| Problem | Cause | Fix |
|---|---|---|
| Kernel dies after ~2 s ("launch timed out", display flickers) | Windows WDDM TDR watchdog when the GPU drives a display | split work into shorter kernels; or raise `TdrDelay`/`TdrDdiDelay` in the registry (advanced, reboot); or use the iGPU for display / a dGPU-only mode |
| `nvidia-smi` fails inside WSL2 | Windows NVIDIA driver too old or WSL kernel outdated | update the Windows driver and run `wsl --update` |
| Installed a Linux NVIDIA driver in WSL2 | breaks the passthrough `libcuda` | do not install a driver in WSL2; install only the **toolkit** from NVIDIA's WSL-Ubuntu repo |
| Nsight Compute reports counter permission errors | GPU performance counters restricted | Windows NVIDIA Control Panel → Developer → Manage GPU Performance Counters → allow access to all users; use a driver/Nsight combination that supports WSL2 |
| Less VRAM than expected | desktop, browser and WSL2 share the GPU | check `nvidia-smi` memory; close apps; set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation |
| Higher launch latency / slower small kernels | WDDM scheduling + WSL2 virtualization layer | batch work; use CUDA Graphs; fuse small kernels |
| Pinned-memory or large allocations fail | WSL2 memory limits | raise limits in `.wslconfig` (`memory=`) |

## Habits

- Build and run inside the same environment (Windows native *or* WSL2), keeping CUDA toolkit versions consistent with the driver's maximum supported CUDA version (`nvidia-smi` header).
- Keep project files on the Linux filesystem inside WSL2 for compile speed; avoid `/mnt/c` for build trees.
- For benchmarks, close other GPU applications and follow [[tech-benchmarking-methodology]].
