---
id: ts-laptop-3080-power-thermal
type: troubleshooting
title: RTX 3080 Laptop — variable TGP, Dynamic Boost, thermal throttling and wrong GPU selected
architecture: [sm86, sm89, sm120]
tags: [laptop, power, thermal, benchmarking, windows]
confidence: medium
evidence_basis: knowledge
see_also: [hw-rtx3080-laptop-sm86, tech-benchmarking-methodology]
---

(Applies equally to other RTX 30/40/50 laptop GPUs; per-model SMs/bandwidth in [[hw-gpu-spec-lookup]].)

# Why the same "RTX 3080 Laptop" differs 30–50% between machines

The laptop vendor sets the GPU's total graphics power (TGP, commonly ~80–150 W range), memory clock (bandwidth 384–448 GB/s seen on listings), cooling and Dynamic Boost behavior. Sustained clocks of heavily loaded kernels can sit far below the advertised boost.

## Check

```
nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active --format=csv -lms 500
nvidia-smi -q -d CLOCK,POWER,PERFORMANCE
```
Run your workload ≥ 3 minutes and watch the clocks settle; record the plateau.

## Actions

1. **Plug in the charger** and select the vendor's "performance/turbo" mode; on battery the GPU is power-capped.
2. Improve cooling (stand, pad, clean fans); thermal limits near 87 °C trigger clock drops. Do not edit firmware/thermal limits.
3. Confirm the process uses the discrete GPU: `torch.cuda.get_device_name()`, `nvidia-smi` process list; on hybrid-graphics laptops set the app to "High performance NVIDIA processor" (Windows Graphics settings) or use the MUX/dGPU-only mode.
4. Estimate peak from measured `f_sm` — [[pat-roofline-and-bandwidth-budget]]. Memory-bound kernels are limited by the (laptop-specific) memory clock instead.
5. Long runs: expect two regimes (boosted burst, then sustained). Benchmark the sustained regime and report it — [[tech-benchmarking-methodology]].
6. VRAM: 8 GB variants plus the Windows desktop leaves ~7 GB usable; close browsers/video apps before large runs.
7. Windows watchdog (TDR) kills kernels > ~2 s when the GPU drives the display — see [[ts-wsl2-windows-cuda-gotchas]].
