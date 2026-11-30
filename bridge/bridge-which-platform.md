---
id: bridge-which-platform
type: bridge
title: Which wiki answers which hardware — device-to-platform map and the ambiguous cases
platforms: [hopper-blackwell, small-nvidia, cpu]
tags: [routing, platform-selection, hardware-map, blackwell, a100, gh200, laptop, detect]
confidence: high
evidence_basis: synthesis
see_also: [bridge-evidence-and-confidence, bridge-grace-gpu-superchips]
---

# Which wiki answers which hardware

UniversalKernelWiki is three wikis behind one router. The first decision for every question is **which silicon the kernel will run on**; the platform follows from that, not from the vocabulary of the question.

| Target hardware | Platform | Architectures covered |
|---|---|---|
| H100, H200, H800, H20, GH200 (GPU side) | `hopper-blackwell` | SM90 / SM90a |
| B200, B300, GB200, GB300 (GPU side), HGX / NVL72 | `hopper-blackwell` | SM100 / SM100a / SM103 |
| V100, T4, P100, P40, GTX 10xx / 16xx, RTX 20 / 30 / 40 / 50 (desktop; laptops up to the 40 series — 50-series laptop GPUs are not tabulated), RTX A-series and RTX PRO, Quadro, Titan, L4 / L40 / L40S, A10 / A40 | `small-nvidia` | SM60 / 61 / 70 / 75 / 80 / 86 / 89 / 120 |
| A100, A30 | `small-nvidia` | SM80 — the `cp.async` reference generation; TMA / wgmma are not on it |
| RTX 5050–5090, RTX PRO 6000 Blackwell | `small-nvidia` | consumer / workstation Blackwell SM120 (confidence low there) |
| Intel Core / Xeon, AMD Ryzen / EPYC / Threadripper | `cpu` | x86-64: AVX2, AVX-512, AVX-VNNI, AMX |
| Apple M-series, Graviton, Grace (host CPU), Snapdragon X, Raspberry Pi, Ampere Altra | `cpu` | AArch64: NEON, SVE / SVE2, SME, i8mm, dotprod |

Not covered by any of the three: AMD and Intel GPUs, Apple GPU / ANE, Google TPUs, NPUs and DSPs, Jetson-class modules, and anything older than Pascal.

## Ambiguous names — resolve with the product, not the family

- **"Blackwell"** is two different programming targets. Datacenter parts (B200, B300, GB200; SM100 / SM103) have `tcgen05`, tensor memory and 2-SM MMA — [[hopper-blackwell:hw-tcgen05-mma]], [[hopper-blackwell:hw-tmem]]. Consumer / workstation parts (RTX 50xx, RTX PRO 6000; SM120) use warp-level `mma.sync` and are in [[small-nvidia:hw-blackwell-consumer-sm120]]. A query that only says "Blackwell" is sent to both GPU platforms; add the product name to narrow it.
- **GH200 / GB200 / GB300** are a Grace CPU plus a GPU in one package — see [[bridge-grace-gpu-superchips]]. GPU kernels go to `hopper-blackwell`; the 72 Arm cores are `cpu`.
- **A100** is "small" in this skill only because it is the reference generation for `cp.async` code ([[small-nvidia:hw-ampere-sm80-reference]]); datacenter-only features start at SM90.
- **Laptops** keep the architecture's platform but add power and thermal pages: [[small-nvidia:ts-laptop-3080-power-thermal]] for GPUs, [[cpu:ts-cpu-laptop-power-thermal]] for CPUs.
- **Cloud vCPUs** are hyperthreads on most x86 instances and full cores on Graviton (no SMT): [[cpu:tech-threading-openmp-affinity-numa]], [[cpu:hw-arm-neoverse-graviton]]; identify what you actually have with [[cpu:hw-identify-your-cpu]].
- **A CUDA kernel "for the CPU"** (a port, a fallback, a CPU baseline) belongs to `cpu` for the implementation and to the GPU platform for the reference — [[bridge-porting-between-gpu-and-cpu]].

## Commands

```bash
python3 scripts/kw.py where "H100 wgmma pipeline"      # shows the decision and the terms that triggered it
python3 scripts/kw.py detect                           # nvidia-smi + CPU detection on this machine, mapped to a platform
python3 scripts/kw.py info 4090 h100 "epyc 9654"       # spec rows from all three tables at once
```

Routing is by term (`data/routing-terms.txt`): a device or architecture name is a strong signal, a family name is used only if no strong signal exists, and generic vocabulary ("gpu", "cpu", "cuda") is a weak signal that searches every platform it could mean. For names that straddle platforms (A100, GH200 / GB200 / GB300, "Blackwell") the router picks the platform of the product and prints a note naming the other one; it does not always search both. When in doubt, `kw.py query --platform all` searches everything.
