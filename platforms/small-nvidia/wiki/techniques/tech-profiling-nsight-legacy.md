---
id: tech-profiling-nsight-legacy
type: technique
title: Profiling with Nsight Compute / Systems on Volta, Turing and a laptop Ampere
architecture: [all]
tags: [profiling, nsight, benchmarking, roofline, wsl2, windows]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [tech-benchmarking-methodology, ts-wsl2-windows-cuda-gotchas, pat-roofline-and-bandwidth-budget]
---

# Profiling workflow

1. **Nsight Systems** (`nsys profile -o trace ./app`) first: kernel timeline, launch gaps, H2D/D2H copies, CPU stalls. Many "slow kernel" reports are actually launch-bound or copy-bound.
2. **Nsight Compute** (`ncu`) on the 1–3 hottest kernels only.

```
ncu --set full -k regex:mykernel -c 3 -o prof ./app            # full section set, 3 launches
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section WarpStateStats ./app
ncu --metrics sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
dram__bytes.sum.per_second,sm__throughput.avg.pct_of_peak_sustained_elapsed ./app
```

Metric names vary with Nsight Compute versions and architectures — discover with `ncu --query-metrics | grep -i tensor`.

## What to read

| Symptom | Metric / section | Likely cause |
|---|---|---|
| DRAM throughput ≥ 80% of peak | SpeedOfLight | memory-bound: reduce bytes, vectorize, quantize |
| Tensor pipe low, DRAM low | WarpStateStats | latency-bound: stalls, bank conflicts, barriers, low occupancy |
| `long_scoreboard` stalls | WarpStateStats | waiting on global memory: prefetch/pipeline ([[tech-async-pipelining-without-cp-async]]) |
| `short_scoreboard` / `mio_throttle` | WarpStateStats | shared-memory pressure/bank conflicts ([[tech-ldmatrix-and-smem-layout]]) |
| Achieved ≪ theoretical occupancy | Occupancy | tail effect or register limit ([[tech-occupancy-registers-smem]]) |
| SM clock lower than expected | GPU Speed Of Light → SM Frequency | power/thermal cap ([[ts-t4-clock-throttling]], [[ts-laptop-3080-power-thermal]]) |

## Platform notes (verify for your versions)

- Nsight Compute supports Volta, Turing and Ampere. Pre-Volta tools are irrelevant here.
- **WSL2/Windows**: hardware performance counters need to be enabled in the NVIDIA control panel (Developer → Manage GPU Performance Counters → allow all users), and profiling from WSL2 has had version/driver requirements — [[ts-wsl2-windows-cuda-gotchas]].
- Datacenter T4/V100 on cloud VMs may block counters (`ERR_NVGPUCTRPERM`) unless the host allows profiling.
- Build with `-lineinfo`, not `-G`, to map metrics to source.
- `ncu` serializes and replays kernels; use `--clock-control base` (default) for reproducible numbers — but laptop throttling can still skew results; log clocks in parallel with `nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv -lms 500`.
