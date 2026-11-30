---
id: tech-benchmarking-methodology
type: technique
title: Reliable kernel benchmarking on V100, T4 and a thermally limited laptop GPU
architecture: [all]
tags: [benchmarking, laptop, thermal, power, profiling, roofline]
confidence: high
evidence_basis: knowledge
see_also: [ts-laptop-3080-power-thermal, ts-t4-clock-throttling, tech-profiling-nsight-legacy]
---

# Benchmarking methodology

## Protocol

1. Warm up (≥ 20 launches) until clocks stabilize.
2. Time with CUDA events around N launches (not a single launch), `cudaDeviceSynchronize()` before reading.
3. Report **median and p10/p90 over ≥ 5 repeats**, not the best run.
4. **Log SM clock, power and temperature during the run** — a result without clocks is not comparable.
5. Compare against a reference (cuBLAS GEMM, a device-to-device `cudaMemcpy`) measured in the same session.
6. Alternate A/B runs (A, B, A, B) so thermal drift hits both equally.

```python
import torch
def bench(fn, iters=100, warm=20):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end   = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        start[i].record(); fn(); end[i].record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in zip(start, end))
    return ts[len(ts)//2], ts[len(ts)//10], ts[9*len(ts)//10]   # median, p10, p90 in ms
```

(For tiny kernels, time a loop of many launches or a CUDA Graph; per-launch events include launch overhead.)

```
nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv -lms 500
```

## Clock control

- Datacenter GPUs (T4/V100): `sudo nvidia-smi -lgc <min>,<max>` pins the graphics clock to reduce variance; reset with `-rgc`. Needs root and driver support.
- Laptop GeForce: locking is usually unavailable or ignored. Instead set a fixed power profile (plugged in, vendor "performance"/"turbo" mode), a cooling pad/high fan curve, and run until temperature plateaus.

## Derive efficiency, not just time

`achieved = FLOPs / time`; compare to *measured* peak (large cuBLAS GEMM) and to the roofline from [[pat-roofline-and-bandwidth-budget]]. A kernel at 85% of measured cuBLAS GEMM or 85% of measured copy bandwidth is "done"; more tuning has low returns.
