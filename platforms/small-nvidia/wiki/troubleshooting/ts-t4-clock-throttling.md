---
id: ts-t4-clock-throttling
type: troubleshooting
title: T4 slower than expected — 70 W power cap, passive cooling and clock throttling
architecture: [sm75]
tags: [power, thermal, benchmarking, profiling]
confidence: medium
evidence_basis: knowledge
see_also: [hw-t4-sm75, tech-benchmarking-methodology]
---

# Symptom

A kernel reaches only 50–70% of what spec TFLOPS suggest on T4; SM clock under load is well below the 1590 MHz boost.

## Cause

T4 is a 70 W, passively cooled card. Sustained tensor-core work hits the power cap (`SW Power Cap`) and often the thermal limit in poorly ventilated servers.

## Diagnose

```
nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active --format=csv -lms 500
nvidia-smi -q -d PERFORMANCE          # lists active throttle reasons: SW Power Cap, HW Slowdown, SW Thermal Slowdown...
```

## What to do

1. Treat the **sustained** clock as the real peak: `peak = lanes x 2 x f_sustained`. Recompute roofline numbers — [[pat-roofline-and-bandwidth-budget]].
2. Reduce power per unit work: lower precision (INT8/INT4), fewer DRAM bytes (fusion), avoid redundant FP32 work, FP16 accumulate only where accuracy allows.
3. Check airflow/inlet temperature in the host (passive card relies on chassis fans); on cloud VMs you cannot change it but can compare instances.
4. Do not expect `nvidia-smi -pl` to raise the cap above the card's 70 W limit.
5. Benchmark with clocks logged and warm GPU — [[tech-benchmarking-methodology]].
