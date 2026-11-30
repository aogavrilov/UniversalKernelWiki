---
id: ts-cpu-laptop-power-thermal
type: troubleshooting
title: Laptop and mobile CPUs — performance drops after seconds, on battery, or under wide-vector load
architecture: [all]
tags: [laptop, power, thermal, benchmarking, windows, macos, linux, hybrid-cores, avx512]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [tech-benchmarking-methodology-cpu, hw-intel-core-client, hw-apple-silicon, hw-snapdragon-x-and-small-arm, pat-decode-gemv-memory-bound-cpu]
---

# Laptop power and thermal limits

**Symptoms.** The first benchmark run is fast and later runs 20–50% slower; results differ between AC and battery; sustained inference throughput decays over minutes; the fan spins up; threads are slower in one run than the next; a P-core count that looked right on paper yields nothing near the peak from [[hw-cpu-spec-lookup]].

## Why

- **Power limits (PL1/PL2 on Intel, PPT/TDC/EDC on AMD, platform limits on Apple/Qualcomm).** A burst limit allows high clocks for some seconds to minutes (turbo), then the sustained limit takes over. The table peaks in this wiki use boost clocks and **overstate sustained all-core throughput**.
- **Thermal throttling** once the chassis saturates.
- **Battery / power plan:** many laptops cap power on battery; Windows "Best power efficiency" modes and macOS Low Power Mode lower clocks and shift work to E-cores.
- **Wide-vector load:** heavy FMA/AVX/AMX code draws more current and may lower the all-core frequency further than scalar code.
- **Hybrid scheduling:** the OS may place threads on E-cores (half the vector throughput; no AVX-512 on any hybrid Intel part) or parked cores.
- **Shared memory:** integrated GPU or NPU work competes for the same DRAM bandwidth and power budget.

## What to do

1. **Benchmark both ways and say which:** short burst (first run, cold) and **sustained** (≥ 2–5 minutes, or until the numbers flatten); record AC/battery and power mode — [[tech-benchmarking-methodology-cpu]].
2. **Measure the actual clock:** Linux `turbostat` or `perf stat` (GHz), Windows Task Manager/HWiNFO, macOS `powermetrics` (needs sudo). Pass the measured all-core clock to `cpu_info.py --ghz` to get a realistic peak.
3. **Plug in, High-performance / Best performance mode**, on a hard surface; for repeatability let the machine cool between runs.
4. **Pin to P-cores and size the thread count** to what the sustained limit can feed; more threads at a lower clock can be slower than fewer at a higher clock for compute-bound kernels. Bandwidth-bound decode is less sensitive — [[pat-decode-gemv-memory-bound-cpu]].
5. **Don't overfit a kernel to a throttled number:** compare kernels in the same thermal state (alternate A/B/A/B runs).
6. On Linux: `powerprofilesctl set performance`, `cpupower frequency-set -g performance`, check `thermald`; RAPL limits are in `/sys/class/powercap/`.
7. Phones and SBCs (Raspberry Pi 5) throttle hard without cooling: report temperature and `vcgencmd get_throttled` on the Pi — [[hw-snapdragon-x-and-small-arm]].

Platform notes: [[hw-intel-core-client]] (PL1/PL2, hybrid), [[hw-apple-silicon]] (Low Power Mode, QoS classes).
