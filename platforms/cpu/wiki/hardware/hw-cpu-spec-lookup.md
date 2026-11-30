---
id: hw-cpu-spec-lookup
type: hardware
title: Per-CPU spec table (data/cpu-specs.csv) and the cpu_info.py lookup tool
architecture: [all]
tags: [cpu-specs, roofline, bandwidth, feature-matrix]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-isa-comparison, pat-roofline-and-bandwidth-budget-cpu, pat-decode-gemv-memory-bound-cpu, hw-identify-your-cpu]
---

# Spec table

`data/cpu-specs.csv` has about 65 CPUs: AMD Zen 1–5 desktop, laptop, EPYC and Threadripper; Intel Skylake client through Panther Lake and Skylake-SP through Granite Rapids; Apple M1–M5 families; Graviton 2–5, Grace, Altra; Snapdragon X; Raspberry Pi 4/5. Columns: cores (P and E), threads, FP32 FLOP/cycle per P-core, L1D, L2 per core, L3/SLC, memory type/channels/bandwidth, base/boost GHz, TDP, `basis`, notes.

```
python3 scripts/cpu_info.py 9950x                      # full record + FP32 peak + ridge point
python3 scripts/cpu_info.py "m4 max" graviton4 --compact
python3 scripts/cpu_info.py --arch amx --class server  # filter by tier or class
python3 scripts/cpu_info.py "285k" --ghz 4.8           # use your measured clock
python3 scripts/cpu_info.py "m4 pro" --model-gb 4.5    # decode ceiling for a 4.5 GB model
```

## Formulas

- `FP32 peak (GFLOPS) = P_cores x FP32_FLOP_per_cycle x GHz`, where FLOP/cycle = FMA pipes x lanes x 2 (e.g. 2 x 8 x 2 = 32 for AVX2 with two FMA ports; 2 x 16 x 2 = 64 for two 512-bit units; 4 x 4 x 2 = 32 for Apple/Oryon NEON).
- `Ridge point (FLOP/B) = peak GFLOPS / memory bandwidth GB/s` — [[pat-roofline-and-bandwidth-budget-cpu]].
- `Decode ceiling (tokens/s) = bandwidth / bytes of weights read per token` — [[pat-decode-gemv-memory-bound-cpu]].
- Bandwidth: `channels x 8 B x MT/s` for DDR; `bus bits / 8 x MT/s` for LPDDR/Apple.

## How far to trust it

- `basis` per row: **web** (cores, clocks, bandwidth or caches taken from a fetched page), **mixed**, **knowledge** (background knowledge only). Verify before quoting numbers externally.
- Boost clocks are single-core/short-burst figures. Sustained all-core clocks under AVX-512 or heavy load are lower; laptops are limited by power, not by the table. Always override with `--ghz` from a measurement.
- E-cores and LP-E cores are excluded from the FP32 peak; matrix units (AMX, SME, i8mm) are deliberately not tabulated — measure a large GEMM.
- Graviton5 SIMD details (Neoverse V3 is documented at 32 FP32 FLOP/cycle) and Strix Halo / Fire Range FP width are **not verified**; Strix Point is 32 FLOP/cycle (256-bit FP pipes). Apple M5 clocks are not tabulated. Zen 6 and Intel Nova Lake are not in the table (not yet released at the time of writing, per the pages fetched).
- To add a CPU: append a row (cores must be consistent with `threads`; use semicolons rather than commas inside `notes`) and keep `arch` one of the six tier ids.
