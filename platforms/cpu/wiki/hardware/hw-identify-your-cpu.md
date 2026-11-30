---
id: hw-identify-your-cpu
type: hardware
title: How to identify the CPU, its tier and cache/NUMA topology on Linux, macOS and Windows
architecture: [all]
tags: [cpuid, linux, macos, windows, wsl2, numa, cpu-specs, hybrid-cores]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [hw-isa-comparison, hw-cpu-spec-lookup, hw-cpu-toolchain-support, tech-threading-openmp-affinity-numa]
---

# Identify the machine first

Run the bundled detector (stdlib only), then look up the model:

```
python3 scripts/detect_cpu.py          # prints model, logical/physical cores, ISA flags, tier id
python3 scripts/cpu_info.py "9950x"    # specs, FP32 peak, ridge point
```

Manual commands:

| OS | Model and cores | Features | Caches / topology |
|---|---|---|---|
| Linux | `lscpu` | `grep -m1 -o -w -E 'avx2|avx512f|avx512_vnni|amx_tile|amx_int8|amx_bf16' /proc/cpuinfo`; Arm: `grep -m1 Features /proc/cpuinfo` (`asimddp`, `i8mm`, `bf16`, `sve`, `sve2`, `sme`) | `lscpu -C`, `lstopo` (hwloc), `numactl -H`, `getconf PAGESIZE`, `getconf LEVEL1_DCACHE_LINESIZE` |
| macOS | `sysctl -n machdep.cpu.brand_string`, `sysctl hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu` | `sysctl hw.optional \| grep -i arm` (`FEAT_DotProd`, `FEAT_I8MM`, `FEAT_BF16`, `FEAT_SME`) | `sysctl hw.cachelinesize hw.l1dcachesize hw.l2cachesize` (line size 128), `hw.pagesize` (16384) |
| Windows | `Get-CimInstance Win32_Processor \| Select Name,NumberOfCores,NumberOfLogicalProcessors,L2CacheSize,L3CacheSize,MaxClockSpeed` | Sysinternals `coreinfo -f`, CPU-Z, HWiNFO | `coreinfo -c -l -n` (cache, logical processors, NUMA); Task Manager shows sockets/cache |
| WSL2 | as Linux, but the VM may hide cores/features | compare with the Windows host | `nproc` can be lower than the host: `.wslconfig` `processors=` |

## Flag → tier mapping

| If the flags contain | Tier id | Typical machines |
|---|---|---|
| `avx2` + `fma`, no `avx512f` | `x86-avx2` | Zen 1–3, Intel 4th–14th gen client, Core Ultra 1/2/3 (no AVX-512) |
| `avx512f`, no `amx_tile` | `x86-avx512` | Zen 4/5, Skylake-X, Ice/Tiger/Rocket Lake, most Xeons before Sapphire Rapids |
| `amx_tile` (+ `amx_int8`/`amx_bf16`) | `x86-amx` | Sapphire/Emerald/Granite Rapids |
| `asimd` only (+ `asimddp`, `i8mm`, `bf16`) | `arm-neon` | Apple M1–M3, Graviton2, Altra, Snapdragon X, Raspberry Pi |
| `sve` / `sve2` | `arm-sve` | Graviton3/4/5, Grace, Cobalt |
| `sme` (macOS: `FEAT_SME`) | `arm-sme` | Apple M4 / M5 |

## Topology facts to record

1. Physical cores, logical processors, and whether SMT is enabled (`lscpu`: Thread(s) per core).
2. P/E core split on Intel hybrids and Apple (macOS exposes `hw.perflevelN`; Linux: `lscpu -e` shows different max MHz per CPU).
3. L3 domains: CCX/CCD groups on AMD (`lstopo`, `lscpu -C`), SNC/NPS NUMA nodes on servers.
4. Memory channels and speed: `sudo dmidecode -t memory` (Linux), Task Manager (Windows). Real bandwidth is often below spec if DIMMs sit in one channel.
5. Power state: laptop on battery, governor `powersave`, Windows power plan — [[ts-cpu-laptop-power-thermal]].

Record these in the benchmark report — [[tech-benchmarking-methodology-cpu]].
