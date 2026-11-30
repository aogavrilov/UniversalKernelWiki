---
id: ts-avx512-missing-on-hybrid-intel
type: troubleshooting
title: "AVX-512 not available" on Intel Core — Alder/Raptor/Meteor/Arrow/Lunar Lake and Panther Lake have none
architecture: [x86-avx2, x86-avx512]
tags: [avx512, avx2, avx-vnni, hybrid-cores, intel-core, portability, sigill, dispatch, zen]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-intel-core-client, hw-amd-zen, hw-isa-comparison, ts-illegal-instruction-sigill, tech-runtime-dispatch-and-multiversioning, tech-int8-vnni-dotprod-quantization]
---

# AVX-512 missing on hybrid Intel client CPUs

**Symptom.** A binary or library that was fast on a server (or on an 11th-gen/Zen 4 machine) reports "AVX-512 not supported", falls back to AVX2, or crashes with SIGILL on a new Intel desktop or laptop; `lscpu` shows `avx2`, `avx_vnni` but no `avx512*`.

## Facts (web-checked where marked)

- **Alder Lake (12th gen), Raptor Lake (13th/14th), Meteor Lake, Arrow Lake, Lunar Lake: no AVX-512.** The P-cores physically contain AVX-512, but the E-cores do not and the OS scheduler cannot migrate a thread mid-instruction-set, so Intel disabled it for the hybrid parts; some early Alder Lake BIOS options that enabled it with E-cores off were removed by microcode updates.
- What these CPUs have instead: AVX2 + FMA, **AVX-VNNI** (256-bit int8 dot, `vpdpbusd` on ymm), AVX-IFMA and newer integer extensions on Arrow Lake — see [[hw-intel-core-client]].
- Consumer AVX-512 today means **AMD Zen 4 / Zen 5** (Ryzen 7000/9000, Ryzen AI), or Intel Ice/Tiger/Rocket Lake (older, one 512-bit FMA unit) — [[hw-amd-zen]]. Intel's server line (Xeon) keeps AVX-512 and AMX.
- Intel has announced the AVX10 family; the AVX10 spec v3.0 (March 2025) made 512-bit support mandatory rather than 256-bit only, and Nova Lake is reported from Linux patches to bring 512-bit execution to P- and E-cores — unconfirmed, treat as unverified.

## What to do

1. **Detect at run time**; do not infer from the marketing name. `lscpu`, `cpuid`, or `python3 scripts/detect_cpu.py` — [[hw-identify-your-cpu]]. Use `__builtin_cpu_supports("avx512f")` in code.
2. **Provide an AVX2 + AVX-VNNI path** for client Intel and Zen 1–3. Compile it with `-mavx2 -mfma -mavxvnni`; the int8 inner loop becomes `_mm256_dpbusd_avx_epi32` — [[tech-int8-vnni-dotprod-quantization]].
3. **Pin the toolchain flags**: `-march=native` on a 12th-gen+ Intel gives AVX2-only binaries (fine locally), `-march=skylake-avx512` binaries crash there — [[ts-illegal-instruction-sigill]].
4. If the kernel needs AVX-512 (masks, 32 registers, `vpermt2`, VNNI-512, bf16): target AMD Zen 4/5 desktops or Xeon instances; on cloud x86 check the instance family's CPU model first.
5. Do not expect AVX-512 emulation anywhere to be fast.
6. Throughput expectations: AVX2 peak is 32 FP32 FLOP/cycle per P-core on these parts, the same as Zen 4 with AVX-512 (double-pumped), so kernels ported to AVX2 lose instruction-level convenience (masks, registers), not necessarily FLOP/s — [[hw-isa-comparison]].
