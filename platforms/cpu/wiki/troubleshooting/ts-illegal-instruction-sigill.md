---
id: ts-illegal-instruction-sigill
type: troubleshooting
title: "Illegal instruction" (SIGILL / 0xC000001D) — the binary uses an ISA extension the CPU or OS does not provide
architecture: [all]
tags: [sigill, portability, march, dispatch, cpuid, amx, avx512, sve, sme, linux, windows, macos]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-runtime-dispatch-and-multiversioning, tech-amx-tiles, tech-arm-sme-streaming-mode, ts-avx512-missing-on-hybrid-intel, ts-x86-emulation-on-arm, hw-cpu-toolchain-support, hw-identify-your-cpu]
---

# SIGILL

**Symptom.** `Illegal instruction (core dumped)` (Linux/macOS, SIGILL), exit code `0xC000001D` / `STATUS_ILLEGAL_INSTRUCTION` (Windows), usually at start-up or on the first call into a SIMD kernel, on *some* machines only.

## Common causes

| Cause | Typical situation |
|---|---|
| Built with `-march=native` (or `-mavx512f`, `/arch:AVX512`) on a newer machine | CI/docker build on Sapphire Rapids, run on a Zen 3 laptop or on an Alder Lake CPU — [[hw-cpu-toolchain-support]] |
| AVX-512 on a **12th/13th/14th-gen or Core Ultra** Intel CPU | AVX-512 is absent on hybrid client parts — [[ts-avx512-missing-on-hybrid-intel]] |
| AMX instruction without the OS permission | CPU lists `amx_tile` but `arch_prctl(ARCH_REQ_XCOMP_PERM)` was not called, or a container/VM blocks it — [[tech-amx-tiles]] |
| Hypervisor masks CPUID features | cloud instance type without AVX-512 / AMX; old VM CPU model (`qemu64`, `kvm64`) |
| Inline function compiled in two translation units with different `-m` flags | linker keeps the AVX-512 copy, AVX2 path calls it — [[tech-runtime-dispatch-and-multiversioning]] |
| SVE/SVE2 binary on a machine without it | Apple M-series, Snapdragon X, Graviton2, Raspberry Pi |
| SME instruction outside streaming mode, or on M1–M3 | [[tech-arm-sme-streaming-mode]] |
| `dotprod`/`i8mm`/`bf16` assumed on an older Arm core | Raspberry Pi 4 (A72), Graviton2 (no i8mm/bf16) |
| Rosetta / Prism / emulator without the extension | AVX-512 in emulated x86 — [[ts-x86-emulation-on-arm]] |
| Prebuilt wheel/binary built for a newer baseline (x86-64-v3/v4) | old Xeon without AVX2 (pre-2013), v4 wheel on AMD Zen 3 |

## Find the instruction

```bash
dmesg | tail                                   # "traps: app[1234] trap invalid opcode ip:55d1c2a3 ... in app[...]" gives the address
gdb -batch -ex run -ex 'x/3i $pc' ./app        # the faulting instruction (vfmadd..., vpdpbusd, tdpbf16ps, ...)
objdump -d --no-show-raw-insn ./app | grep -m5 -E 'zmm|tdp|vpdpbusd|ptrue|smstart'       # which extensions the binary contains
readelf -A ./app                               # Arm: attributes of the build (arch, features)
```

Compare the instruction's extension with the machine's flags: `lscpu | grep -o -w -E 'avx2|avx512[a-z_0-9]*|amx[a-z_0-9]*|asimddp|i8mm|sve2?|sme'` — [[hw-identify-your-cpu]]. The repository tool `python3 scripts/detect_cpu.py` prints the tier.

## Fix

1. **Build for a baseline, dispatch up:** `-march=x86-64-v2` or `v3` (AVX2) for the whole program, and put AVX-512/AMX kernels in separately compiled files chosen at run time with `__builtin_cpu_supports` / `getauxval` — [[tech-runtime-dispatch-and-multiversioning]].
2. Never ship `-march=native`. Containers built in CI: pin explicit flags.
3. For AMX: call the permission syscall first and fall back if it fails.
4. Keep ISA-specific inline functions `static` or in per-ISA namespaces.
5. Add a smoke test per tier in CI (QEMU can emulate Arm SVE/SME for correctness; Intel SDE for AVX-512/AMX on any x86 machine) so the fallback path stays exercised.
6. If it only happens in a VM or container: compare `lscpu` flags inside and outside; ask for a newer CPU model/instance type or enable host-passthrough.
