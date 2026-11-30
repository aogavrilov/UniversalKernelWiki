---
id: ts-x86-emulation-on-arm
type: troubleshooting
title: x86 code running emulated on Arm — Rosetta 2, Windows Prism, Docker amd64
architecture: [arm-neon, arm-sme]
tags: [emulation, rosetta, windows, macos, apple-silicon, snapdragon, portability, sigill, avx2, avx512]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-apple-silicon, hw-snapdragon-x-and-small-arm, hw-cpu-toolchain-support, tech-runtime-dispatch-and-multiversioning, ts-illegal-instruction-sigill]
---

# x86 binaries on Arm machines

**Symptoms.** An x86-64 wheel, Docker image or `.exe` is 3–10x slower than expected on an M-series Mac or Snapdragon X laptop; a program reports the wrong CPU model; SIMD-heavy code crashes with an illegal instruction; `lscpu`/`sysctl` shows an x86 vendor on an Arm machine.

## What the emulators expose (web-checked)

| Emulator | AVX / AVX2 / FMA | AVX-512 | Notes |
|---|---|---|---|
| **Rosetta 2** (macOS, Apple Silicon) | not in early versions; **AVX and AVX2 supported in current macOS** (reported from macOS 15) | **no** (check `sysctl hw.optional.avx512f`) | translated apps run, kernel extensions and x86 VMs do not; Apple has announced that full Rosetta is available through macOS 27 (fall 2026); afterwards only a reduced subset for older games |
| **Windows Prism** (Windows 11 on Arm: Snapdragon X) | **AVX, AVX2, FMA, F16C, BMI exposed** in newer builds (announced in build 27744; generally rolled out to Windows 11 24H2+ on 5 Dec 2025, 32-bit apps opt in; Microsoft documents no AVX-512) | **no** | 64-bit x86 apps only; mainly a compatibility feature: Arm cores have 128-bit units, so 256-bit AVX operations are split — the speed effect is not documented |
| QEMU user-mode / Docker `--platform linux/amd64` on Arm hosts | depends on the emulator and version | usually no | use only for testing; slow |

## Diagnose

- macOS: `sysctl -n sysctl.proc_translated` prints 1 inside a Rosetta process; `file ./binary` shows `x86_64` vs `arm64`.
- Windows: Task Manager → Details → Architecture column (x64 = emulated, ARM64/ARM64EC = native); `IsWow64Process2`.
- Python: `platform.machine()` is `x86_64` in an emulated interpreter; a wheel tagged `macosx_x86_64` or `win_amd64` on an Arm laptop is emulated.
- Linux containers: `uname -m` inside the container.
- CPU feature checks inside emulation report the emulator's features, not the host's: under Rosetta, CPUID/sysctl may not advertise AVX/AVX2 even on macOS 15+ (the Go runtime special-cases it), so dispatchers often pick the SSE path — fine for correctness, slow for speed — [[tech-runtime-dispatch-and-multiversioning]].

## Fix

1. **Ship native `arm64` builds** (macOS: `-arch arm64`, universal binaries `-arch arm64 -arch x86_64`; Windows: native `ARM64` or `ARM64EC`; Linux containers: multi-arch images). Native NEON, dotprod and i8mm code is the whole point of these chips — [[hw-apple-silicon]], [[hw-snapdragon-x-and-small-arm]].
2. Install Arm wheels: NumPy, PyTorch, ONNX Runtime and llama.cpp provide `arm64`/`aarch64`/`win_arm64` builds; reinstall your environment natively, don't copy an x86 one.
3. If a dependency is x86-only, run just that dependency emulated in a **separate process**; Rosetta cannot mix x86 and arm64 code in one process.
4. Never assume AVX under emulation, and never assume AVX-512 — keep a baseline path (SSE4/AVX2).
5. Benchmark natively before drawing conclusions about the CPU: an emulated benchmark measures the emulator.
