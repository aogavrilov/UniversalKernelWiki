---
id: hw-cpu-toolchain-support
type: hardware
title: Compiler flags, ISA baselines, feature detection and OS requirements (x86-64 and AArch64)
architecture: [all]
tags: [compiler-flags, march, cpuid, dispatch, gcc, clang, msvc, linux, windows, macos, portability, amx, avx512, sve, sme]
confidence: medium
evidence_basis: official-doc+knowledge
needs_verification: true
see_also: [hw-isa-comparison, hw-identify-your-cpu, tech-runtime-dispatch-and-multiversioning, tech-autovectorization-and-compiler-flags, ts-illegal-instruction-sigill]
---

# Toolchain and detection

## Choosing a baseline

| Goal | x86-64 (GCC / Clang) | AArch64 (GCC / Clang) |
|---|---|---|
| Runs on any 2013+ desktop/server | `-march=x86-64-v3` (AVX, AVX2, FMA, BMI1/2, F16C, LZCNT, MOVBE, XSAVE) | `-march=armv8.2-a+dotprod+fp16` (not Pi 4 / Cortex-A72) |
| AVX-512 machines only (Skylake-X, Zen 4/5, Xeon) | `-march=x86-64-v4` (F/BW/CD/DQ/VL) | – |
| Apple M2+ / Graviton3+ / Oryon | – | `-march=armv8.6-a+i8mm+bf16` |
| SVE2 machines (Graviton4/5, Grace) | – | `-march=armv9-a+sve2` (or `-mcpu=neoverse-v2`) |
| Tuned for the build machine only | `-march=native` | `-mcpu=native` |
| One micro-architecture | `-march=znver4`, `znver5`, `skylake-avx512`, `icelake-server`, `sapphirerapids`, `graniterapids`, `alderlake`, `arrowlake` | `-mcpu=neoverse-n1`, `neoverse-v1`, `neoverse-v2`, `cortex-a76`, `apple-m1` … `apple-m4` (Clang) |

Newer names (znver5, arrowlake, apple-m4, oryon-1) need recent compilers — if the compiler rejects the name, fall back to the tier flags above. Individual ISA flags: `-mavx2 -mfma -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavxvnni -mavx512bf16 -mavx512fp16 -mamx-tile -mamx-int8 -mamx-bf16`.

- GCC and Clang **prefer 256-bit vectors** for skylake-avx512, icelake and sapphirerapids (frequency and port concerns) but default to 512-bit for `znver4`/`znver5` (GCC ≥ 13). Test `-mprefer-vector-width=512` or `=256` (GCC/Clang) and compare — [[tech-autovectorization-and-compiler-flags]].
- MSVC: `/arch:AVX2`, `/arch:AVX512`; ARM64: `/arch:armv8.2` and newer. Intel oneAPI: `-xHost`, `-qopt-zmm-usage=high`.
- `-mtune=<cpu>` changes scheduling only; `-march` changes the instruction set and can raise SIGILL on older CPUs — [[ts-illegal-instruction-sigill]].
- Apple Clang targets `arm64`; `-mcpu=apple-m1` etc. are accepted; there is no AVX in `arm64` builds. Build `-arch arm64 -arch x86_64` universal binaries for Rosetta compatibility; the x86_64 slice may see AVX/AVX2 under recent Rosetta but never AVX-512, so dispatch on `sysctl`/CPUID results rather than assuming — [[ts-x86-emulation-on-arm]].

## Detecting features at run time

Always check **OS state support**, not just CPUID bits: AVX needs XCR0 bits 1–2, AVX-512 needs bits 5–7, AMX tile state bits 17–18 (`xgetbv`).

```cpp
// x86 (GCC/Clang): CPUID + XCR0 aware
#include <immintrin.h>
bool has_avx2() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }
bool has_avx512() { return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl"); }
bool has_amx() { return __builtin_cpu_supports("amx-tile") && __builtin_cpu_supports("amx-int8"); }   // newer GCC/Clang

// Linux AMX needs a per-process permission request (kernel 5.16+) before the first tile instruction:
#include <sys/syscall.h>
#include <unistd.h>
static bool request_amx() { return syscall(SYS_arch_prctl, 0x1023 /*ARCH_REQ_XCOMP_PERM*/, 18 /*XFEATURE_XTILEDATA*/) == 0; }
```

```cpp
// AArch64 Linux
#include <sys/auxv.h>
#include <asm/hwcap.h>
bool has_dotprod() { return getauxval(AT_HWCAP) & HWCAP_ASIMDDP; }
bool has_i8mm()    { return getauxval(AT_HWCAP2) & HWCAP2_I8MM; }
bool has_bf16()    { return getauxval(AT_HWCAP2) & HWCAP2_BF16; }
bool has_sve()     { return getauxval(AT_HWCAP) & HWCAP_SVE; }
// macOS: sysctlbyname("hw.optional.arm.FEAT_DotProd" / "FEAT_I8MM" / "FEAT_BF16" / "FEAT_SME" ...)
// Windows ARM64: IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)
```

Framework switches for A/B testing a code path (names may change by version): `ATEN_CPU_CAPABILITY=avx2` (PyTorch), `DNNL_MAX_CPU_ISA=AVX2` and `ONEDNN_VERBOSE=1` (oneDNN), `MKL_ENABLE_INSTRUCTIONS=AVX2` (MKL), `NPY_DISABLE_CPU_FEATURES` (NumPy), `OPENBLAS_CORETYPE=Haswell`.

## OS and virtualization requirements

- AVX-512 and AMX need OS support for the extended register state; AMX also needs the permission call above. Hypervisors may mask features (cloud instance types, WSL2 usually passes them through) — compare `lscpu` flags inside the VM — [[hw-identify-your-cpu]].
- Windows 11 on Arm: the Prism emulator now exposes AVX, AVX2, FMA, BMI, F16C to emulated x64 apps (announced in Insider build 27744; generally rolled out to Windows 11 24H2+ on 5 Dec 2025; Microsoft documents no AVX-512). It is slower than native NEON; ship arm64 builds — [[ts-x86-emulation-on-arm]].
- Linux Arm kernels differ in base page size (4/16/64 KB); Apple Silicon uses 16 KB — [[hw-cpu-memory-hierarchy]].
