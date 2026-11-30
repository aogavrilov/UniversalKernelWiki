---
id: tech-runtime-dispatch-and-multiversioning
type: technique
title: Runtime ISA dispatch — target_clones, manual resolvers, per-ISA translation units, XCR0 and AMX permission
architecture: [all]
tags: [dispatch, multiversioning, cpuid, portability, sigill, gcc, clang, msvc, march, highway, linux, windows, macos]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [ts-illegal-instruction-sigill, hw-cpu-toolchain-support, tech-autovectorization-and-compiler-flags, tech-portable-simd-highway, tech-amx-tiles, hw-identify-your-cpu, hw-isa-comparison]
---

# Runtime dispatch

One binary has to run on a Zen 3 laptop, a Sapphire Rapids server and (maybe) a Graviton; `-march=native` builds only run on CPUs at least as capable as the build machine and die with SIGILL elsewhere. Dispatch picks the best implementation **once**, at load or first call.

## 1. GCC/Clang `target_clones` (simplest; x86 with GCC/Clang on Linux via ELF ifunc, Clang also on macOS via a Mach-O resolver)

```cpp
__attribute__((target_clones("avx512f", "avx2", "default")))
void scale(float* a, int n, float k) { for (int i = 0; i < n; ++i) a[i] *= k; }
// build WITHOUT -march=: g++ -O3 dispatch_target_clones.cpp
```

The compiler emits `scale.avx512f`, `scale.avx2`, `scale.default` and an ifunc resolver; `nm -C` shows all of them (verified). Good for auto-vectorized loops; the clones differ only by what the compiler generates.

## 2. Manual resolver with per-function `target` (intrinsics)

```cpp
__attribute__((target("avx512f"))) static void kern_avx512(...) { /* _mm512 code */ }
__attribute__((target("avx2,fma"))) static void kern_avx2(...)   { /* _mm256 code */ }
static void kern_base(...) { /* scalar / SSE2 */ }

using Fn = void (*)(...);
static Fn resolve() {
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f")) return kern_avx512;
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return kern_avx2;
  return kern_base;
}
static const Fn kern = resolve();          // resolved once; the call is a plain indirect branch
```

`__builtin_cpu_supports` checks CPUID **and** that the OS enabled the register state (XCR0 for AVX/AVX-512). Rolling your own CPUID test without the `xgetbv` check is the classic way to crash on a hypervisor or old kernel.

## 3. One translation unit per ISA (the robust build-system way)

Compile `kernel_avx2.cpp` with `-mavx2 -mfma`, `kernel_avx512.cpp` with `-mavx512f -mavx512bw -mavx512vl`, `kernel_generic.cpp` with no flags, each exposing a function through a table; select at startup. Do **not** put shared `inline` functions or templates in headers included from different-flag translation units: the linker keeps **one** copy of an inline function, which may be the AVX-512 build — then the AVX2 path executes AVX-512 instructions on a CPU without them. Use `static`/anonymous namespaces or per-ISA namespaces. MSVC has no `target_clones`; it uses this method (`/arch:AVX2`, `/arch:AVX512` per file) plus manual resolution.

## 4. A library does it for you

Highway (`HWY_DYNAMIC_DISPATCH`), Eigen, oneDNN, OpenBLAS (`DYNAMIC_ARCH`), MKL, simdjson-style libraries. Highway verified in `examples/highway_dot.cpp`: one source, compiled per target, picked `AVX3_SPR` on the test machine — [[tech-portable-simd-highway]].

## What "supported" must also check

| Feature | CPU flag is not enough because… | Check |
|---|---|---|
| AVX / AVX2 / AVX-512 | OS must save the wider registers | `xgetbv` XCR0 bits (builtins do it); hypervisors can mask CPUID |
| AMX | process needs permission to use the tile state | CPU flag **and** `arch_prctl(ARCH_REQ_XCOMP_PERM, 18)` succeeding — [[tech-amx-tiles]] |
| AVX-512 on hybrid Intel | disabled by firmware/microcode; flag absent | do not assume from the family — [[ts-avx512-missing-on-hybrid-intel]] |
| Arm dotprod/i8mm/bf16/SVE | optional features, no `cpuid` instruction in EL0 | Linux `getauxval(AT_HWCAP/HWCAP2)`, macOS `sysctl hw.optional.arm.FEAT_*`, Windows `IsProcessorFeaturePresent` |
| SME | only usable in streaming mode, M4/M5 | `hw.optional.arm.FEAT_SME`; code in streaming functions — [[tech-arm-sme-streaming-mode]] |

```cpp
// Linux AArch64
#include <sys/auxv.h>
bool has_dotprod() { return getauxval(AT_HWCAP)  & HWCAP_ASIMDDP; }
bool has_i8mm()    { return getauxval(AT_HWCAP2) & HWCAP2_I8MM; }
bool has_sve()     { return getauxval(AT_HWCAP)  & HWCAP_SVE; }
```

AArch64 `target_clones`/function multiversioning is not yet as uniform as on x86 (GCC 13 rejects it, GCC 14 has beta FMV, Clang 18 silently emits no clones on aarch64-linux unless `--rtlib=compiler-rt`, Clang on Apple arm64 does emit them) — check your compiler version before relying on it; a manual `getauxval` resolver works everywhere.

## Practical rules

1. Dispatch at the **coarsest granularity** (a whole GEMM/softmax call), never per iteration.
2. Keep a portable baseline path; test it with the dispatch forced down (an env var like `MYLIB_ISA=avx2`) and run CI on each tier. A wiki tier you have not run is a tier you have not tested.
3. `-march=x86-64-v2/v3/v4` is a coarse baseline for the whole program: v3 = AVX2+FMA+BMI2 (2013+), v4 = AVX-512 F/BW/CD/DQ/VL (not Zen 3, not 12th-gen+ Intel client) — [[hw-cpu-toolchain-support]].
4. Emulators change the answer: under Rosetta 2 (historically no AVX) and Windows-on-Arm x64 emulation the CPU flags differ from the host — [[ts-x86-emulation-on-arm]].
5. SIGILL after deployment → [[ts-illegal-instruction-sigill]].
