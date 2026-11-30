> Platform `cpu` (x86-64 AVX2/AVX-512/AMX and AArch64 NEON/SVE/SME) of **UniversalKernelWiki**. It was formerly distributed as CPUKernelWiki. Stand-alone install instructions below are kept for reference; install the parent skill instead.

# CPUKernelWiki — kernel optimization for x86-64 and AArch64 CPUs

A Claude skill: searchable pages on writing and optimizing CPU compute kernels (SIMD, GEMM micro-kernels, int8/bf16 inference, elementwise/softmax, threading and memory behavior), organized by **ISA tier** so a query for a CPU lands on pages that apply to it:

| Tier id | Instruction sets | CPUs |
|---|---|---|
| `x86-avx2` | AVX2 + FMA (+ AVX-VNNI on newer parts) | AMD Zen 1–3; Intel Core Skylake → Panther Lake (12th gen and later hybrids have **no** AVX-512) |
| `x86-avx512` | AVX-512 (VNNI, BF16 on newer) | AMD Zen 4/5 (Ryzen 7000/9000, EPYC 9004/9005); Skylake-X, Ice/Tiger/Rocket Lake |
| `x86-amx` | AVX-512 + AMX tiles (+ FP16) | Xeon Sapphire / Emerald / Granite Rapids |
| `arm-neon` | NEON (+ dotprod, i8mm, bf16, fp16 by core) | Apple M1–M3, Graviton2, Ampere Altra, Snapdragon X1 (Oryon v1), Raspberry Pi 4/5 |
| `arm-sve` | SVE / SVE2 | AWS Graviton3/4/5, Neoverse V1/V2/V3/N2, NVIDIA Grace, Azure Cobalt, Snapdragon X2 (Oryon gen 3) |
| `arm-sme` | NEON + SME (streaming mode) | Apple M4 / M5 |

Layout and tooling follow the same design as SmallGPUKernelWiki and the idea of [KernelWiki](https://github.com/mit-han-lab/KernelWiki); the content is original.

> **Evidence boundaries.** A curated synthesis, **not** an audited corpus. The `examples/` programs back the code snippets: x86 ones ran **natively on one Sapphire Rapids-class VM** (noisy, ±30%); Arm ones ran under **QEMU (correctness only)**; **nothing was run on AMD, Apple, Graviton or Snapdragon hardware**. Spec rows have a `basis` column (web / mixed / knowledge). Lowest-confidence areas: Strix Halo / Fire Range FP width, Graviton5 / Neoverse V3 details, unreleased CPUs (Nova Lake, Zen 6), Snapdragon X2 SME, per-microarchitecture instruction quirks, library version support. Every page declares `confidence` and `evidence_basis`; pages with `needs_verification: true` depend on versions or unverified sources.

## Install

Claude Code (skill folder = repository root):

```
# macOS / Linux / WSL
mkdir -p ~/.claude/skills && cp -r CPUKernelWiki ~/.claude/skills/CPUKernelWiki
# or from the zip:
unzip CPUKernelWiki.zip -d ~/.claude/skills/
```

Windows (PowerShell): copy the `CPUKernelWiki` folder to `%USERPROFILE%\.claude\skills\`. Project-local: `<project>/.claude/skills/CPUKernelWiki`.

Claude app: upload the zip as a skill (the zip root must contain the `CPUKernelWiki/` folder with `SKILL.md`).

No dependencies: only the Python 3 standard library (the examples need a C/C++ compiler; Highway example needs `libhwy-dev`; the Arm-under-QEMU examples need `aarch64-linux-gnu-gcc` and `qemu-aarch64`).

## Smoke test

```
cd ~/.claude/skills/CPUKernelWiki
python3 scripts/validate.py
python3 scripts/detect_cpu.py
python3 scripts/cpu_info.py "Ryzen 9 7950X"
python3 scripts/query.py "int8 dot" --arch zen4
python3 scripts/get_page.py hw-isa-comparison
bash examples/run_examples.sh        # builds and runs what this machine supports
```

## Contents (44 pages)

- `data/cpu-specs.csv` + `scripts/cpu_info.py` — 65 CPUs: cores, clocks, FP32 FLOP/cycle, caches, memory, bandwidth, computed FP32 peak, ridge point and decode ceiling.
- `scripts/detect_cpu.py` — identifies the machine you are on (Linux, macOS, Windows) and the wiki tier.
- `wiki/hardware/` (11) — ISA feature matrix, Intel client/Xeon, AMD Zen, Apple Silicon, Neoverse/Graviton, Snapdragon X and small Arm, memory hierarchy, toolchain support, CPU identification, spec lookup.
- `wiki/techniques/` (18) — intrinsics side by side, BLIS-style GEMM, cache blocking, int8/VNNI/dotprod, AMX, SME, SVE, runtime dispatch, auto-vectorization and flags, threading/NUMA, prefetch/NT stores/huge pages, reductions and numerics, softmax/exp fusion, bf16/fp16, Highway, libraries, benchmarking, profiling.
- `wiki/patterns/` (4) — GEMM tile configs per ISA, CPU roofline, LLM decode bandwidth ceilings, int8 matmul with zero points.
- `wiki/troubleshooting/` (11) — SIGILL, AVX-512 missing on hybrid Intel, x86 emulation on Arm, false sharing, denormals, NUMA/CCD misplacement, accumulator spills, `maddubs` saturation, slower-than-BLAS checklist, oversubscription, laptop power/thermal.
- `examples/` — 17 programs and a runner; `examples/README.md` lists what each one checks and the numbers observed.
- `references/` — primer (topic map), schema, worked examples. `queries/` — auto-generated indices.
- `data/` — tag vocabulary and aliases (`zen4`, `14900k`, `8480+`, `m4`, `graviton3`, `oryon`, `pi5`, ...).

## Not covered

RISC-V, POWER, s390x, pre-AVX2 x86, Armv7, GPUs/NPUs, Intel Nova Lake and AMD Zen 6 (unreleased when written), Apple's undocumented pre-SME AMX instructions, distributed/MPI tuning.

## Maintenance

Add new tags to `data/tags.txt` and synonyms to `data/aliases.txt`, new CPUs to `data/cpu-specs.csv` (with `basis`), run `python3 scripts/validate.py` and `python3 scripts/generate_indices.py`. Put a runnable example in `examples/` for any new code claim and register it in `examples/README.md` and `run_examples.sh`.
