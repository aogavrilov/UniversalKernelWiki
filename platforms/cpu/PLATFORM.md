> Part of **UniversalKernelWiki**, platform `cpu`. Commands in this document use paths relative to this directory: `python3 scripts/query.py …` means `python3 platforms/cpu/scripts/query.py …` from the skill root (or run it after `cd platforms/cpu`). From the skill root prefer `python3 scripts/kw.py …`, which routes between platforms; cross-platform guidance is in `bridge/`.

# CPUKernelWiki — kernel optimization for x86-64 and AArch64 CPUs

A structured, searchable set of pages on what current CPUs can do and how to write fast kernels for them, a spec table (`data/cpu-specs.csv`, 65 CPUs) with a peak/bandwidth calculator, a CPU detector, and a folder of small programs that were compiled and run to back the code in the pages. The skill root is the directory this file lives in; scripts resolve it automatically. (Companion to SmallGPUKernelWiki, same layout; the architecture ids here are ISA tiers instead of SM versions.)

## Evidence boundaries (read this first)

- This is a **curated synthesis, not an audited corpus**. Each page carries `confidence` (verified / high / medium / low) and `evidence_basis` (official-doc, official-doc+knowledge, web-checked, knowledge). Treat `medium`/`low` and `needs_verification: true` pages as "check before relying on it".
- **What was actually run** (`examples/`, `bash examples/run_examples.sh`): x86 programs ran natively on **one** Sapphire Rapids-class cloud VM (2 vCPUs, noisy ±30%; AVX2, AVX-512, VNNI, AMX) with GCC 13 / Clang 18. Arm programs (NEON, `sdot`/`smmla`, SVE at 128/256/512-bit, one SME `fmopa` tile) ran under **QEMU emulation: correctness only, no timing**. **Nothing was run on AMD, Apple, Graviton or Snapdragon silicon**; every statement about those CPUs comes from documentation, web sources or background knowledge and is labelled that way.
- Web-checked when written: Zen 5 datapath widths (Strix Point is 256-bit), Arrow Lake / hybrid Intel without AVX-512, Granite Rapids AMX-FP16, Neoverse SVE widths and Graviton generations, Apple M4/M5 SME (512-bit streaming vector length), Rosetta 2 and Windows Prism AVX/AVX2 exposure, Snapdragon X/X2 specs, many core counts and clocks. Rows in the spec table have a `basis` column (web / mixed / knowledge).
- Lowest-confidence areas: Strix Halo / Fire Range FP width, Graviton5 / Neoverse V3 SIMD details, Intel Nova Lake and AMD Zen 6 (unreleased when written), Snapdragon X2 SME, per-microarchitecture instruction quirks (`vpcompress` to memory on Zen 4, gather speed), SME unit sharing/transition costs on M4, and library version support (oneDNN, KleidiAI, llama.cpp).
- Peaks in the table are **spec-sheet maxima** (P-cores, boost clock, full FMA throughput). Sustained all-core clocks are lower, laptops throttle, and matrix units are not tabulated — **measure on the target**.

## When to engage

The target (or the machine at hand) is a CPU: Intel Core (Skylake → Panther Lake) or Xeon (Skylake-SP → Granite Rapids), AMD Ryzen/EPYC/Threadripper (Zen 1 → Zen 5), Apple M1–M5, AWS Graviton 2–5, Neoverse N1/N2/V1/V2/V3, NVIDIA Grace, Ampere Altra, Azure Cobalt, Snapdragon X, Raspberry Pi 4/5. If the CPU is unclear, run `python3 scripts/detect_cpu.py` (Linux/macOS/Windows, stdlib only) or ask for `lscpu` / `sysctl machdep.cpu` / `Get-CimInstance Win32_Processor` output.

## Navigation paths

1. **"What can this CPU do?"** → `python3 scripts/cpu_info.py "<model>"` (peak, ridge, bandwidth), then `hw-isa-comparison` and the family page: `hw-intel-core-client`, `hw-intel-xeon-avx512-amx`, `hw-amd-zen`, `hw-apple-silicon`, `hw-arm-neoverse-graviton`, `hw-snapdragon-x-and-small-arm`. Identification: `hw-identify-your-cpu`.
2. **"How do I write/optimize kernel X?"** → `python3 scripts/query.py "<topic>" --arch zen4`, then `get_page.py <id>`; start from `pat-*`; code in the pages is backed by `examples/`.
3. **"Why is it slow / wrong / crashing?"** → `python3 scripts/query.py --type troubleshooting`, `pat-roofline-and-bandwidth-budget-cpu`, `ts-slower-than-blas-library`.
4. **"Which instruction set / library works on this CPU?"** → `hw-isa-comparison`, `hw-cpu-toolchain-support`, `tech-runtime-dispatch-and-multiversioning`, `tech-libraries-and-when-not-to-write-kernels`.
5. **"LLM on CPU"** → `pat-decode-gemv-memory-bound-cpu` (+ `python3 scripts/cpu_info.py <cpu> --model-gb 4.5`), `tech-int8-vnni-dotprod-quantization`, `tech-bf16-fp16-mixed-precision-cpu`.
6. **"Laptop"** → `ts-cpu-laptop-power-thermal`, `tech-benchmarking-methodology-cpu`, `hw-intel-core-client` / `hw-apple-silicon` / `hw-snapdragon-x-and-small-arm`.

## Architecture ids (ISA tiers)

`x86-avx2` (Zen 1–3; Intel client Skylake → Panther Lake without AVX-512) · `x86-avx512` (Zen 4/5; Skylake-X; Ice/Tiger/Rocket Lake) · `x86-amx` (Sapphire/Emerald/Granite Rapids) · `arm-neon` (Apple M1–M3, Graviton2, Altra, Snapdragon X1, Raspberry Pi) · `arm-sve` (Graviton3/4/5, Grace, Snapdragon X2) · `arm-sme` (Apple M4/M5) · `all`. Query aliases work by CPU name: `--arch zen4`, `m4`, `graviton3`, `14900k`, `8480+`, `oryon`, `pi5`.

## Tools (run from the skill root; Python 3 standard library only)

```
python3 scripts/detect_cpu.py                          # model, cores, ISA flags, wiki tier of THIS machine
python3 scripts/cpu_info.py "Ryzen 9 7950X"            # specs, FP32 peak, ridge point, bandwidth per core (data/cpu-specs.csv)
python3 scripts/cpu_info.py "M4 Pro" --model-gb 4.5    # + bandwidth-bound decode ceiling in tokens/s
python3 scripts/cpu_info.py --arch sve --class server --compact
python3 scripts/query.py "int8 dot" --arch zen4        # aliases: zen4, 14900k, 8480+, m4, graviton3, oryon, pi5 ...
python3 scripts/query.py --tag vnni --type technique
python3 scripts/get_page.py tech-amx-tiles --follow-links
python3 scripts/grep_wiki.py "vpdpbusd" -i
python3 scripts/validate.py                            # frontmatter + link integrity + vocabulary
python3 scripts/generate_indices.py                    # regenerate queries/*.md
bash examples/run_examples.sh                          # build + run the verified programs this machine supports
```

## Output contract

1. **State the target tier and CPU** (for example "x86-avx512, Zen 4: AVX-512 on a 256-bit datapath"); if advice differs per CPU, say so per CPU.
2. **Cite page ids** and repeat a page's confidence when below `high`; say which results were *run* (`examples/`) and which are documentation or inference.
3. **Never recommend an instruction the target lacks** (see `hw-isa-comparison`): no AVX-512 on Intel Core 12th-gen and later (Alder Lake → Panther Lake) or on Zen 1–3; no AMX outside Sapphire Rapids+ Xeons (and it needs `arch_prctl` permission on Linux); no SVE on Apple Silicon or Snapdragon X1 (Oryon v1; X2 Elite adds SVE/SVE2); SME exists only on M4/M5-class cores and only in streaming mode; no `sdot` on Cortex-A72 (Pi 4); `i8mm`/`bf16` need Armv8.6 (M2+, Graviton3+, Oryon). Offer the nearest legal alternative and a runtime-dispatch plan.
4. **Give a measurement plan** (timing harness, `perf stat` events, the roofline from `cpu_info.py`), pin threads and report the clock/power state; remind that cloud vCPUs on x86 are hyperthreads.
5. **Flag version-dependent claims** (compiler support for new CPU names, Highway/oneDNN/KleidiAI/llama.cpp features, Rosetta/Prism capabilities, OS permission APIs) for verification against the installed version.
6. When writing intrinsics, give a scalar/double reference test with awkward sizes and extreme inputs, and never ship `-march=native` binaries.

## Scope rules

- First-class: C/C++ with intrinsics (`immintrin.h`, `arm_neon.h`, `arm_sve.h`, ACLE SME), compiler auto-vectorization, Highway, OpenMP. Mentioned only: BLAS/oneDNN/KleidiAI/XNNPACK as libraries, Python/NumPy bindings.
- Single-node CPU kernel work. Out of scope: GPUs/NPUs/DSPs, RISC-V, POWER, s390x, pre-AVX2 x86 and Armv7, distributed/MPI tuning, FPGA.
- English canonical content.

## Companion docs

`references/primer.md` (topic map), `references/schema.md` (frontmatter, confidence, vocabulary), `references/examples.md` (worked queries), `examples/README.md` (what was run and observed), `README.md` (install, maintenance).
