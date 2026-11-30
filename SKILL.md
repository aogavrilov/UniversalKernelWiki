---
name: UniversalKernelWiki
description: Optimize compute kernels on NVIDIA Hopper/Blackwell, Pascal through Ampere/Ada/SM120, and x86-64/AArch64 CPUs; also audit GPU training code, configuration, and performance before a cluster launch. Use for supported hardware, kernel or training performance investigation, and pre-launch checks. Not for AMD/Intel GPUs, TPUs, NPUs, RISC-V, or distributed-system architecture.
argument-hint: "[target hardware + task, e.g. 'H100 FP8 GEMM'] | [platform:page-id] | [--platform cpu --tag vnni]"
allowed-tools: "Bash Read Grep Glob"
---

# UniversalKernelWiki — one skill, three kernel wikis

Three independent wikis kept intact under `platforms/`, a router that picks the right one from the hardware named in the question, and a small set of cross-platform (`bridge/`) pages. Everything is reached through one command: `python3 scripts/kw.py <command>` (run from the skill root, Python 3 standard library only; `PyYAML` is optional).

## Cluster training: pre-launch audit

Before a requested cluster training launch or training-performance review, read [references/cluster-training-preflight.md](references/cluster-training-preflight.md). Trace the actual entry point, overrides and checkpoint path, then audit the real training loop, configuration, resources and monitoring—not just model files or a smoke test. Use `python3 -B scripts/kw.py preflight PROJECT_ROOT --entry RELATIVE_SCRIPT --config RELATIVE_CONFIG` as a read-only aid when applicable; omit the selectors for a broader bounded search. Static findings are candidates, not proof of runtime execution, GPU type, performance, or correctness. Mark unexamined and runtime-only items unknown. Follow project/cluster rules; profiling, benchmarking, training, stopping or changing a job requires authorization. The 70% SM figure is a site requirement only where explicitly specified, not a universal hardware or correctness threshold.

| Platform id (alias) | Hardware | Pages | Built from |
|---|---|---|---|
| `hopper-blackwell` (`hb`) | Hopper SM90, datacenter Blackwell SM100 / SM103: H100, H200, H20, GH200, B200, B300, GB200, GB300 | 52 wiki pages + ~990 retained sources (PRs, docs, blogs, contest artifacts), 32 retained code bundles | audited PR corpus, upstream: mit-han-lab/KernelWiki |
| `small-nvidia` (`small`) | Pascal, Volta, Turing, Ampere (A100 to RTX 30), Ada, consumer / workstation Blackwell SM120; laptops | 42 pages + `data/gpu-specs.csv` (~80 cards) | curated synthesis, nothing benchmarked |
| `cpu` | x86-64: Zen 1-5, Intel Core / Xeon (AVX2, AVX-512, VNNI, AMX); AArch64: Apple M1-M5, Graviton, Neoverse, Grace, Snapdragon X, Raspberry Pi (NEON, SVE, SME) | 44 pages + `data/cpu-specs.csv` (65 CPUs) + 17 runnable examples | curated synthesis, partly executed |
| `bridge` | cross-platform: platform choice, roofline, decode ceilings, quantization, SIMT-SIMD map, GPU-CPU porting, Grace superchips, evidence rules | 8 pages | synthesis over the three wikis + computed values |

## Evidence boundaries (read this first)

- **The three wikis do not have the same evidence.** `hopper-blackwell` is traced to retained sources (`verified` > `source-reported` > `inferred` > `experimental`; performance claims carry GPU, dtype, shape, metric, value, `source_id`). `small-nvidia` and `cpu` are curated syntheses (`high` / `medium` / `low`, `evidence_basis`, `needs_verification`): **no GPU kernel was benchmarked** and no CPU number was measured on a model. In `cpu`, 17 programs were really run (x86 natively on one Sapphire Rapids-class VM; Arm under QEMU, correctness only); **nothing was run on AMD, Apple, Graviton or Snapdragon silicon**. Details and citation rules: `bridge-evidence-and-confidence`.
- **Spec tables are not equally firm.** Peaks are spec-sheet maxima at boost clocks and spec bandwidth; `basis` says `web` / `mixed` / `knowledge`. The datacenter table `data/dc-gpu-specs.csv` holds NVIDIA's published figures (dense tensor peaks = sparse ÷ 2); cells NVIDIA does not publish are empty, a few third-party or uncertain cells are listed in `data/dc-gpu-specs-sources.md`. Computed peaks and decode ceilings are upper bounds, not measurements; ridge points are thresholds. A datacenter FP32 figure marked `*` is NVIDIA's published number (the boost clock is not tabulated).
- **Lowest-confidence areas:** consumer Blackwell SM120 (FP4, FP8 library APIs), library and framework version support, per-microarchitecture CPU quirks, Strix Halo / Zen 6 / Nova Lake, SME on Apple M4, the Grace-GPU link (not covered at all). Measure on the actual device.
- Content is English. Translate the user's keywords to English before searching (`видеокарта` -> GPU, `процессор` -> CPU, `ядро` -> kernel); the router also knows a few Russian words.

## Step 0 — find the target

```bash
python3 scripts/kw.py where "<the user's question or device>"   # which platform(s), and which terms decided it
python3 scripts/kw.py detect                                    # nvidia-smi + CPU detection on THIS machine
python3 scripts/kw.py info 4090 h100 "epyc 9654"                # specs of devices from all three tables
```

If the hardware is unclear, ask or run `detect`. Ambiguous names ("Blackwell", A100, GH200, laptops) are explained in `bridge-which-platform`: the router picks the platform of the product and prints a note naming the other one; "Blackwell" alone searches both GPU platforms. Use `--platform all` when in doubt.

## Commands

| Command | What it does |
|---|---|
| `kw.py query "<keywords>" [--platform auto\|hb\|small\|cpu\|bridge\|all] [--arch <device>] [--type T] [--tag T] [--compact] [--limit N] [--strict]` | search; `auto` routes by hardware terms (and by `--arch`) and always adds matching bridge pages; `--arch` takes any device alias a platform knows (`B200`, `T4`, `4090`, `zen4`, `m4`, `graviton3`, cloud families such as `p4d`, `g5`, `c7g`); an unknown value is reported on stderr. A whole question is accepted: filler words and punctuation are dropped |
| `kw.py get <id>` / `<platform>:<id>` / `<path>` `[--frontmatter-only] [--body-only] [--follow] [--include-code]` | print a page (paths must lie inside the skill; an ambiguous name such as `README.md` needs a platform prefix); hb source ids (`pr-…`, `doc-…`, `blog-…`, `contest-…`) work too; `--follow` also shows linked or cited pages (not for bridge pages); `--include-code` prints the verbatim code bundle (hb only) |
| `kw.py grep "<regex>" [--platform …] [-i] [--context N] [--max-lines N]` | regex search over page bodies (hb always ignores case) |
| `kw.py info <device> …  [--mhz N] [--ghz N] [--model-gb N] [--per-name N]` | spec rows, FP32 peak, ridge point, bandwidth; `--model-gb` adds a decode-ceiling line per device (and says when the weights do not fit); `--mhz` recomputes the FP32 peak of GPU rows that tabulate FP32 cores, `--ghz` of CPU rows; bandwidth cannot be overridden |
| `kw.py compare <device> … [--model-gb N] [--per-name N]` | one table across GPUs and CPUs: bandwidth, FP32 peak and ridge, dense tensor peak and ridge (datacenter rows), decode tokens/s ceiling (`n/a (does not fit)` when the weights exceed device memory). One row per name (the best match); the other matches are listed |
| `kw.py platforms` | pages and evidence summary per platform |
| `kw.py index` / `validate` / `selftest` | maintenance: regenerate `data/page-index.json`, `queries/all-pages.md`, `queries/target-map.md`; validate the three wikis plus cross-links and the spec table; self-checks of routing and spec maths |

Notes: queries on `small-nvidia` and `cpu` AND their keywords (the router falls back to pages matching some words and says so; `--strict` disables that) — use 1–3 distinctive words. Text that starts with `-` (compiler flags such as `-O3`) goes after `--`, with the options first: `kw.py query --platform cpu -- -O3 vectorization`. A page id is unique across platforms; `platform:id` is always accepted. Each platform keeps its own scripts: `python3 platforms/<id>/scripts/query.py …` works directly, and `platforms/<id>/PLATFORM.md` is that wiki's native entry document (read it for deep work on one platform).

## Navigation by intent

1. **Hardware question** ("what can a T4 do?") -> `info`, then the family page (`hw-*`) of the routed platform.
2. **Write or optimize kernel X** -> `query "<topic>" --arch <device>`, start from `pat-*` / `pattern-*` pages, then `technique` / `tech-*` pages and `get`. `hopper-blackwell`: `kernel-*` pages link to the PR sources; three kernel pages and two technique pages also carry verbatim code bundles (`get … --include-code`).
3. **Slow, wrong or crashing** -> `query --type troubleshooting` (`ts-*`), the roofline (`bridge-roofline-across-platforms`), and the profiling pages of the platform.
4. **Compare devices / choose where to run** -> `compare …`, `bridge-roofline-across-platforms`, `bridge-llm-decode-bandwidth-ceiling`, `bridge-porting-between-gpu-and-cpu`.
5. **Datatype or quantization choice** -> `bridge-quantization-ladders`, then the platform pages it links.
6. **Grace + GPU module (GH200, GB200, GB300)** -> `bridge-grace-gpu-superchips` (GPU half = `hopper-blackwell`, CPU half = `cpu`).

Topic maps: `references/primer.md` (this skill), and each platform's own `references/primer.md`; worked command sequences: `references/examples.md`.

## Output contract

1. **State the target** — architecture and device (sm90 / sm100 / sm80 / sm86 / sm89 / sm120 …; ISA tier and CPU such as "x86-avx512, Zen 4") — and say so per device when advice differs. Use the platform that matches the silicon, not the topic's vocabulary.
2. **Cite page ids** as `platform:id` and give the page's confidence next to hardware or performance claims; say which statements are source-reported, curated, computed, or actually run. Never mix the confidence scales in one sentence.
3. **Never recommend an instruction or datatype the target lacks.** Examples: no `cp.async` before SM80; no bf16 / TF32 before SM80; no FP8 before SM89; no tensor cores on Pascal and GTX 16xx; no `tcgen05` / TMEM / wgmma on SM120; no TMA or wgmma on SM60-SM89 (TMA on SM120 is unverified in the wiki: check the PTX ISA); no AVX-512 on Intel Core 12th gen through Panther Lake (later parts: check `hw-isa-comparison`) or on Zen 1-3; no AMX outside Sapphire Rapids+ Xeons; no SVE on Apple Silicon or Snapdragon X1; SME on Apple M4 / M5 in streaming mode (Snapdragon X2: SME2 unconfirmed). Offer the nearest legal alternative (and a runtime-dispatch plan on CPUs).
4. **`hopper-blackwell` performance claims** are reported with all six fields: `gpu`, `dtype`, `shape`, `metric`, `value`, `source_id`. Call out `inferred` and `experimental` claims. Follow `sources:` to the PR or document.
5. **Use computed numbers from the tools**, not recalled ones: `info` / `compare` for peak, ridge, bandwidth and decode ceilings; label peaks and decode ceilings as upper bounds; recompute with a measured clock (`--mhz` for GPUs, `--ghz` for CPUs); for a measured bandwidth divide it by the model size by hand (no override exists).
6. **Give a measurement plan** (Nsight Compute metrics or a microbenchmark on GPUs; timing harness, `perf stat`, pinned threads on CPUs), with the clock and power state recorded; on Ada / SM120 use buffers larger than L2.
7. **Flag version-dependent claims** (Triton, FlashAttention / FlashInfer / vLLM / TensorRT-LLM support, FP4 libraries, PyTorch wheels, compiler defaults, oneDNN / KleidiAI / llama.cpp features) for verification against the installed version.
8. For intrinsics or CUDA code: give a scalar / double-precision reference test with awkward sizes (0, 1, 7, 33, 1003) and extreme inputs; never ship `-march=native` binaries.
9. **Say what is not covered** instead of extrapolating — see Scope.

## Scope

- First-class: CUDA C++, PTX, CuTe / CUTLASS, Triton, CuTe DSL (Hopper / Blackwell); CUDA C++, PTX, Triton, CUTLASS 2.x (small GPUs); C / C++ intrinsics, auto-vectorization, Highway, OpenMP (CPUs).
- Single-device kernel work and the cluster-training pre-launch audit described above. Out of scope: AMD / Intel / Apple GPUs and ANE, TPUs, NPUs and DSPs, Jetson-class modules, Maxwell and older GPUs, RISC-V, POWER, s390x, pre-AVX2 x86 and Armv7, unrelated host-side framework integration, distributed-system architecture (DeepEP, EPLB, DualPipe), the CPU-GPU link of superchips.
- The `hopper-blackwell` corpus also contains source pages about AMD GPUs and other repos' PRs (they are retained evidence, not guidance for AMD targets).

## Layout

```
SKILL.md                this file            README.md   install and maintenance
scripts/kw.py           router and CLI       data/       platforms.json, routing-terms.txt, dc-gpu-specs.csv(+sources), page-index.json
bridge/                 8 cross-platform pages
queries/                all-pages.md, target-map.md (generated)
references/             primer.md, examples.md
platforms/hopper-blackwell/   PLATFORM.md  wiki/ sources/ artifacts/ candidates/ audit/ queries/ scripts/ data/ references/   (upstream layout)
platforms/small-nvidia/       PLATFORM.md  wiki/ scripts/ data/gpu-specs.csv queries/ references/
platforms/cpu/                PLATFORM.md  wiki/ scripts/ data/cpu-specs.csv examples/ queries/ references/
```

After editing any page run `python3 scripts/kw.py index && python3 scripts/kw.py validate` (the platform validators run too; `validate --quick` skips them). Upstream refresh of `hopper-blackwell` is documented in `platforms/hopper-blackwell/MAINTAINER-NOTES.md`.
