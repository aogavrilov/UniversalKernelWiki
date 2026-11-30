# UniversalKernelWiki

**One practical entry point for NVIDIA kernel work and CPU vectorization.**

UniversalKernelWiki brings together three specialist wikis, routes a question to the right material and adds cross-platform guidance where it helps. Use it to find architecture-aware optimization patterns, look up hardware context, or perform a read-only pre-launch review of GPU-training code.

![Hardware-aware routing and training preflight](assets/overview.svg)

**[Get started](#start-here)** · **[CLI examples](#explore-with-kwpy)** · **[Evidence boundaries](#evidence-is-part-of-the-interface)** · **[Provenance](#provenance-and-licensing)**

## What it covers

| Area | Platforms | What you get |
| --- | --- | --- |
| NVIDIA data-center GPUs | Hopper SM90; data-center Blackwell SM100 / SM103 | H100, H200, H20, GH200, B200, B300, GB200, GB300 guidance, plus an audited retained-source corpus |
| NVIDIA smaller and client GPUs | Pascal through Ada; consumer/workstation Blackwell SM120 | P100, V100, T4, A100, L4, RTX 20/30/40/50 series, and laptops |
| CPUs | x86-64 and AArch64 | AVX2, AVX-512, VNNI, AMX, NEON, SVE, and SME material for Intel, AMD, Apple, Arm/Neoverse, Graviton, Grace, Snapdragon X, and Raspberry Pi families |
| Shared decision support | GPU and CPU | Platform selection, rooflines, decode ceilings, quantization, SIMT-to-SIMD translation, porting, and Grace-superchip context |

The command-line router is deliberately small: it selects likely platform pages, searches them, reads a page safely from inside the skill tree, and queries the included specification tables. The root [SKILL.md](SKILL.md) is the agent-facing entry point.

## Start here

Clone the complete repository; the skill needs its bundled wikis and scripts:

```bash
git clone https://github.com/aogavrilov/UniversalKernelWiki.git
cd UniversalKernelWiki
python3 scripts/kw.py where "A100 training performance"
```

### Codex

1. Copy the complete repository directory into a configured Codex skill directory, for example `~/.agents/skills/UniversalKernelWiki/`. Use the skill directory configured in your environment if it differs.
2. Keep the directory layout intact—`SKILL.md`, `scripts/`, `platforms/`, `bridge/`, `data/`, and `references/` are all part of the skill.
3. Ask a hardware-specific question, for example: “How should I approach FP8 GEMM on H100?” The skill routes the request before recommending a technique.

### Claude Code

1. Copy the complete directory to `~/.claude/skills/UniversalKernelWiki/`, or to `.claude/skills/UniversalKernelWiki/` inside a project.
2. Keep `SKILL.md` at the directory root. Hosted upload limits may differ from local installation; this repository contains a large source corpus.

### Requirements

The top-level CLI uses the Python standard library. Python 3.9 or newer is required. PyYAML is optional: the repository includes a pure-Python YAML implementation for the Hopper/Blackwell tooling and training preflight.

On macOS or Linux:

```bash
cd UniversalKernelWiki
python3 scripts/kw.py where "FP8 GEMM on H100"
```

On Windows PowerShell:

```powershell
Set-Location .\UniversalKernelWiki
python .\scripts\kw.py where "FP8 GEMM on H100"
```

## Explore with `kw.py`

Run these commands from the repository root. The examples below are actual CLI subcommands.

```bash
# Explain which platform(s) answer a hardware question and why.
python3 scripts/kw.py where "FP8 GEMM on H100"

# Search routed material; --arch accepts product and architecture aliases.
python3 scripts/kw.py query "double buffering" --arch T4 --compact

# Read a page by platform-qualified id.
python3 scripts/kw.py get hopper-blackwell:hw-tma --frontmatter-only

# Statically inspect selected project files without importing or executing them.
python3 -B scripts/kw.py preflight PROJECT_ROOT --entry train.py --config configs/train.yaml
```

`query` accepts a complete question, but one to three distinctive English terms generally produce the clearest results. `get` only resolves paths inside the skill tree. For a compiler flag that begins with `-`, put options first and the text after `--`:

```bash
python3 scripts/kw.py query --platform cpu -- -O3 vectorization
```

Useful follow-ons include `info`, `compare`, `detect`, `selftest`, and `validate`. See [SKILL.md](SKILL.md) for the full command reference and [references/cluster-training-preflight.md](references/cluster-training-preflight.md) for the training-review procedure.

## Evidence is part of the interface

The three wikis have intentionally different evidence models. Treat the labels as part of every answer:

- **Hopper/Blackwell** material is tied to retained sources and labels claims as verified, source-reported, inferred, or experimental.
- **Small NVIDIA GPUs** and **CPU** material are curated syntheses with confidence and verification fields. The small-GPU corpus contains no locally benchmarked GPU kernel results.
- CPU runnable examples have limited execution scope; they do not establish performance on every listed CPU family.
- Specification-table peaks, ridge points, and decode ceilings are computed or published upper bounds—not measured application performance.

The `preflight` command is a read-only, heuristic static audit. It does not import or run project code, and it cannot prove the executed branch, effective overrides, GPU type, memory fit, correctness, throughput, or policy compliance. Unsupported or unparsed input is unknown, not a pass.

Likewise, any “70% SM” threshold is a site-specific requirement only when a site explicitly defines it. It is not a universal utilization target or a correctness criterion.

## Scope boundaries

First-class topics are single-device CUDA/PTX/CUTLASS/CuTe/Triton work for the supported NVIDIA architectures and CPU intrinsics, auto-vectorization, Highway, and OpenMP for the supported CPU families. Cluster-training preflight is included as a static aid, not a job launcher or profiler.

It does not provide operational guidance for AMD or Intel GPUs, Apple GPUs or ANE, TPUs, NPUs, DSPs, Jetson-class modules, Maxwell-and-earlier GPUs, RISC-V, POWER, s390x, pre-AVX2 x86, Armv7, distributed-system architecture, or the Grace–GPU link itself. Verify library/framework-version claims against the installed version and measure on the actual device.

## Provenance and licensing

Original UniversalKernelWiki material is available under the [MIT license](LICENSE). The `platforms/hopper-blackwell/` corpus includes upstream material from [mit-han-lab/KernelWiki](https://github.com/mit-han-lab/KernelWiki) and retains its [MIT license](platforms/hopper-blackwell/LICENSE). Bundled dependencies and retained third-party code have their own [licenses and notices](THIRD_PARTY_LICENSES/README.md) and upstream provenance; their terms continue to apply.

This public edition omits the retained CUTLASS code bundles for PRs [2750](https://github.com/NVIDIA/cutlass/pull/2750), [3021](https://github.com/NVIDIA/cutlass/pull/3021), [3091](https://github.com/NVIDIA/cutlass/pull/3091), [3106](https://github.com/NVIDIA/cutlass/pull/3106) and [3130](https://github.com/NVIDIA/cutlass/pull/3130), because they contain files marked `LicenseRef-NvidiaProprietary`. Their source summaries and upstream links remain available; the omitted code is not included in this repository.

## Maintenance

After changing wiki content, regenerate the combined index and validate it:

```bash
python3 scripts/kw.py index
python3 scripts/kw.py validate
python3 scripts/kw.py selftest
```

`validate --quick` skips platform validators. The full command is the better integrity check before publishing a content change.
