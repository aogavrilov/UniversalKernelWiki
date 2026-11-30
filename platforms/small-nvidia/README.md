> Platform `small-nvidia` (NVIDIA Pascal → Ada and consumer Blackwell) of **UniversalKernelWiki**. It was formerly distributed as SmallGPUKernelWiki. Stand-alone install instructions below are kept for reference; install the parent skill instead.

# SmallGPUKernelWiki — kernel optimization for "small" NVIDIA GPUs (Pascal → consumer Blackwell)

A Claude skill: searchable pages on writing and optimizing GPU kernels for NVIDIA cards that are **not** Hopper/datacenter Blackwell:

| Family | Compute capability | Cards |
|---|---|---|
| Pascal | SM60 / SM61 | Tesla P100; GTX 1050–1080 Ti, Titan X/Xp, Tesla P40, P4 |
| Volta | SM70 | Tesla V100, Titan V |
| Turing | SM75 | T4, RTX 2060–2080 Ti, Titan RTX, GTX 1650–1660 (no tensor cores) |
| Ampere | SM80 / SM86 | A100/A30 (reference); RTX 3050–3090 Ti, RTX A2000–A6000, A2, A10, A40, laptop RTX 30 (incl. RTX 3080 Laptop) |
| Ada | SM89 | RTX 4060–4090, RTX 6000 Ada, L4, L40, L40S, laptop RTX 40 |
| Blackwell (consumer) | SM120 | RTX 5050–5090, RTX PRO 6000 Blackwell |

Layout and tooling follow the idea of [KernelWiki](https://github.com/mit-han-lab/KernelWiki) (Hopper/Blackwell datacenter), but the content here is original.

> **Evidence boundaries.** This is a curated synthesis, **not** an audited PR corpus, and **no page was benchmarked on hardware**. Web-checked: CUDA 13 dropping Pascal/Volta; CUDA programming-guide limits for 7.5–12.x; compute capabilities of ~35 cards; Pascal SM60/SM61 differences; most SM counts. `data/gpu-specs.csv` has a `basis` column per row (web / mixed / knowledge); L2, power and boost clocks are not verified for every row. Lowest-confidence areas: SM120 FP4/TMA/cluster details, FP8 library APIs, Triton/FlashAttention version support. Every page declares `confidence` and `evidence_basis`; pages with `needs_verification: true` depend on library versions.

## Install

Claude Code (skill folder = repository root):

```
# macOS / Linux / WSL
mkdir -p ~/.claude/skills && cp -r SmallGPUKernelWiki ~/.claude/skills/SmallGPUKernelWiki
# or from the zip:
unzip SmallGPUKernelWiki.zip -d ~/.claude/skills/
```

Windows (PowerShell): copy the `SmallGPUKernelWiki` folder to `%USERPROFILE%\.claude\skills\`. Project-local: `<project>/.claude/skills/SmallGPUKernelWiki`.

Claude app: upload the zip as a skill (the zip root must contain the `SmallGPUKernelWiki/` folder with `SKILL.md`).

If you installed the earlier **LegacyKernelWiki** (V100/T4/RTX 3080 Laptop only), delete that folder: this skill supersedes it.

No dependencies: only the Python 3 standard library.

## Smoke test

```
cd ~/.claude/skills/SmallGPUKernelWiki
python3 scripts/validate.py
python3 scripts/gpu_info.py a6000
python3 scripts/query.py "double buffering" --arch T4
python3 scripts/get_page.py hw-arch-comparison
```

## Contents

- `data/gpu-specs.csv` + `scripts/gpu_info.py` — ~80 GPUs: SMs, cores, tensor cores, memory, bandwidth, L2, power, FP32 peak and ridge point.
- `wiki/hardware/` — family pages, feature matrix SM60→SM120, memory hierarchy, toolchain support, spec lookup.
- `wiki/techniques/` — tensor-core instructions per arch, ldmatrix/swizzle, pipelining with and without `cp.async`, CUDA-core paths (Pascal/GTX 16xx), FP16/bf16, INT8/INT4, FP8/FP4, attention, Triton, CUTLASS/CuTe, split-K, sparsity, profiling, benchmarking.
- `wiki/patterns/` — GEMM tile configs, softmax/LayerNorm, LLM decode GEMV, roofline budgets.
- `wiki/troubleshooting/` — arch mismatch, bf16, T4 throttling, laptop power/thermal, WSL2/Windows, FP16 NaN, low tensor-core utilization.
- `references/` — primer (topic map), schema, worked examples. `queries/` — auto-generated indices.
- `data/` — tag vocabulary and aliases (`P100`→`sm60`, `1080ti`→`sm61`, `V100`→`sm70`, `T4`→`sm75`, `3090`/`A6000`→`sm86`, `4090`/`L4`→`sm89`, `5090`→`sm120`, ...).

## Not covered

Maxwell and older, Jetson/embedded (Orin), Hopper (H100/H200) and datacenter Blackwell (B200), RTX 50-series laptop GPUs (not tabulated), multi-GPU/NVLink communication.

## Maintenance

```
python3 scripts/validate.py            # frontmatter, vocabulary, links
python3 scripts/generate_indices.py    # rebuild queries/*.md
```

Set `SMALLGPU_WIKI_ROOT` to relocate the scripts away from the skill directory. To add a GPU, append a row to `data/gpu-specs.csv` (the core count must equal SMs × lanes per SM for its architecture) and set `basis` honestly.
