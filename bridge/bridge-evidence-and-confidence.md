---
id: bridge-evidence-and-confidence
type: bridge
title: How much to trust a page — the three evidence regimes, their confidence scales, and how to cite across them
platforms: [hopper-blackwell, small-nvidia, cpu]
tags: [confidence, evidence, provenance, citation, needs-verification, performance-claims, benchmarking, trust]
confidence: high
evidence_basis: synthesis
see_also: [bridge-which-platform, bridge-roofline-across-platforms]
---

# Evidence regimes

The three wikis were built differently, so the same word ("high", "verified") does not mean the same thing. Read the regime before quoting a page.

| | `hopper-blackwell` | `small-nvidia` | `cpu` |
|---|---|---|---|
| Built from | ~990 retained sources (pull requests, docs, blog posts, contest artifacts); 37 verbatim code bundles; every performance claim carries six provenance fields (GPU, dtype, shape, metric, value, `source_id`) and each page lists its `sources:` | curated synthesis from NVIDIA documentation, web pages and background knowledge | curated synthesis from vendor manuals, compiler docs, web pages and background knowledge |
| Confidence field | `verified` > `source-reported` > `inferred` > `experimental` | `verified` / `high` / `medium` / `low` (no page uses `verified`) | `verified` / `high` / `medium` / `low` (no page uses `verified`) |
| What the top level means | `verified` needs ≥ 1 official document **and** ≥ 1 upstream code source (checked by the validator). Of the pages, 44 are `source-reported`, one (`lang-triton`) is `verified`, and the 7 `pattern-*` pages carry no confidence field | `high` = a well-established architecture fact (compute-capability tables, PTX ISA) or a claim web-checked against official docs; `verified` would additionally need a hardware test. `medium` / `low` and `needs_verification` pages are "check before relying on it" | `high` = a well-established ISA fact, a web check against official sources, and/or an `examples/` program that was run (x86 natively; Arm only under QEMU, so correctness only). `verified` would need the actual silicon (none available) |
| `evidence_basis` | – (sources are listed per page) | `knowledge`, `official-doc+knowledge`, `web-checked` (6 of the 23 `high` pages are `knowledge`-only) | same values (4 of the 23 `high` pages are `knowledge`-only) |
| Measured on hardware | numbers quoted from the sources, with the source's GPU, dtype and shape | **nothing was benchmarked** | 17 executed examples (x86 natively on one Sapphire-Rapids-class VM; Arm under QEMU, which checks results, not speed); no model-level number measured |
| Flag for "check first" | `inferred`, `experimental` | `needs_verification: true` (14 pages) | `needs_verification: true` (19 pages) |

## Rules for answering across platforms

1. **Name the platform and the id**, e.g. `cpu:tech-amx-tiles`, and give the page's confidence next to any hardware or performance claim. The id form `platform:id` works in `kw.py get`.
2. **Do not mix scales in one sentence.** "High confidence" from `small-nvidia` or `cpu` is the author's rating: it can rest on official docs, a web check or background knowledge alone, so read `evidence_basis` to tell which. "Source-reported" from `hopper-blackwell` is a claim made by a PR or article that the wiki retained — often for one kernel on one GPU.
3. **A performance number needs its context.** For `hopper-blackwell` the frontmatter `performance_claims` list gives GPU, dtype, shape, metric, value and `source_id`; quote all of them or none. For `small-nvidia` and `cpu` a throughput figure is a spec-derived bound (peak, ridge, decode ceiling — computed, not measured), a labelled measurement of the wiki's own test VM (`cpu` only), or a figure reported by a third party or a rule of thumb (for example the NEON-versus-SVE share or a copy-bandwidth rule); check the page's `evidence_basis` and say which kind you are quoting.
4. **Spec tables have a `basis` column** (`web` = fetched while writing; `mixed`; `knowledge` = recalled only) in `small-nvidia` and `cpu`. The datacenter table `data/dc-gpu-specs.csv` marks dense tensor peaks as NVIDIA's sparse figures ÷ 2 and leaves empty what NVIDIA does not publish (SM counts and L2 for several parts) — never fill a gap from memory. Cells filled from other sources (the B200 SM count comes from a third party) are flagged by the row's `basis`; every uncertain cell is listed in `data/dc-gpu-specs-sources.md`.
5. **Version-dependent claims get a version.** Library support (FlashInfer, vLLM, TensorRT-LLM, bitsandbytes, KleidiAI), compiler defaults, FP4 on consumer Blackwell: say "as of the page's sources; check the release you use".
6. **Say what is not covered** instead of extrapolating: AMD / Intel GPUs, Apple GPU, TPUs, Jetson, the Grace↔GPU link ([[bridge-grace-gpu-superchips]]), model-level quality of quantized formats.
7. **Computed beats recalled.** Ridge points, decode ceilings and crossover batch sizes come from `kw.py info` / `kw.py compare` so that CPU and GPU numbers use the same formulas — [[bridge-roofline-across-platforms]].

## Commands

```bash
python3 scripts/kw.py get hopper-blackwell:hw-nvfp4 --frontmatter-only   # confidence, sources, performance_claims
python3 scripts/kw.py query "ldmatrix" --platform small --compact        # confidence is printed next to every hit
python3 scripts/kw.py platforms                                          # one-line evidence summary per platform
python3 scripts/kw.py validate                                           # all validators + cross-platform link checks
```
