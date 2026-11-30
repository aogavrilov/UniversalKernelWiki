# Page schema

Every page under `wiki/` starts with a frontmatter block (simple `key: value` or `key: [a, b]`; no nested YAML).

```
---
id: tech-amx-tiles                    # unique, kebab-case, equals file name stem
type: technique                       # hardware | technique | pattern | troubleshooting
title: Human readable title
architecture: [x86-amx]               # any of x86-avx2, x86-avx512, x86-amx, arm-neon, arm-sve, arm-sme, all
tags: [amx, bf16]                     # must exist in data/tags.txt
confidence: high                      # verified | high | medium | low
evidence_basis: official-doc+knowledge  # official-doc | official-doc+knowledge | web-checked | knowledge
needs_verification: true              # optional; present on pages whose claims are version-dependent or unconfirmed
see_also: [other-page-id]             # optional; ids must exist
---
```

## Architecture ids are ISA tiers

A tier says which is the **widest useful vector/matrix ISA** of the CPU, not the micro-architecture; family pages (`hw-*`) give the differences within a tier (Zen 4's 256-bit datapath vs Zen 5's 512-bit, Graviton3's 256-bit vs Graviton4's 128-bit SVE). `query.py --arch` accepts tier ids, short forms (`avx512`, `neon`, `sme`) and CPU aliases from `data/aliases.txt` (`zen4`, `14900k`, `m4`, `graviton3`, ...).

## Confidence

- **verified** — checked against the primary source *and* run on the actual hardware family it describes.
- **high** — well-established ISA/architecture facts, web-checked against official or primary sources, and/or backed by a program in `examples/` that was run on the relevant ISA (x86: natively on a Sapphire Rapids-class VM; Arm: under QEMU, correctness only).
- **medium** — plausible and commonly reported; numbers or behavior depend on the CPU SKU, software versions or sources not independently confirmed. Check before relying.
- **low** — uncertain, unreleased hardware or version-dependent; use as a lead for experiments.

`evidence_basis: knowledge` means the author wrote the page from background knowledge without a source check at the time. Only the `examples/` programs were executed; no page is `verified` for AMD, Apple, Graviton or Snapdragon silicon because none was available.

## Rules

- Link pages with `[[id]]`; `scripts/validate.py` checks links, ids, vocabulary and required fields.
- Technique and pattern pages should contain at least one code block.
- Hardware numbers: give the formula and the variant they apply to (boost vs base clock, P-core vs all cores, desktop vs mobile bin).
- CPU rows live in `data/cpu-specs.csv` (`fp32_flops_cycle` is per P-core; `basis` = web / mixed / knowledge); look them up with `scripts/cpu_info.py`.
- Put per-SKU numbers in the CSV, not in prose.
- Code claims should be backed by `examples/` and recorded in `examples/README.md`, with the machine they ran on.
- Add new tags to `data/tags.txt`, new synonyms to `data/aliases.txt`.
- Regenerate `queries/*.md` with `python3 scripts/generate_indices.py` after edits.
