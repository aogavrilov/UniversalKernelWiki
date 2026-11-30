# Page schema

Every page under `wiki/` starts with a frontmatter block (simple `key: value` or `key: [a, b]`; no nested YAML).

```
---
id: tech-cp-async-sm86                # unique, kebab-case, equals file name stem
type: technique                       # hardware | technique | pattern | troubleshooting
title: Human readable title
architecture: [sm86]                  # any of sm60, sm61, sm70, sm75, sm80, sm86, sm89, sm120, all
tags: [cp-async, pipelining]          # must exist in data/tags.txt
confidence: high                      # verified | high | medium | low
evidence_basis: official-doc+knowledge  # official-doc | official-doc+knowledge | web-checked | knowledge
needs_verification: true              # optional; present on pages whose claims are version-dependent
see_also: [other-page-id]             # optional; ids must exist
---
```

## Confidence

- **verified** — checked against official NVIDIA documentation or the primary source *and* tested on hardware.
- **high** — well-established architecture facts (compute-capability tables, PTX ISA) or web-checked against official docs.
- **medium** — plausible and commonly reported; numbers/behaviors depend on software versions or SKU. Check before relying.
- **low** — version-dependent or uncertain; use as a lead for experiments.

`evidence_basis: knowledge` means the author wrote the page from background knowledge without a source check at the time. No page in this repository is `verified` (no hardware benchmarks were run when it was created).

## Rules

- Link pages with `[[id]]`; `scripts/validate.py` checks links, ids, vocabulary and required fields.
- Technique and pattern pages should contain at least one code block.
- Hardware numbers: give the formula and say which variant (SXM2/PCIe, TGP) they apply to.
- GPU rows live in `data/gpu-specs.csv` (cores must equal SMs x lanes/SM; `basis` = web / mixed / knowledge); look them up with `scripts/gpu_info.py`.
- Add new tags to `data/tags.txt`, new synonyms to `data/aliases.txt`.
- Regenerate `queries/*.md` with `python3 scripts/generate_indices.py` after edits.
