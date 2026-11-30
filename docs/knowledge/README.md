# UniversalKernelWiki knowledge

- [Cluster training preflight](../../references/cluster-training-preflight.md): current audit procedure, evidence limits and primary references. It covers actual entry points and config overrides, batch/accumulation, precision, compilation, host synchronizations, scheduler constraints, telemetry, reproducibility and checkpoint semantics.
- `scripts/kw.py preflight` delegates to the offline static inspector. Treat its output as a lead with explicit unknowns, not evidence that code ran or met an SM threshold. The A100 discovery entry is `small-nvidia:ts-a100-training-low-utilization`.
- The `small-nvidia` evidence remains curated, without a hardware benchmark for a student's model. Preserve platform-specific scope and confidence when adding guidance. Updated 2026-12-01.
- Public edition: five CUTLASS code bundles (PRs 2750, 3021, 3091, 3106, 3130) are intentionally omitted because included files carry `LicenseRef-NvidiaProprietary`; their PR summaries and upstream URLs remain. Do not silently restore those files without establishing redistribution rights. Original material is MIT; embedded upstream material keeps its own notices and terms.
