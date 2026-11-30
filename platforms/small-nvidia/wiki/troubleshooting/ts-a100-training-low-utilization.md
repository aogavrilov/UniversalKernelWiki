---
id: ts-a100-training-low-utilization
type: troubleshooting
title: A100 training low SM and tensor activity pre-launch audit
architecture: [sm80]
tags: [profiling, pytorch, bf16, tensor-core, gemm, occupancy]
confidence: medium
evidence_basis: official-doc+knowledge
needs_verification: true
see_also: [hw-ampere-sm80-reference, ts-low-tensor-core-utilization, tech-profiling-nsight-legacy, tech-benchmarking-methodology, tech-fp16-bf16-numerics-legacy]
---

# A100 training: low SM or tensor activity

Start with the actual training entry point, configuration and overrides. A physical microbatch of 1, high gradient accumulation, FP32 with TF32 disabled, compilation disabled, small matrix operations and frequent scalar reads are hypotheses to investigate, not proof of the cause or mistakes in every experiment. Teacher-cache and evaluation batch sizes can differ from training. Static inspection cannot establish which branch ran, GPU utilization or numerical equivalence.

Before a long launch, follow the full [cluster training preflight](../../../../references/cluster-training-preflight.md), then look up [[hw-ampere-sm80-reference]] and [[ts-low-tensor-core-utilization]]. Verify the active precision path and whether tensor operations are expected in the measured phase. Where explicitly authorized, profile representative training with [[tech-profiling-nsight-legacy]], and compare baseline and candidates using [[tech-benchmarking-methodology]]. Preserve the effective batch and optimizer/schedule semantics; test FP32 versus BF16/TF32 and eager versus compiled results, gradients, memory and checkpoint/resume when proposing changes.

Trace CPU/GPU synchronization, data loading and kernel launch gaps as well as device kernels. GPU Util, SM Active, occupancy and Tensor Active describe different things; device-level observations on a shared GPU do not prove a specific job's use. A 70% SM target is a policy threshold only where the actual cluster requires it. No hardware run for a student's model is established by this page.

References: [PyTorch tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html), [PyTorch AMP accumulation](https://docs.pytorch.org/docs/stable/notes/amp_examples.html), and [NVIDIA DCGM profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html).
