---
id: ts-low-tensor-core-utilization
type: troubleshooting
title: Low tensor-core utilization — alignment, layouts, wrong MMA shape, tail tiles
architecture: [sm70, sm75, sm80, sm86, sm89, sm120]
tags: [tensor-core, alignment, gemm, profiling, cublas]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-tensor-core-mma-by-arch, tech-profiling-nsight-legacy, tech-split-k-stream-k-and-wave-quantization]
---

# Checklist

1. **Dimension alignment**: for FP16 tensor-core paths in cuBLAS/cuDNN make M, N, K (and leading dimensions) multiples of **8**; for INT8 multiples of **16**; for best efficiency multiples of 64. PyTorch: pad vocab sizes/hidden sizes (e.g. 50257 → 50304).
2. **Pointer alignment**: 16-byte aligned base pointers and leading dimensions that are multiples of 16 B. Misaligned views silently fall back to slower kernels.
3. **Wrong instruction for the arch**: Volta `m8n8k4` code on T4/3080 runs but slowly; Ampere-only code (`m16n8k16`, `cp.async`) cannot run on T4/V100 — [[tech-tensor-core-mma-by-arch]].
4. **Precision/path**: ensure FP16 (or bf16 on SM86) inputs; FP32 matmuls on V100/T4 do not use tensor cores (TF32 exists only on SM80+, e.g. `allow_tf32` has no effect on V100/T4).
5. **cuBLAS math mode**: default `CUBLAS_DEFAULT_MATH` allows tensor ops for FP16; make sure you are not forcing `CUBLAS_PEDANTIC_MATH`.
6. **Small or skinny GEMMs**: few tiles on 40/48/80 SMs; try split-K, smaller tiles — [[tech-split-k-stream-k-and-wave-quantization]].
7. **Shared-memory bank conflicts or barrier stalls** hiding the MMA pipe — [[tech-ldmatrix-and-smem-layout]].
8. **Clocks**: low SM clock under power/thermal caps lowers every unit's throughput — [[ts-t4-clock-throttling]], [[ts-laptop-3080-power-thermal]].

9. **No tensor cores at all**: GTX 16xx and Pascal (P100, GTX 10xx, P40) have none — tensor-pipe metrics will be 0; use the CUDA-core paths in [[tech-cuda-core-paths-no-tensor-cores]].

## Measure

```
ncu --metrics sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
sm__inst_executed_pipe_tensor_op_hmma.sum,smsp__warp_issue_stalled_barrier_per_warp_active.pct ./app
```
(Names vary by version; list them with `ncu --query-metrics | grep tensor`.) Compare achieved TFLOPS with a same-shape cuBLAS call — [[tech-benchmarking-methodology]].
