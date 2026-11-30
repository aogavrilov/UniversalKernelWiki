# Primer — topic map (symptom / feature → page id)

## Which GPU am I on?
`nvidia-smi --query-gpu=name,compute_cap --format=csv` → 6.0 = P100, 6.1 = GTX 10xx/P40/P4, 7.0 = V100, 7.5 = T4/RTX 20xx/GTX 16xx, 8.0 = A100/A30, 8.6 = RTX 30xx/RTX A/A10/A40 (incl. 3080 Laptop), 8.9 = RTX 40xx/L4/L40S, 12.0 = RTX 50xx.
Specs for a card: `python3 scripts/gpu_info.py <name>` (`hw-gpu-spec-lookup`). Family pages: `hw-pascal-sm60-sm61`, `hw-v100-sm70`, `hw-t4-sm75`, `hw-turing-geforce-sm75`, `hw-ampere-sm80-reference`, `hw-ampere-sm86-family`, `hw-rtx3080-laptop-sm86`, `hw-ada-sm89`, `hw-blackwell-consumer-sm120`; side-by-side in `hw-arch-comparison`.

## Hardware features
| Question | Page |
|---|---|
| Does it have X (cp.async, bf16, ldmatrix, INT8 TC, sparsity)? | `hw-arch-comparison` |
| Shared/L2/DRAM sizes, bank rules | `hw-memory-hierarchy-legacy` |
| CUDA versions, nvcc flags, driver | `hw-cuda-toolchain-support` |

## Writing kernels
| Task | Pages |
|---|---|
| Tensor-core instruction for my arch | `tech-tensor-core-mma-by-arch` |
| Shared-memory layout, ldmatrix, swizzle | `tech-ldmatrix-and-smem-layout` |
| Hide global-memory latency | V100/T4: `tech-async-pipelining-without-cp-async`; 3080L: `tech-cp-async-sm86` |
| Registers / occupancy | `tech-occupancy-registers-smem` |
| Bandwidth-bound kernels | `tech-coalescing-vectorized-loads`, `pat-roofline-and-bandwidth-budget` |
| Reductions | `tech-warp-shuffle-reductions` |
| GEMM tiles | `pat-gemm-tile-configs-by-arch`, `tech-split-k-stream-k-and-wave-quantization` |
| Softmax / LayerNorm | `pat-softmax-layernorm-fused` |
| LLM decode | `pat-decode-gemv-memory-bound` |

## Libraries
| Need | Page |
|---|---|
| Attention kernels | `tech-attention-on-legacy-gpus` |
| Triton | `tech-triton-on-legacy-gpus` |
| CUTLASS / CuTe | `tech-cutlass-cute-on-legacy` |
| INT8 / INT4 | `tech-int8-int4-quantization-turing` |
| FP16 vs bf16 | `tech-fp16-bf16-numerics-legacy` |
| 2:4 sparsity (SM80+) | `tech-sparsity-2-4-sm86` |
| FP8 (SM89+) / FP4 (SM120) | `tech-fp8-fp4-ada-blackwell-consumer` |
| No tensor cores (Pascal, GTX 16xx): FP32, half2, dp4a | `tech-cuda-core-paths-no-tensor-cores` |

## Measuring
`tech-profiling-nsight-legacy`, `tech-benchmarking-methodology`.

## Symptoms
| Symptom | Page |
|---|---|
| "no kernel image is available" | `ts-no-kernel-image-available` |
| bf16 slow / unsupported | `ts-bf16-slow-or-unsupported` |
| T4 slower than spec | `ts-t4-clock-throttling` |
| Laptop slower than a desktop card / inconsistent timings | `ts-laptop-3080-power-thermal` |
| Windows/WSL2 problems | `ts-wsl2-windows-cuda-gotchas` |
| inf/NaN in FP16 | `ts-fp16-overflow-nan` |
| Tensor pipe underused | `ts-low-tensor-core-utilization` |

## Translating Hopper/Blackwell advice
| Advanced feature | On V100/T4/3080L use instead |
|---|---|
| TMA bulk copies | 16-byte vector loads (+ `cp.async` on SM80+) |
| `wgmma` / `tcgen05` | `mma.sync` (m8n8k4 / m16n8k8 / m16n8k16) |
| Thread-block clusters / DSMEM | single-block kernels; split-K with atomics/second pass |
| FP8 / FP4 | FP8 on SM89 (Ada); FP4/FP8 on SM120; INT8/INT4 weight-only on Turing/Ampere; INT8 dp4a on Pascal; else FP16 |
| Warp-specialized producer/consumer | register double buffering (SM60–SM75); multi-stage `cp.async` (SM80+) |
