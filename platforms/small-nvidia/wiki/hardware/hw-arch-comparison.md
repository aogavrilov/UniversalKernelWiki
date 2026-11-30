---
id: hw-arch-comparison
type: hardware
title: Feature matrix SM60 → SM120 — what each small-GPU family can and cannot do
architecture: [all]
tags: [feature-matrix, tensor-core, cp-async, bf16, fp8, fp4, int8, shared-memory]
confidence: high
evidence_basis: web-checked
see_also: [hw-pascal-sm60-sm61, hw-v100-sm70, hw-t4-sm75, hw-turing-geforce-sm75, hw-ampere-sm80-reference, hw-ampere-sm86-family, hw-ada-sm89, hw-blackwell-consumer-sm120, hw-gpu-spec-lookup]
---

# Feature matrix

Limits (threads, blocks, shared memory) are from the CUDA programming guide's compute-capability tables (7.5–12.x) and the Pascal tuning guide; SM70 values are from background knowledge.

| | SM60 | SM61 | SM70 | SM75 | SM80 | SM86 | SM89 | SM120 |
|---|---|---|---|---|---|---|---|---|
| Example cards | P100 | GTX 10xx, P40, P4 | V100, Titan V | T4, RTX 20xx, GTX 16xx | A100, A30 | RTX 30xx, A6000/A40/A10 | RTX 40xx, L4/L40S, 6000 Ada | RTX 50xx, RTX PRO 6000 |
| FP32 lanes / SM | 64 | 128 | 64 | 64 | 64 | 128 | 128 | 128 |
| Tensor cores | none | none | 1st gen | 2nd gen (**none on GTX 16xx**) | 3rd | 3rd | 4th | 5th |
| Threads / SM (warps) | 2048 | 2048 | 2048 | 1024 | 2048 | 1536 | 1536 | 1536 |
| Resident blocks / SM | 32 | 32 | 32 | 16 | 32 | 16 | 24 | 24 |
| Shared / SM | 64 KB | 96 KB | 96 KB | 64 KB | 164 KB | 100 KB | 100 KB | 100 KB |
| Shared / block (opt-in) | 48 KB | 48 KB | 96 KB | 64 KB | 163 KB | 99 KB | 99 KB | 99 KB |
| FP16 math on CUDA cores | 2x FP32 (`half2`) | 1/64 FP32 | 2x FP32 | 2x FP32 | 2x FP32 | 1x FP32 (shared with FP32 lanes) | same | same |
| `mma.sync` FP16 shape | — | — | m8n8k4 | m16n8k8 | m16n8k16 | m16n8k16 | m16n8k16 | m16n8k16 |
| `ldmatrix` | no | no | no | yes | yes | yes | yes | yes |
| `cp.async` | no | no | no | no | yes | yes | yes | yes |
| bf16 / TF32 tensor | no | no | no | no | yes | yes | yes | yes |
| INT8 tensor | no (dp4a on SM61) | no (dp4a) | no (dp4a) | yes | yes | yes | yes | yes |
| INT4 tensor | no | no | no | yes | yes | yes | yes | not listed |
| FP8 tensor | no | no | no | no | no | no | **yes** | yes |
| FP6 / FP4 tensor | no | no | no | no | no | no | no | yes (verify details) |
| 2:4 sparsity | no | no | no | no | yes | yes | yes | yes (verify) |
| TMA / `wgmma` / clusters | no | no | no | no | no | no | no | no `tcgen05`; TMA/clusters: verify |
| FlashAttention 1.x | no | no | no | yes | yes | yes | yes | verify |
| FlashAttention 2 | no | no | no | no | yes | yes | yes | verify |
| Highest CUDA that builds it | 12.x | 12.x | 12.x | 13.x | 13.x | 13.x | 13.x | 13.x |
| Lowest CUDA | — | — | — | — | 11.0 | 11.1 | 11.8 | 12.8 |
| `-gencode` | `sm_60` | `sm_61` | `sm_70` | `sm_75` | `sm_80` | `sm_86` | `sm_89` | `sm_120` |

SM60 FP16 and the dp4a/INT8 rows come from NVIDIA's Pascal tuning guide; "FP16 on CUDA cores" for SM86+ means packed `half2` is not faster than FP32 per lane; for GTX 16xx dedicated FP16 units give 2x FP32. CUDA 13.0 removed offline compilation and library support for Maxwell, Pascal and Volta — [[hw-cuda-toolchain-support]].

## Missing everywhere in this wiki's scope

`tcgen05`/TMEM (SM100 only), `wgmma` and TMA bulk tensor copies (Hopper/datacenter Blackwell). Translate such advice per [[tech-async-pipelining-without-cp-async]] and [[tech-cp-async-sm86]].

## Compatibility rules

- SASS for `sm_X` runs on the same major version with a higher or equal minor: `sm_80` code runs on SM86/SM89 but **not** on SM75/SM70; `sm_75` code does not run on SM70 and vice versa. `sm_120` is separate from `sm_100` (`sm_100a` binaries are incompatible).
- Code written for SM80 (`cp.async` + `m16n8k16`) runs on SM86/89/120 but needs retuning for 99 KB shared memory and 1536 threads/SM — [[hw-ampere-sm80-reference]].
- Code written for SM75 (`m16n8k8`) also runs on SM80+ but wastes tensor throughput; SM70 `m8n8k4` code is slow on Turing and later.
- Build fat binaries for the architectures you ship — [[hw-cuda-toolchain-support]].

Per-SKU numbers (SMs, bandwidth, L2): [[hw-gpu-spec-lookup]]. Memory hierarchy details: [[hw-memory-hierarchy-legacy]].
