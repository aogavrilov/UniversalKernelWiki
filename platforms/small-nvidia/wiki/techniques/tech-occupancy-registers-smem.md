---
id: tech-occupancy-registers-smem
type: technique
title: Occupancy, register pressure and shared-memory limits per GPU
architecture: [all]
tags: [occupancy, registers, shared-memory, nvcc, compile-flags]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [hw-memory-hierarchy-legacy, tech-async-pipelining-without-cp-async]
---

# Occupancy limits

| Limit (per SM) | SM60/61 Pascal | SM70 V100 | SM75 T4/RTX20 | SM80 A100 | SM86 | SM89 | SM120 |
|---|---|---|---|---|---|---|---|
| Max warps / threads | 64 / 2048 | 64 / 2048 | 32 / 1024 | 64 / 2048 | 48 / 1536 | 48 / 1536 | 48 / 1536 |
| Max blocks | 32 | 32 | 16 | 32 | 16 | 24 | 24 |
| 32-bit registers | 65536 | 65536 | 65536 | 65536 | 65536 | 65536 | 65536 |
| Max registers / thread | 255 | 255 | 255 | 255 | 255 | 255 | 255 |
| Shared memory / SM | 64 KB (SM60) / 96 KB (SM61) | 96 KB | 64 KB | 164 KB | 100 KB | 100 KB | 100 KB |
| Max shared / block | 48 KB | 96 KB | 64 KB | 163 KB | 99 KB | 99 KB | 99 KB |

(7.5–12.x from the CUDA programming guide; Pascal from the Pascal tuning guide; SM70 from background knowledge.)

Blocks per SM = min(threads limit, blocks limit, registers / (regs_per_thread x block_threads), smem / smem_per_block).

Examples (256-thread blocks):
- 128 regs/thread → 32768 regs/block → 2 blocks/SM on all three (T4: 512 threads of 1024; occupancy 50%).
- 255 regs → 65280 regs/block → 1 block/SM.
- T4/RTX 20xx host only 1024 threads/SM and SM86/89/120 only 1536, so register budgets that give 100% occupancy on V100/A100 give lower occupancy there for the same kernel.

## Controls

```cpp
__global__ void __launch_bounds__(256, 2) k(...) { ... }   // max 256 threads, target >= 2 blocks/SM -> compiler caps regs
```
`nvcc --ptxas-options=-v` prints regs, spill stores/loads and static smem. Any non-zero **spill** in a hot loop is a red flag.

Query the runtime values: `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, dynSmem)`.

## Guidance

1. Tensor-core GEMM mainloops are happy at 12.5–25% occupancy (1–2 blocks of 256 threads) *if* the instruction stream has enough independent MMAs; do not chase occupancy blindly.
2. Memory-bound kernels (elementwise, reductions, decode GEMV) want many resident warps: target ≥ 50% occupancy and 128-bit loads — [[tech-coalescing-vectorized-loads]].
3. When reducing registers, prefer smaller per-thread accumulator tiles over `-maxrregcount` hacks; forced spilling to local memory hits L1/L2 and is slow.
4. For >48 KB dynamic shared memory, set the attribute before launch — [[hw-memory-hierarchy-legacy]].

## Verify

`ncu --section Occupancy --section LaunchStats` → check *achieved* vs *theoretical* occupancy and the limiter ("Registers", "Shared Memory", "Block Limit"). See [[tech-profiling-nsight-legacy]].
