---
id: hw-memory-hierarchy-legacy
type: hardware
title: Memory hierarchy per architecture — registers, shared/L1, L2, DRAM, and what to budget
architecture: [all]
tags: [shared-memory, registers, l2-cache, l2-residency, hbm2, gddr6, roofline, memory-bound, occupancy]
confidence: high
evidence_basis: web-checked
see_also: [hw-arch-comparison, tech-occupancy-registers-smem, pat-roofline-and-bandwidth-budget, hw-gpu-spec-lookup]
---

# Memory hierarchy

| Level | SM60 P100 | SM61 GTX10/P40 | SM70 V100 | SM75 T4/RTX20 | SM80 A100/A30 | SM86 RTX30/A-series | SM89 RTX40/L-series | SM120 RTX50 |
|---|---|---|---|---|---|---|---|---|
| Registers / SM | 256 KB (64K x 32-bit) | same | same | same | same | same | same | same |
| Unified L1+shared | — | — | 128 KB | 96 KB | 192 KB | 128 KB | 128 KB | 128 KB |
| Max shared / SM | 64 KB | 96 KB | 96 KB | 64 KB | 164 KB | 100 KB | 100 KB | 100 KB |
| Max shared / block | 48 KB | 48 KB | 96 KB | 64 KB | 163 KB | 99 KB | 99 KB | 99 KB |
| Shared carveout choices | n/a | n/a | up to 96 KB | 32 / 64 KB | 0–164 KB | 0–100 KB | 0–100 KB | 0–100 KB |
| L2 (typical) | 4 MB | 1–3 MB | 6 MB | 1.5–6 MB | 24–40 MB | 2–6 MB | 24–96 MB | 32–96 MB |
| DRAM | HBM2 732 GB/s | GDDR5/5X 112–547 GB/s | HBM2 900 GB/s | GDDR6 128–672 GB/s | HBM2 933–2039 GB/s | GDDR6/6X 168–1008 GB/s | GDDR6/6X 256–1008 GB/s | GDDR7 448–1792 GB/s |

Shared-memory and register values for 7.5–12.x are web-checked against the CUDA programming guide; Pascal from the Pascal tuning guide; L2 and DRAM ranges summarize `data/gpu-specs.csv` ([[hw-gpu-spec-lookup]]).

Shared memory has 32 banks x 4 bytes on all of these; see [[tech-ldmatrix-and-smem-layout]].

## Budgeting rules

1. **Shared memory per block bounds resident blocks**: `blocks/SM <= floor(smem per SM / smem per block)`. A 48 KB tile gives 1 block/SM on T4/P100 (64 KB) and 2 on V100/SM86+.
2. **Registers**: 64K registers/SM. At 255 regs/thread only 256 threads fit per SM — [[tech-occupancy-registers-smem]].
3. **Dynamic shared memory > 48 KB** requires `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` on SM70+; forgetting it gives "invalid argument". Pascal cannot exceed 48 KB per block.
4. Carveout: `cudaFuncAttributePreferredSharedMemoryCarveout`; the driver rounds to supported splits.
5. **Pascal SM61 caches global loads in L2 only** by default (add `-Xptxas -dlcm=ca` for L1).
6. **L2 differs by 10–50x across this set.** On SM86 and older (2–6 MB) large working sets stream from DRAM; on Ada/SM120 (24–96 MB) many working sets fit in L2, which inflates "bandwidth" measurements — use large buffers when benchmarking — [[hw-ada-sm89]]. L2 residency control (access-policy windows) exists on 8.x+.

## Tile-size consequences

- A 128x128x32 FP16 double-buffered GEMM stage pair is 32 KB (`(128*32 + 32*128) * 2 B * 2 stages`): fine everywhere ≥ 64 KB/block; on P100/P40/GTX 10xx (48 KB limit) only 2 stages of 128x128x32 fit with little to spare.
- Concrete starting configs: [[pat-gemm-tile-configs-by-arch]]. Bandwidth-bound ceilings: [[pat-roofline-and-bandwidth-budget]].
