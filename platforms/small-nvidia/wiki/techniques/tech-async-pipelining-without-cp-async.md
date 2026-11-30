---
id: tech-async-pipelining-without-cp-async
type: technique
title: Software pipelining on SM60–SM75 without cp.async — register-staged double buffering
architecture: [sm60, sm61, sm70, sm75]
tags: [pipelining, double-buffering, shared-memory, gemm, registers, cuda-cpp]
confidence: high
evidence_basis: knowledge
see_also: [tech-cp-async-sm86, tech-occupancy-registers-smem, pat-gemm-tile-configs-by-arch]
---

# Pipelining without `cp.async` (Pascal, V100, T4, RTX 20xx)

Without LDGSTS every global→shared copy goes global → **register** → shared. To hide DRAM latency you issue the next tile's global loads *before* computing on the current tile, hold them in registers, and store them to the other shared buffer after the math.

## Loop structure (2 shared buffers + register prefetch)

```cpp
// A, B tiles: BM x BK, BK x BN, FP16.  Each thread loads LOADS_A/LOADS_B 16-byte vectors per tile.
uint4 ra[LOADS_A], rb[LOADS_B];
load_global_to_regs(ra, rb, /*k=*/0);
store_regs_to_smem(ra, rb, smem[0]);
__syncthreads();

for (int k = 0; k < K; k += BK) {
  int cur = (k / BK) & 1, nxt = cur ^ 1;
  if (k + BK < K) load_global_to_regs(ra, rb, k + BK);     // issue loads early (no wait yet)

  mma_on_tile(acc, smem[cur]);                            // tensor-core math hides the load latency

  if (k + BK < K) store_regs_to_smem(ra, rb, smem[nxt]);  // loads complete here
  __syncthreads();                                        // single barrier per k-tile
}
```

Key points:
- Use 128-bit loads (`uint4`) and keep tile pointers 16-B aligned — [[tech-coalescing-vectorized-loads]].
- Register cost: `LOADS_A + LOADS_B` extra `uint4` (4 regs each) per thread. A 128x128x32 tile with 256 threads is 2 + 2 vectors → 16 extra registers. Watch spills (`--ptxas-options=-v`) — [[tech-occupancy-registers-smem]].
- Shared memory: 2 stages x tile bytes. On T4 (64 KB max/block) a 128x128x32 FP16 double buffer is 32 KB; three stages (48 KB) is possible but leaves 1 block/SM.
- Only **two** stages are useful; deeper pipelines need more registers per stage and rarely pay off on V100/T4.
- On V100 many kernels instead rely on high occupancy (2048 threads/SM) and multiple blocks per SM to hide latency; double buffering mostly helps when one block/SM is resident.

## Alternatives that overlap better

- **Warp specialization is not worth it** without async copies/barriers: producer warps would still stall on register hand-off.
- **Split-K or stream-K** to raise parallelism when tiles are few — [[tech-split-k-stream-k-and-wave-quantization]].
- For SM86 use `cp.async` multi-stage instead — [[tech-cp-async-sm86]].

## Measure

Compare achieved tensor-pipe utilization and `smsp__warp_issue_stalled_long_scoreboard` before/after; if long-scoreboard stalls drop but tensor utilization stays low, the bottleneck moved to shared-memory bank conflicts or barrier waits — [[tech-profiling-nsight-legacy]].

## Pascal (SM60/61)

Same structure on CUDA cores: register-prefetch the next tile, compute the current tile (FMA micro-tiles), store to the other buffer. Pascal's shared memory limit is 48 KB per block, so a 128x128x8 FP32 tile pair (8 KB per stage) leaves ample room; see [[tech-cuda-core-paths-no-tensor-cores]].
