---
id: tech-cache-blocking-and-tiling
type: technique
title: Cache blocking, tiling and stride aliasing — transpose and loop restructuring on CPUs
architecture: [all]
tags: [blocking, cache, l1, l2, cache-line, tlb, shuffle, memory-bound, simd, alignment]
confidence: high
evidence_basis: knowledge
see_also: [hw-cpu-memory-hierarchy, tech-gemm-microkernel-and-blocking, tech-simd-intrinsics-by-isa, tech-prefetch-nontemporal-and-huge-pages, pat-roofline-and-bandwidth-budget-cpu]
---

# Cache blocking and tiling

Strided access wastes cache lines: touching one float per 64-byte line (128 bytes on Apple) moves 16x (32x) more data than it uses. The fix is to restructure the loop nest so a tile of data is reused while it is still in cache, and to make the unit-stride direction the inner loop.

## Rules

1. **Choose the tile so the working set fits half of the target cache**: both the input and output tile for a transpose (2 x B x B x 4 bytes), the A/B slivers for GEMM ([[tech-gemm-microkernel-and-blocking]]). Half, not all, leaves room for the hardware prefetcher's lines and conflicts.
2. **Avoid power-of-two leading dimensions** (or pad them): addresses a multiple of 4 KB apart map to the same L1 set (L1D is 8–12-way, 64 sets), so a column walk of a 4096 x 4096 float matrix evicts itself after 8–12 rows. Pad `ld` to `n + 16` floats, or tile.
3. **TLB reach matters at large strides**: 4 KB pages cover 1.5–2 MB with a 512-entry L2 TLB; column walks over big matrices miss the TLB on every row. Huge pages help — [[tech-prefetch-nontemporal-and-huge-pages]].
4. **Combine tiling with a register kernel**: inside the tile use SIMD shuffles (8x8 AVX2 transpose, 4x4 NEON `vtrn`/`vzip`) rather than scalar element moves — [[tech-simd-intrinsics-by-isa]].
5. **Tile sizes are per CPU** (L1/L2 differ: 32 KB vs 48 KB vs 64–128 KB on Apple, 1–2 MB L2 on Intel server, 1 MB on Zen 4/5). Expose them as parameters and tune; do not hard-code constants from another machine.

## Measured: 4096 x 4096 float transpose (64 MB per matrix)

| Variant | Time | Notes |
|---|---|---|
| naive double loop | 0.223 s | power-of-two stride → set conflicts, TLB misses |
| 32 x 32 blocked scalar | 0.064 s | 3.5x |
| 64-blocked + AVX2 8x8 register transpose | 0.027 s | **8.3x** over naive |

One shared Sapphire Rapids-class VM, `-O3 -mavx2`, best of 3; trust the ratio, not the digits (`examples/x86_transpose_blocking.cpp`, which verifies results equal the naive version).

```cpp
// blocked transpose with an AVX2 8x8 register kernel (t8x8 = unpack -> shuffle -> permute2f128)
static void blocked_simd(const float* in, float* out, int n, int B = 64) {
  for (int ii = 0; ii < n; ii += B) for (int jj = 0; jj < n; jj += B)
    for (int i = ii; i < ii + B; i += 8) for (int j = jj; j < jj + B; j += 8)
      t8x8(in + (size_t)i * n + j, n, out + (size_t)j * n + i, n);
}
```

`n` must be a multiple of the tile; real code adds an edge path. For the 8x8 register kernel itself see `examples/x86_simd_basics.cpp`.

## Other places the same idea applies

- **Stencils and convolutions**: tile in space so the row neighbourhood stays in L1/L2; process several output rows per input row loaded.
- **Attention / softmax over rows**: keep a row (or a K-block) in L1 across the max, exp-sum and scale passes — [[tech-softmax-exp-elementwise-fusion]].
- **Layout changes**: pack once into the layout the kernel wants (GEMM panels, AMX VNNI layout, blocked weights for int8) and amortize over many uses — [[tech-int8-vnni-dotprod-quantization]].
