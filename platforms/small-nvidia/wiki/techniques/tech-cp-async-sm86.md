---
id: tech-cp-async-sm86
type: technique
title: cp.async multi-stage pipelines on SM86 (RTX 3080 Laptop) — and why it is not on SM70/75
architecture: [sm80, sm86, sm89, sm120]
tags: [cp-async, pipelining, shared-memory, ptx, gemm]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-async-pipelining-without-cp-async, pat-gemm-tile-configs-by-arch, hw-rtx3080-laptop-sm86]
---

# `cp.async` on SM86

`cp.async` (SASS LDGSTS) copies global → shared directly, without occupying registers and without blocking the issuing thread. Available on **SM80+**: A100/A30, every RTX 30/40/50 part, RTX A-series, A2/A10/A40, L4/L40/L40S (including the RTX 3080 Laptop). It is **not** available on Pascal, V100, T4 or RTX 20xx / GTX 16xx.

## Primitives

```cpp
__device__ inline void cp_async_16(void* smem, const void* gmem) {
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem));  // .cg = bypass L1, 16 B only
}
__device__ inline void cp_async_commit()        { asm volatile("cp.async.commit_group;"); }
template<int N> __device__ inline void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
// zero-fill / predication: cp.async.cg.shared.global [dst], [src], 16, src_size;  (src_size < 16 zero-fills the rest)
```

- `.ca` (cache at all levels) supports 4, 8, 16 B; `.cg` (L2 only) supports 16 B only.
- Source and destination must be naturally aligned to the copy size.
- Data are visible to the block only after `cp.async.wait_group` **and** `__syncthreads()`.

## Multi-stage mainloop (S stages)

```cpp
constexpr int S = 3;                         // 3–4 stages typical for 99 KB budget
for (int s = 0; s < S - 1; ++s) { load_tile_async(s, s); cp_async_commit(); }
for (int k = 0; k < Ktiles; ++k) {
  cp_async_wait<S - 2>();                    // tile k has landed
  __syncthreads();
  int pf = k + S - 1;
  if (pf < Ktiles) load_tile_async(pf, pf % S);
  cp_async_commit();                         // commit even if empty to keep group counting uniform
  mma_on_tile(acc, smem[k % S]);             // ldmatrix + mma.sync m16n8k16
}
cp_async_wait<0>();
```

## Budgeting for SM86

Shared memory per block is **99 KB** (opt-in), 100 KB per SM — identical on SM86, SM89 and SM120 (SM80 A100/A30 has 163 KB/block, so SM80 tile configs do not carry over). Stage bytes for an FP16 `BM x BN x BK` tile pair = `(BM*BK + BK*BN) * 2`.

| Tile (BMxBNxBK) | bytes/stage | stages in 99 KB | blocks/SM |
|---|---|---|---|
| 128x128x32 | 16 KB | 4 (64 KB) | 1 |
| 128x128x32 | 16 KB | 3 (48 KB) | 2 |
| 128x256x32 | 24 KB | 4 (96 KB) | 1 |
| 64x128x32 | 12 KB | 4 (48 KB) | 2 |

A100 configs that use 160+ KB cannot be copied. Prefer 3 stages with 2 blocks/SM over 4 stages with 1 block/SM when the epilogue or barrier stalls are visible. Retune per [[pat-gemm-tile-configs-by-arch]].

## Why not elsewhere

- SM70/SM75 reject the instruction at compile time (`ptxas` error: requires `.target sm_80` or higher). Use [[tech-async-pipelining-without-cp-async]].
- Hopper TMA (`cp.async.bulk.tensor`) is a different, larger mechanism and is not available on SM86.

## Pitfalls

- Forgetting the `commit` for empty prologue/epilogue groups makes `wait_group N` count wrongly and read stale data.
- Mixing swizzled stores via `cp.async` requires the swizzle to be applied to the *destination* address; each 16-B chunk moves intact, which matches the XOR-chunk swizzle in [[tech-ldmatrix-and-smem-layout]].
