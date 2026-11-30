---
id: tech-ldmatrix-and-smem-layout
type: technique
title: ldmatrix, shared-memory bank conflicts and XOR swizzling (SM75+; SM70 alternatives)
architecture: [sm70, sm75, sm80, sm86, sm89, sm120]
tags: [ldmatrix, shared-memory, bank-conflicts, swizzle, tensor-core, ptx]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [tech-tensor-core-mma-by-arch, tech-async-pipelining-without-cp-async, ts-low-tensor-core-utilization]
---

# ldmatrix and shared-memory layout

## Banks

32 banks x 4 bytes on SM70/75/86. A warp load is conflict-free if the 32 addresses fall in 32 distinct banks (same-word accesses broadcast). A 128-bit-per-thread access (`LDS.128`) is processed in quarter-warps (8 threads x 16 B); conflicts are counted within each phase.

A FP16 tile stored row-major with row length 32 halves (64 B) puts 8 consecutive rows' k-chunks into the same banks when rows are read column-wise by `ldmatrix` — an 8-way conflict.

## ldmatrix (SM75 T4, SM86; **not on SM70**)

Loads one, two or four 8x8 b16 matrices from shared memory into the mma fragment layout across the warp. Each lane supplies one row address (16 B-aligned).

```cpp
__device__ inline void ldmatrix_x4(unsigned (&r)[4], const void* smem_ptr) {
  unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]) : "r"(a));
}
// .trans variant transposes each 8x8 on load: used to feed a row-major B tile as the "col" operand
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {...}, [addr];");
```

Lanes 0–7 address the rows of matrix 0, 8–15 matrix 1, 16–23 matrix 2, 24–31 matrix 3. Each group of 8 lanes reads 8 rows of 16 B; **conflict-free iff those 8 row addresses hit 8 different 16-B bank groups**.

## XOR swizzle (works on all three GPUs)

Instead of padding, XOR the 16-B chunk index with the row index so that the 8 rows of any 8x8 read land in different chunks:

```cpp
// tile row-major, BK = 32 halves => 4 chunks of 16 B per row (8 halves each)
__device__ inline int swz_32(int row, int chunk) { return row * 32 + ((chunk ^ (row >> 1 & 3)) << 3); }
// BK = 64 halves => 8 chunks per row
__device__ inline int swz_64(int row, int chunk) { return row * 64 + ((chunk ^ (row & 7)) << 3); }
```

Use the same swizzle function for the shared-memory store (global→smem copy) and the `ldmatrix` read addresses. Padding (`row stride = BK + 8 halves`) is simpler and also conflict-free for `ldmatrix`, at the cost of ~12–25% extra shared memory — significant on T4's 64 KB.

## SM70 (no ldmatrix)

Volta fragment loads are plain 32-bit/64-bit/128-bit `LDS`. Choose a layout where each thread's fragment elements are contiguous (`LDS.64`/`LDS.128`), pad rows by 8 halves, and check with Nsight Compute: `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` should be near zero relative to `...op_ld` wavefronts.

## Verification

```
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum ./app
```

Counter names can differ by Nsight Compute version: list with `ncu --query-metrics | grep bank` — see [[tech-profiling-nsight-legacy]].
