---
id: tech-prefetch-nontemporal-and-huge-pages
type: technique
title: Prefetching, non-temporal stores and huge pages (THP) — measured effects
architecture: [all]
tags: [prefetch, non-temporal, huge-pages, tlb, memory-bound, bandwidth, latency, cache, linux, windows, macos, alignment]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [hw-cpu-memory-hierarchy, pat-roofline-and-bandwidth-budget-cpu, tech-cache-blocking-and-tiling, pat-decode-gemv-memory-bound-cpu, tech-benchmarking-methodology-cpu]
---

# Prefetch, streaming stores, huge pages

Three tools for the memory system when a kernel is bandwidth- or latency-bound. All three have measured results below from `examples/` on one shared Sapphire Rapids-class VM (noisy; trends only).

## 1. Non-temporal (streaming) stores

A normal store to memory that is not in cache first **reads the line** (write-allocate), then modifies it, then later writes it back: 2 memory transactions per output line. A non-temporal store writes straight to memory through write-combining buffers and skips the read. Use it when the output is **much larger than the last-level cache and will not be read again soon**.

```cpp
// STREAM triad a[i] = b[i] + s*c[i]; a, b, c 64-byte aligned
for (size_t i = 0; i < n; i += 16)
  _mm512_stream_ps(a + i, _mm512_fmadd_ps(vs, _mm512_load_ps(c + i), _mm512_load_ps(b + i)));
_mm_sfence();                                   // order the weakly-ordered NT stores before the data is published
```

Measured (512 MB arrays, useful traffic = 2 reads + 1 write): 13.1 → 16.8 GB/s on one thread, 26.3 → 34.3 GB/s on two threads, i.e. **+28–30%**. AVX2: `_mm256_stream_ps` (32-byte alignment); SSE `_mm_stream_ps`; integer `_mm_stream_si128/si256`; scalar `_mm_stream_si64`.

Caveats: the destination must be aligned to the store width; NT stores of **data that is read next** are slower than normal stores (the line must come back from DRAM); partial-line NT stores are inefficient; call `sfence` before another thread consumes the data. Arm has no exact equivalent: `stnp`/non-temporal hints are advisory, and on Apple/Arm cores the write-allocate behaviour differs; test before assuming a gain (low confidence).

## 2. Software prefetch

Hardware prefetchers already stream sequential and constant-stride patterns; adding `prefetch` to those is usually neutral or harmful. Software prefetch helps for **irregular but predictable** addresses (indirect `a[idx[i]]`, linked structures, hash probes, gather rows):

```cpp
for (int i = 0; i < n; ++i) {
  if (i + 16 < n) __builtin_prefetch(&table[idx[i + 16]], /*rw=*/0, /*locality=*/3);   // 16 iterations ahead; guard the index
  sum += table[idx[i]];
}
// x86: _mm_prefetch((const char*)p, _MM_HINT_T0);   Arm: __builtin_prefetch / "prfm pldl1keep, [x0]"
```

Distance ≈ memory latency / time per iteration (e.g. 90 ns ÷ 5 ns ≈ 18 iterations). Too short = no effect; too long = evicted before use. Always A/B with `perf stat` miss counts.

## 3. Huge pages and the TLB

With 4 KB pages, a 1 GB random-access working set needs 262,144 translations; the TLB covers only a few MB, so almost every access also walks the page table. 2 MB pages cut the translations 512x.

Measured: 40M independent random 8-byte loads over a 1 GiB buffer, 4 KiB pages vs transparent huge pages via `madvise(MADV_HUGEPAGE)` (THP mode `madvise`; `AnonHugePages` confirmed 1 GiB in `/proc/self/smaps_rollup`): **1.4–1.75x faster** with THP.

```cpp
void* p = mmap(nullptr, bytes + (2<<20), PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
uint64_t* a = (uint64_t*)(((uintptr_t)p + (2<<20) - 1) & ~(uintptr_t)((2<<20) - 1));   // 2 MiB aligned
madvise(a, bytes, MADV_HUGEPAGE);
```

| OS | How |
|---|---|
| Linux | `cat /sys/kernel/mm/transparent_hugepage/enabled` (`always` / `madvise` / `never`); `madvise(MADV_HUGEPAGE)` on 2 MiB-aligned regions; explicit `MAP_HUGETLB` needs reserved pages (`vm.nr_hugepages`); verify with `AnonHugePages` in `/proc/meminfo` or `smaps_rollup`. `defrag` settings decide whether faults stall to build huge pages |
| Windows | `VirtualAlloc(..., MEM_LARGE_PAGES, ...)` needs the "Lock pages in memory" privilege (`SeLockMemoryPrivilege`) and admin set-up |
| macOS | Native page size is 16 KB on Apple Silicon (4x the reach of 4 KB); 2 MB superpages (`mmap` with `VM_FLAGS_SUPERPAGE_SIZE_2MB`) work on Intel Macs only, not on Apple Silicon |
| Arm Linux | base page size may be 4, 16 or 64 KB depending on the kernel; check `getconf PAGESIZE` |

Huge pages help most for: large random access (hash tables, embeddings, sparse gathers), big weight matrices read repeatedly by many threads, large-stride matrix walks ([[tech-cache-blocking-and-tiling]]). They are not helpful for small working sets. Latency-bound inference over a model file — mapping the weights with `MAP_POPULATE`/huge pages avoids page-fault stalls at first touch — [[pat-decode-gemv-memory-bound-cpu]].

## Checklist

1. Establish the bound first: compare achieved GB/s with the platform's measured STREAM bandwidth ([[pat-roofline-and-bandwidth-budget-cpu]]).
2. Streaming output only? → NT stores (+ aligned buffers + `sfence`).
3. Irregular reads? → software prefetch ahead, or restructure (sort indices, block).
4. TLB-miss heavy (`perf stat -e dTLB-load-misses`)? → huge pages, then re-measure.
5. Always repeat after changing the machine: prefetcher and write-allocate behavior differ across Intel, AMD, Apple and Arm cores.
