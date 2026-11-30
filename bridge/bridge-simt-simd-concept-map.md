---
id: bridge-simt-simd-concept-map
type: bridge
title: GPU (SIMT) ↔ CPU (SIMD) concept map — warp, shared memory, registers, tensor core, coalescing, occupancy
platforms: [hopper-blackwell, small-nvidia, cpu]
tags: [simt, simd, warp, vector-lanes, shared-memory, registers, tensor-core, amx, sme, coalescing, occupancy, porting, concepts]
confidence: medium
evidence_basis: synthesis
see_also: [bridge-porting-between-gpu-and-cpu, bridge-roofline-across-platforms]
---

# SIMT ↔ SIMD: the same ideas under different names

This page maps *roles*, not instructions. Where two things play the same role, the optimisation that works on one side usually has a counterpart on the other; where the analogy breaks, the "differs" column says how. Instruction-level facts live in the platform pages linked in each row.

| Role | GPU (small-nvidia, hopper-blackwell) | CPU (cpu) | Where the analogy breaks |
|---|---|---|---|
| Unit of lock-step execution | warp = 32 threads | one SIMD instruction: 8 fp32 lanes (AVX2), 16 (AVX-512), 4 (NEON), implementation-defined (SVE: 128-bit on Graviton4 / Grace, 256-bit on Graviton3) | A CPU kernel is written as vector code with explicit lanes; a GPU kernel is written per thread and the hardware groups 32 of them. SVE code should be vector-length agnostic — [[cpu:tech-sve-vector-length-agnostic]] |
| Divergence and tails | per-thread `if`, bounds checks, masked-off threads | masks (AVX-512 `k` registers, SVE predicates `whilelt`) or a scalar tail; AVX2 has only `maskload` with an integer mask vector and NEON has no masks | Both pay for the lanes that sit idle. [[cpu:tech-simd-intrinsics-by-isa]] |
| Fast on-chip memory | shared memory (software-managed, per SM) | L1 / L2 cache (hardware-managed) — "cache blocking" is the CPU counterpart of staging a tile in shared memory | You cannot pin data in a CPU cache; you shape the loop order so it stays. [[cpu:tech-cache-blocking-and-tiling]], [[small-nvidia:hw-memory-hierarchy-legacy]] |
| Bank conflicts / swizzling | 32 banks; XOR swizzle or padding — [[small-nvidia:tech-ldmatrix-and-smem-layout]], [[hopper-blackwell:technique-swizzling]] | power-of-two strides map to the same cache set (stride aliasing); pad or change the stride — [[cpu:tech-cache-blocking-and-tiling]] | Different mechanism, same cure: break the regular stride |
| Memory access pattern | coalesced: consecutive threads read consecutive addresses; 128-bit vector loads — [[small-nvidia:tech-coalescing-vectorized-loads]] | unit-stride vector loads over contiguous data, line-aligned (64 B on x86, 128 B on Apple) — [[cpu:hw-cpu-memory-hierarchy]] | A strided or gathered access is slow on both; AVX2 / AVX-512 / SVE gathers exist but are not a fix for a bad layout — [[cpu:tech-simd-intrinsics-by-isa]] |
| Register file | up to 255 registers per thread, 64K per SM — more registers per thread means fewer resident warps — [[small-nvidia:tech-occupancy-registers-smem]], [[hopper-blackwell:technique-register-budgeting]] | 16 vector registers (AVX2), 32 (AVX-512, NEON, SVE) — the micro-kernel's accumulator tile must fit, or it spills to the stack — [[cpu:ts-accumulator-spills-and-register-pressure]] | Register pressure is the limiting resource in both kinds of GEMM kernel |
| Hiding latency | occupancy: many resident warps; plus software pipelining (`cp.async`, TMA) — [[small-nvidia:tech-cp-async-sm86]], [[hopper-blackwell:technique-pipeline-stages]] | independent accumulators (FMA latency × FMA ports = 4 × 2 = 8 independent chains on a typical 2-FMA x86 core), out-of-order execution, software prefetch — [[cpu:tech-prefetch-nontemporal-and-huge-pages]] | A CPU core hides latency inside one thread; a GPU SM hides it by switching between warps |
| Reduction across lanes | warp shuffle (`__shfl_*`), then shared memory across warps — [[small-nvidia:tech-warp-shuffle-reductions]] | horizontal add of a vector, done *once* after the loop; keep several vector accumulators inside the loop — [[cpu:tech-reductions-and-numerics]] | Both change the summation order, hence the rounding |
| Matrix engine | tensor cores via `mma.sync` / WMMA (SM70–SM89, SM120), `wgmma` (SM90), `tcgen05` (SM100) — [[small-nvidia:tech-tensor-core-mma-by-arch]], [[hopper-blackwell:hw-tcgen05-mma]] | Intel AMX tiles (Sapphire Rapids+), Arm SME `FMOPA` into ZA (Apple M4 / M5), Arm `smmla` / i8mm, x86 VNNI — [[cpu:tech-amx-tiles]], [[cpu:tech-arm-sme-streaming-mode]], [[cpu:tech-int8-vnni-dotprod-quantization]] | All are tile or outer-product engines that want operands in a specific packed layout and are fed from a blocked loop nest |
| Loop nest of a GEMM | thread-block tile → warp tile → MMA fragment | BLIS-style five loops: panel → cache block → register tile (micro-kernel) — [[cpu:tech-gemm-microkernel-and-blocking]] | The three-level blocking structure is shared; tile sizes are not — compare [[small-nvidia:pat-gemm-tile-configs-by-arch]] with [[cpu:pat-gemm-tile-configs-by-isa]] |
| Work distribution and tails | thread blocks over SMs; wave quantization, split-K, stream-K, persistent kernels — [[small-nvidia:tech-split-k-stream-k-and-wave-quantization]], [[hopper-blackwell:technique-tile-scheduling]], [[hopper-blackwell:pattern-tail-effect]] | OpenMP static / dynamic schedule over cores; the slowest core ends the loop (E-cores, SMT siblings, NUMA-remote threads) — [[cpu:tech-threading-openmp-affinity-numa]] | Same load-balance problem at a different granularity |
| Launch overhead | kernel launch, CUDA Graphs | parallel-region fork / join, thread spin-waits | Small kernels are overhead-bound on both |
| Precision traps | fp16 overflow to inf / NaN; bf16 slow or unsupported on V100 / T4 — [[small-nvidia:ts-fp16-overflow-nan]], [[small-nvidia:ts-bf16-slow-or-unsupported]] | `vpmaddubsw` saturation, denormal slow-downs, FMA contraction — [[cpu:ts-avx2-maddubs-saturation]], [[cpu:ts-denormal-slowdowns]] | See [[bridge-quantization-ladders]] |

## A porting rule of thumb

Translate the *plan* (what is blocked, where it is staged, what is accumulated in registers, where it is reduced) rather than the code; then re-derive the constants (tile sizes, unroll factors, thread counts) from the target's tables — [[bridge-porting-between-gpu-and-cpu]].

```bash
python3 scripts/kw.py query "register tile" --platform all --compact   # GPU and CPU views of the same problem (keywords are AND-matched: use 1-3)
python3 scripts/kw.py grep "bank conflict|set conflict" --platform all               # find both vocabularies at once
```
