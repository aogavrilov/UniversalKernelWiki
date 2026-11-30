---
id: pat-gemm-tile-configs-by-isa
type: pattern
title: GEMM register-tile and blocking configurations per ISA tier (starting points to tune)
architecture: [x86-avx2, x86-avx512, x86-amx, arm-neon, arm-sve, arm-sme]
tags: [gemm, microkernel, blocking, packing, cache, fma, simd, amx, sme, neon, sve, avx2, avx512]
confidence: medium
evidence_basis: official-doc+knowledge
needs_verification: true
see_also: [tech-gemm-microkernel-and-blocking, hw-cpu-memory-hierarchy, tech-amx-tiles, tech-arm-sme-streaming-mode, tech-sve-vector-length-agnostic, ts-accumulator-spills-and-register-pressure, hw-isa-comparison]
---

# Micro-kernel tile and cache-block starting points

Derive, then tune. The tile (MR × NR) is set by the **register file** and **FMA latency**; the cache blocks (KC, MC, NC) by the **cache sizes**. All values below are starting points. The AVX2 and AVX-512 tiles were run and timed (Sapphire Rapids-class VM) and the AMX bf16 32 x 32 block was run on it. **No Arm GEMM micro-kernel was run for this wiki**: the NEON, SVE and SME rows are derived from the register arithmetic and from published library shapes; only dot/saxpy/`sdot`/`smmla` and a single `fmopa` tile were exercised (under QEMU, correctness only).

## Rule of thumb

- Registers: `MR·NRv (accumulators) + NRv (B vectors) + A operand registers ≤ architectural registers`, with `NRv = NR / lanes`.
- Independent accumulators ≥ `FMA latency × FMA pipes` (≈ 4×2 = 8 on x86; ≈ 3–4 × 4 = 12–16 on Apple/Oryon).
- Loads per k step = `NRv` (B) + `MR` (A broadcasts) ≤ 2–3 loads/cycle × cycles for `MR·NRv` FMAs.
- KC: B sliver `KC·NR·4 B` ≤ ~2/3 of L1D; MC: A block `MC·KC·4 B` ≤ ~½ of L2; NC: B panel in L3.

```python
# derive a starting tile from the register file (all values are per-ISA constants)
def tile_fits(MR, NR, lanes, regs, a_regs=1):          # NR in floats, lanes = floats per vector
    nrv = NR // lanes
    return MR * nrv + nrv + a_regs <= regs              # accumulators + B vectors + A operand(s)
assert tile_fits(6, 16, 8, 16)        # AVX2:    12 + 2 + 1 = 15 <= 16
assert tile_fits(14, 32, 16, 32, 0)   # AVX-512: 28 + 2      = 30 <= 32  (A is a {1to16} memory operand)
assert not tile_fits(7, 16, 8, 16)    # AVX2 7x16 needs 17 registers -> spills
def kc_max(l1d_bytes, NR, frac=2/3): return int(l1d_bytes * frac) // (NR * 4)   # B sliver KC*NR*4 B
print(kc_max(48*1024, 32))            # 48 KB L1D, NR=32 -> 256 (the tested value); a 32 KB L1D gives 170 -> use 128-160
```

## Table

| Tier / CPU | Tile (MR × NR) | Registers used | Notes |
|---|---|---|---|
| x86-avx2 (Zen 1–3, Intel client) | **6 × 16** (6 rows × 2 ymm) | 12 acc + 2 B + 1 A = 15/16 | verified; 75–115 GFLOP/s hot-L1 on the test VM; named variables — an accumulator array spills at `-O2` — [[ts-accumulator-spills-and-register-pressure]] |
| x86-avx512 (Zen 4/5, Skylake-X…SPR) | **14 × 32** (14 rows × 2 zmm) | 28 acc + 2 B = 30/32; A as `{1to16}` broadcast operand | verified; 150–200 GFLOP/s hot-L1; on 1-FMA parts (Tiger Lake…) the peak is half, tile unchanged |
| x86-amx (Sapphire Rapids+) | **32 × 32** as 2 × 2 tiles of 16 × 16 (bf16) | 4 C + 2 A + 2 B = 8/8 tiles | verified correct; ~530 GFLOP/s one thread, un-pipelined — [[tech-amx-tiles]]; KC step 32 (bf16) / 64 (int8) |
| arm-neon (Graviton2, Altra, Pi 5) | **8 × 12** (8 rows × 3 q) using lane-FMA `vfmaq_laneq_f32` | 24 acc + A (2 q) + B (3 q) = 29/32 | the BLIS/OpenBLAS AArch64 shape (not run here) |
| arm-neon wide cores (Apple M1–M3, Oryon: 4 × 128-bit FMA) | 8 × 12 or larger; more accumulators in flight (≥ 12–16 chains) | same | latency 3–4 × 4 pipes; needs deeper unroll than N1 |
| arm-sve (Graviton3: 256-bit; Graviton4/Grace: 128-bit) | `MR × (NRv·VL)` with `NRv = 3` and MR ≈ 8 | 24 acc + B + A | write in vector units, not floats — [[tech-sve-vector-length-agnostic]]; tile in floats changes with VL |
| arm-sme (Apple M4/M5, SVL 512) | 16 × 16 fp32 per ZA tile; 2 × 2 tiles = **32 × 32** | ZA0–ZA3 | one `fmopa` = 256 FMA; one-tile `fmopa` verified under QEMU; multi-tile loop not run — [[tech-arm-sme-streaming-mode]] |

## Cache blocking by CPU class (typical, not measured per part)

| Class | L1D | L2 | KC | MC |
|---|---|---|---|---|
| Zen 3 | 32 KB | 512 KB | 128–256 | 96–192 |
| Zen 4/5 | 32/48 KB | 1 MB | 256 | 192–384 |
| Intel client P-core (Golden/Raptor/Lion Cove) | 48 KB | 1.25–3 MB | 256 | 192–384 |
| Sapphire Rapids+ | 48 KB | 2 MB | 256–512 | 384–768 |
| Apple P-core | 128 KB | 12–16 MB shared per cluster | 512 | 768+ |
| Graviton3 / 4 | 64 KB | 1 / 2 MB | 256–512 | 384–768 |

The tested blocked SGEMM used KC = 256, MC = 14 × 28 = 392, NC = 1024 on a Sapphire Rapids-class core (48 KB L1D, 2 MB L2) and reached 120–168 GFLOP/s single-thread — parity with OpenBLAS on that shape. Read cache sizes from `lscpu -C`, `sysctl hw.l1dcachesize`, or `cpu_info.py`, then sweep KC/MC ±2× and keep the best.

## Edges and packing

- Pad M and N to multiples of the tile **in the packed buffers** (zero-fill), so the micro-kernel never needs a tail; write back only the valid part. The verified code requires divisible sizes and says so.
- Pack A into MR-wide column slivers (`A[k·MR + i]`) and B into NR-wide row slivers (`B[k·NR + j]`); the micro-kernel reads both contiguously.
- Pack once and reuse: weights packed offline (LLM inference) turn the packing loop into a no-op.
- For int8 and AMX, use the instruction's native layout (`[k/4][n][4]`) — [[tech-int8-vnni-dotprod-quantization]].

## Threading

Split the **jc** (N) or **ic** (M) loop across threads; each thread packs its own A block, B panel is shared inside an L2/L3 domain. Bind threads to the cache hierarchy (CCD on Zen, cluster on Apple) — [[tech-threading-openmp-affinity-numa]].
