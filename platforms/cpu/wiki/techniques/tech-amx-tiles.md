---
id: tech-amx-tiles
type: technique
title: Intel AMX — enabling tiles on Linux, VNNI B layout, 2x2 tile blocking (bf16 and int8)
architecture: [x86-amx]
tags: [amx, bf16, int8, xeon, gemm, microkernel, linux, intrinsics, quantization, onednn, llm-inference]
confidence: high
evidence_basis: official-doc+knowledge
see_also: [hw-intel-xeon-avx512-amx, tech-int8-vnni-dotprod-quantization, pat-gemm-tile-configs-by-isa, tech-runtime-dispatch-and-multiversioning, tech-libraries-and-when-not-to-write-kernels, ts-illegal-instruction-sigill]
---

# Intel AMX

Present on Sapphire Rapids, Emerald Rapids and Granite Rapids Xeons (not on any client part, not on Sierra Forest / Xeon 6 E, not on AMD or Arm). Eight tile registers `tmm0..tmm7`, each up to 16 rows x 64 bytes (1 KB). Compute instructions work on whole tiles:

| Instruction (intrinsic) | A tile | B tile | C tile | MACs |
|---|---|---|---|---|
| `tdpbf16ps` (`_tile_dpbf16ps`) | 16 x 32 bf16 | 16 x 32 bf16 pairs ("VNNI" layout, 16 rows = K/2) | 16 x 16 fp32 | 16·16·32 = 8192 |
| `tdpbssd` / `tdpbsud` / `tdpbusd` / `tdpbuud` | 16 x 64 int8 | 16 x 64 int8 (K/4 rows x 4 bytes per column) | 16 x 16 int32 | 16·16·64 = 16384 |
| `tdpfp16ps` (`-mamx-fp16`, Granite Rapids+) | 16 x 32 fp16 | VNNI layout | 16 x 16 fp32 | 8192 |

Intel quotes 1024 bf16 and 2048 int8 operations per cycle per core — the architectural ceiling for one tile instruction every 16 cycles.

## Enabling AMX (Linux): a permission call is mandatory

The kernel does not hand out the large tile state to every process. Before the first tile instruction (Linux ≥ 5.16):

```cpp
#include <sys/syscall.h>
#include <unistd.h>
struct alignas(64) TileCfg { uint8_t palette_id, start_row, reserved[14]; uint16_t colsb[16]; uint8_t rows[16]; };

static bool amx_enable(int rows = 16, int colsb = 64) {
  if (syscall(SYS_arch_prctl, 0x1023 /*ARCH_REQ_XCOMP_PERM*/, 18 /*XFEATURE_XTILEDATA*/) != 0) return false;
  TileCfg cfg; memset(&cfg, 0, sizeof cfg);
  cfg.palette_id = 1;
  for (int t = 0; t < 8; ++t) { cfg.rows[t] = rows; cfg.colsb[t] = colsb; }
  _tile_loadconfig(&cfg);                      // per thread: every worker thread loads the config before use
  return true;
}
```

Request permission once per process before starting worker threads; each thread loads the tile configuration itself and calls `_tile_release()` when finished. Without the permission call the first tile instruction raises SIGILL even though `lscpu` lists `amx_tile`. Containers and VMs may mask the flags or the syscall — [[ts-illegal-instruction-sigill]]. Windows needs no call on supported builds, but check the OS version.

Build flags: `-mamx-tile -mamx-bf16 -mamx-int8` (GCC ≥ 11, Clang ≥ 12); `-mamx-fp16` needs GCC ≥ 13 / Clang ≥ 16.

## Layouts

- **A** (activations) is ordinary row-major: tile row = one matrix row, 32 bf16 / 64 int8 elements.
- **B** (weights) must be in **VNNI layout**: for bf16 `Bv[k/2][n][2]` — consecutive k pairs of one output column adjacent; for int8 `Bv[k/4][n][4]`. Pack weights once at load time.
- **C** is a 16 x 16 fp32 (or int32) tile.

## bf16 32 x 32 block with four accumulator tiles (verified on hardware)

Eight tiles = 4 C tiles (2 x 2) + 2 A tiles + 2 B tiles, so one pass loads 4 tiles for 4 tile-multiplies:

```cpp
// C[32x32] += A[32xK] * B[Kx32]; A row-major bf16 (lda = K), Bv0/Bv1 = VNNI-packed columns 0..15 and 16..31; K % 32 == 0
_tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
for (int k = 0; k < K; k += 32) {
  _tile_loadd(4, A + k, K * 2);                       // rows 0..15
  _tile_loadd(5, A + (size_t)16 * K + k, K * 2);      // rows 16..31
  _tile_loadd(6, Bv0 + (size_t)(k / 2) * 32, 64);     // columns 0..15
  _tile_loadd(7, Bv1 + (size_t)(k / 2) * 32, 64);     // columns 16..31
  _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7);
  _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7);
}
_tile_stored(0, C, 128);       _tile_stored(1, C + 16, 128);
_tile_stored(2, C + 16 * 32, 128); _tile_stored(3, C + 16 * 32 + 16, 128);
```

int8 (`examples/x86_amx_gemm.cpp`): `_tile_zero(0); _tile_loadd(1, Ai, 64); _tile_loadd(2, Bvi, 64); _tile_dpbssd(0, 1, 2); _tile_stored(0, Ci, 64);` with `Bvi[(k/4)*64 + n*4 + (k&3)] = B[k][n]`.

## What was measured

Sapphire Rapids-class VM, GCC 13, one thread: both kernels are numerically correct (bf16 max error < 1e-3 against a double reference using bf16-exact inputs; int8 exact). The bf16 kernel ran at **~530 GFLOP/s** with a hot cache and no software pipelining, about **2.7x the AVX-512 fp32 micro-kernel** on the same machine and **about 15% of the architectural ceiling** (1024 flops/cycle at ~3.5 GHz ≈ 3.6 TFLOP/s). Reaching the ceiling takes software-pipelined tile loads, larger K blocking so loads are hidden, and L2-resident panels. Treat 530 as "AMX works and is already faster than AVX-512", not as a limit.

## Practical advice

1. **Use a library first.** oneDNN (behind PyTorch/IPEX, TensorFlow, OpenVINO, ONNX Runtime) selects AMX automatically for bf16/int8 — `ONEDNN_VERBOSE=1` shows an `avx512_core_amx` kernel when it does — [[tech-libraries-and-when-not-to-write-kernels]].
2. **Tile shapes are configurable**: partial tiles (fewer rows/cols) handle edges without masks; changing the config (`_tile_loadconfig`) is expensive, so choose one config per kernel and keep it.
3. **Save/restore cost**: tile state is 8 KB per thread; thread switches and `XSAVE` of dirty tile state are costly — release tiles (`_tile_release`) when leaving AMX code.
4. **Frequency**: sustained AMX can lower core clocks; measure under the real load — [[tech-benchmarking-methodology-cpu]].
5. **Dispatch**: check the CPU flag **and** that the permission call succeeds; fall back to AVX-512 VNNI otherwise — [[tech-runtime-dispatch-and-multiversioning]].
6. Prefetch the next A/B tiles into L1/L2 (`_mm_prefetch`) while the current tile multiplies run.
