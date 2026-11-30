# Verified examples

Small, self-contained programs that back the code snippets in the wiki. Run everything that fits your machine:

```
bash examples/run_examples.sh
```

## What "verified" means here

Each program checks its own result against a scalar/double reference and exits non-zero on mismatch.

- **x86 programs ran natively** on a Sapphire Rapids-class Xeon VM (2 vCPUs, ~3.5 GHz by a dependent-add calibration; flags include AVX-512, AVX-VNNI, AVX512-BF16/FP16, AMX) with GCC 13.3 and Clang 18.1.3.
- **Arm programs ran under QEMU 8.2 user-mode emulation** (`qemu-aarch64 -cpu max`, SVE vector lengths 128/256/512 bits, SME streaming vector lengths 128/256/512 bits). This proves **correctness only**, not speed, and not behavior on a specific Arm core (Apple M4's SME unit, Graviton, Oryon were not available).
- Timings come from a **shared, noisy VM**: the same binary varied by ±30% between runs. Trust the trends, not the digits.

## Results seen (one VM, GCC 13 / Clang 18)

| Program | What was checked | Observed |
|---|---|---|
| `x86_sgemm_ukernel.cpp` | AVX2 6x16 and AVX-512 14x32 micro-kernels vs double reference | all correct; AVX2 named-variable kernel ~75–115 GFLOP/s, AVX-512 ~150–200 GFLOP/s (about 2x); **accumulators held in an array** ran 2–3.5x slower under GCC -O2 (33 vs 75–100 GFLOP/s AVX2; 49 vs 188 AVX-512) because of stack spills |
| `x86_int8_dot.cpp` | `vpdpbusd` (512-bit and AVX-VNNI), AVX2 `maddubs` path | VNNI exact; AVX2 `maddubs` **saturated** for 255 x 127 inputs (67,106,816 instead of 132,648,960) |
| `x86_amx_gemm.cpp` | AMX bf16 32x32 tile GEMM, int8 16x16x64 tile | both correct; ~530 GFLOP/s one thread, hot cache, naive pipelining (about 2.7x the AVX-512 fp32 kernel; far below the architectural peak) |
| `x86_denormals.cpp` | subnormal slowdown, FTZ+DAZ | 52x faster with FTZ+DAZ on (0.178 s -> 0.003 s) |
| `false_sharing.cpp` | adjacent vs padded counters, 2 threads | 0.55 s adjacent vs 0.07 s padded (8x) |
| `x86_stream_triad_nt.cpp` | regular vs non-temporal stores, 512 MB arrays | +28–30% useful bandwidth with streaming stores (13.1 -> 16.8 GB/s one thread; 26.3 -> 34.3 two threads) |
| `x86_simd_basics.cpp` | AVX2 4-accumulator dot, AVX-512 masked-tail dot, 8x8 transpose, awkward tail sizes | all correct |
| `x86_sgemm_blocked.cpp` | full BLIS-style blocked SGEMM (packing + 5 loops + the 14x32 kernel), 1008x1024x1024 | max error 6.5e-6; **120–168 GFLOP/s** single thread vs **122.6 GFLOP/s** for NumPy/OpenBLAS 0.3.34 single thread on the same VM (parity for this one shape) |
| `x86_softmax_exp.cpp` | AVX2 `expf` (Cephes-style) and fused softmax | max relative error 1.15e-7 (about one fp32 ulp) over [-80, 20]; softmax 4.2x faster than scalar `std::exp` |
| `x86_transpose_blocking.cpp` | naive vs 32x32 blocked vs blocked + AVX2 8x8, 4096x4096 floats | 0.223 s -> 0.064 s -> 0.027 s (8.3x) |
| `dispatch_target_clones.cpp` | `target_clones` and a manual `__builtin_cpu_supports` resolver | picked AVX-512 here; `nm` shows `.avx512f`, `.avx2`, `.default` clones plus a resolver |
| `linux_hugepage_random_access.cpp` | 4 KiB pages vs transparent huge pages, 40M random loads over 1 GiB | 1.4–1.75x faster with THP (AnonHugePages confirmed 1 GiB); THP mode was `madvise` |
| `highway_dot.cpp` | Highway 1.0.7 dynamic dispatch | chose AVX3_SPR; result correct |
| `arm_neon_basics.c` | NEON fp32 dot, fp16 FMA, FPCR.FZ flush-to-zero | correct under QEMU; FZ off keeps `0x000571cc` (subnormal), FZ on gives `0`. **Pitfall found while writing it:** with FZ on, even `fcmp`/`printf` of a subnormal read it as zero (the `fcvt` conversion was not tested separately) and GCC sank those below the `msr fpcr`, so the test classifies results by integer bit pattern |
| `arm_neon_dotprod_i8mm.c` | `sdot`, `smmla` | exact |
| `arm_sve_vla.c` | SVE VLA saxpy and dot at 128/256/512-bit | identical, correct results at every length |
| `arm_sme_fmopa.c` | SME `fmopa` into a ZA tile, inline asm | correct at SVL 128/256/512 (512-bit = M4's 16x16 fp32 tile) |

Re-measure on your own hardware before drawing conclusions; none of this was run on AMD, Apple, Graviton or Snapdragon silicon.
