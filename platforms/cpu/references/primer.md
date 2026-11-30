# Primer — topic map (symptom / feature → page id)

## Which CPU am I on?
`python3 scripts/detect_cpu.py` (any OS) → model, cores, ISA flags, **wiki tier**. By hand: Linux `lscpu`; macOS `sysctl -n machdep.cpu.brand_string` and `sysctl hw.optional.arm`; Windows `Get-CimInstance Win32_Processor`. Details and flag names in `hw-identify-your-cpu`.
Specs for a model: `python3 scripts/cpu_info.py <name>` (`hw-cpu-spec-lookup`). Family pages: `hw-intel-core-client`, `hw-intel-xeon-avx512-amx`, `hw-amd-zen`, `hw-apple-silicon`, `hw-arm-neoverse-graviton`, `hw-snapdragon-x-and-small-arm`; side-by-side in `hw-isa-comparison`.

## Hardware features
| Question | Page |
|---|---|
| Does it have X (AVX-512, VNNI, AMX, SVE, SME, i8mm, bf16, fp16)? | `hw-isa-comparison` |
| L1/L2/L3 sizes, line size, page size, bandwidth per core | `hw-cpu-memory-hierarchy` |
| Compiler names/flags per CPU, `-march=x86-64-v3`, `-mcpu=` | `hw-cpu-toolchain-support` |
| Peak FLOP/s, ridge point, decode ceiling for a model | `hw-cpu-spec-lookup`, `pat-roofline-and-bandwidth-budget-cpu` |

## Writing kernels
| Task | Pages |
|---|---|
| Intrinsics for my ISA (load/FMA/reduce/tail/shuffle) | `tech-simd-intrinsics-by-isa` |
| Make the compiler vectorize; flags | `tech-autovectorization-and-compiler-flags` |
| One source for x86 + Arm | `tech-portable-simd-highway` |
| One binary for many CPUs | `tech-runtime-dispatch-and-multiversioning` |
| GEMM | `tech-gemm-microkernel-and-blocking`, `pat-gemm-tile-configs-by-isa`, `tech-libraries-and-when-not-to-write-kernels` |
| Transpose, strided access, tiling | `tech-cache-blocking-and-tiling` |
| int8 / quantized matmul | `tech-int8-vnni-dotprod-quantization`, `pat-int8-matmul-with-zero-points` |
| AMX (Sapphire Rapids+) | `tech-amx-tiles` |
| SME (Apple M4/M5) | `tech-arm-sme-streaming-mode` |
| SVE (Graviton3/4, Grace) | `tech-sve-vector-length-agnostic` |
| bf16 / fp16 | `tech-bf16-fp16-mixed-precision-cpu` |
| Softmax, exp, layernorm, epilogue fusion | `tech-softmax-exp-elementwise-fusion` |
| Reduction order, FMA contraction, denormals | `tech-reductions-and-numerics` |
| Bandwidth-bound loops | `tech-prefetch-nontemporal-and-huge-pages`, `pat-roofline-and-bandwidth-budget-cpu` |
| LLM decode on CPU | `pat-decode-gemv-memory-bound-cpu` |
| Threads, affinity, NUMA, hybrid cores | `tech-threading-openmp-affinity-numa` |

## Measuring
`tech-benchmarking-methodology-cpu`, `tech-profiling-perf-vtune-uprof`; verified programs and observed numbers in `examples/README.md`.

## Symptoms
| Symptom | Page |
|---|---|
| "Illegal instruction" / SIGILL / 0xC000001D | `ts-illegal-instruction-sigill` |
| AVX-512 missing on my Intel laptop/desktop | `ts-avx512-missing-on-hybrid-intel` |
| x86 app slow on M-series Mac / Snapdragon X | `ts-x86-emulation-on-arm` |
| Threads slow each other down | `ts-false-sharing-and-line-size`, `ts-thread-oversubscription` |
| Scaling stops at one socket / CCD | `ts-numa-and-ccd-misplacement` |
| Sudden 10–100x slowdown on tiny values | `ts-denormal-slowdowns` |
| Micro-kernel at 30–50% of peak | `ts-accumulator-spills-and-register-pressure` |
| int8 result wrong on AVX2 only | `ts-avx2-maddubs-saturation` |
| My kernel is slower than OpenBLAS/MKL | `ts-slower-than-blas-library` |
| Laptop: slow on battery / after a minute | `ts-cpu-laptop-power-thermal` |

## Translating GPU or server advice to a CPU
| GPU / server idea | CPU counterpart |
|---|---|
| Tensor core `mma` | AMX tile (`tdpbf16ps`), SME `fmopa` into ZA, or `vpdpbusd` / `sdot` / `smmla` — see the three pages above |
| Warp (32 lanes) | one SIMD vector (8/16 fp32 lanes on AVX2/AVX-512, 4 on NEON, VL/32 on SVE) |
| Shared memory tiling | L1/L2 blocking with packed panels (`tech-gemm-microkernel-and-blocking`) |
| Coalesced loads | unit-stride, 64-byte (128 on Apple) aligned vectors, no false sharing |
| Occupancy | register budget per micro-kernel (16/32 vector registers) — `ts-accumulator-spills-and-register-pressure` |
| SM count | physical cores (not vCPUs) in one cache/NUMA domain |
