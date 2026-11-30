---
id: tech-libraries-and-when-not-to-write-kernels
type: technique
title: Libraries first — BLAS, oneDNN, XNNPACK, KleidiAI, Accelerate, llama.cpp — and when a custom kernel is worth it
architecture: [all]
tags: [openblas, blis, mkl, onednn, xnnpack, kleidiai, highway, llama-cpp, pytorch, onnx, gemm, llm-inference, portability]
confidence: medium
evidence_basis: knowledge
needs_verification: true
see_also: [tech-gemm-microkernel-and-blocking, ts-slower-than-blas-library, tech-portable-simd-highway, tech-amx-tiles, tech-arm-sme-streaming-mode, tech-int8-vnni-dotprod-quantization, pat-decode-gemv-memory-bound-cpu]
---

# Use a library first

Vendor and open-source libraries already carry per-CPU micro-kernels, edge handling, threading and dispatch. The test in this wiki: a hand-written BLIS-style SGEMM reached **parity** (120–168 vs 122.6 GFLOP/s) with OpenBLAS on one square shape on one VM — it took 60 lines of kernel plus packing for a single shape and a single thread ([[tech-gemm-microkernel-and-blocking]]). Parity on one shape is not a replacement for a library.

| Need | Option | Notes |
|---|---|---|
| dense fp32/fp64 GEMM, LAPACK | **OpenBLAS** (`DYNAMIC_ARCH=1` builds all kernels, picks at run time), **oneMKL** (Intel; fastest on Intel, benchmark on AMD for your version), **BLIS / AOCL-BLAS** (AMD-tuned), **Accelerate** (Apple; uses the matrix unit — AMX/SME — on Apple Silicon), **Arm Performance Libraries** (Arm servers) | link one BLAS; set thread counts — [[ts-thread-oversubscription]] |
| NumPy / SciPy / PyTorch CPU | ship with OpenBLAS/MKL/oneDNN | `numpy.show_config()`, `torch.__config__.show()` tell which; PyTorch on x86 uses oneDNN (AMX for bf16/int8 on Sapphire Rapids+) |
| conv, inner product, bf16/int8 primitives | **oneDNN** (x86; Arm via Arm Compute Library backend), **XNNPACK** (mobile/web/TFLite), **ONNX Runtime** (MLAS + optional oneDNN/XNNPACK/KleidiAI) | `ONEDNN_VERBOSE=1` prints the chosen implementation (`avx512_core_amx`, `avx2`, ...) |
| Arm int8/bf16/fp16 matmul micro-kernels | **KleidiAI**, **Arm Compute Library** | SME/SME2 and i8mm/dotprod variants; used under llama.cpp, XNNPACK, MediaPipe, ExecuTorch (version-dependent) |
| LLM inference on CPU | **llama.cpp / ggml** (hand-written quantized kernels, runtime ISA detection, Arm i8mm paths), **OpenVINO**, **oneDNN**, **ONNX Runtime** | the performance determinant is memory bandwidth for decode — [[pat-decode-gemv-memory-bound-cpu]] |
| portable SIMD code you write | **Highway**, xsimd, `std::experimental::simd`, ISPC | one source, per-target compilation — [[tech-portable-simd-highway]] |
| tensor expressions / small linear algebra | **Eigen**, Blaze, libxsmm (small-matrix JIT) | small fixed sizes are where general BLAS is weakest |

## Find out what you are actually calling

```bash
python3 -c "import numpy; numpy.show_config()"                      # which BLAS (OpenBLAS / MKL / Accelerate) and its CPU dispatch
python3 -c "import torch; print(torch.__config__.show())"          # oneDNN / MKL / OpenMP in this PyTorch build
ONEDNN_VERBOSE=1 python3 model.py 2>&1 | grep -m5 -E 'exec|isa'     # primitive + ISA actually selected (avx2, avx512_core_amx, ...)
OPENBLAS_NUM_THREADS=1 python3 bench.py                              # single-thread library baseline for fair comparison
OPENBLAS_VERBOSE=2 python3 -c "import numpy"                          # prints the detected core type (OpenBLAS)
```

## When a custom kernel is justified

1. **Shape or layout the library lacks:** tiny matrices (< ~64), batched small GEMMs, odd quantization formats (block-wise 4-bit with scales), fused epilogues (bias + activation + dequantize + residual), non-standard layouts.
2. **Fusion across ops** removes memory traffic that the library's separate calls cannot — [[tech-softmax-exp-elementwise-fusion]].
3. **A missing ISA path** in the library for your CPU (new core, SME, AMX-FP16) — use it as a stop-gap and file the library issue.
4. **Deployment constraints:** no external dependencies, static linking, WASM, or an embedded target.

If none applies, call the library and spend the time on data layout, thread placement and batching.

## Procedure before writing a kernel

1. Benchmark the library on your exact shapes, threads and CPU. Record GFLOP/s and bandwidth fractions.
2. Compute the roofline limit — [[pat-roofline-and-bandwidth-budget-cpu]]. If the library is at ≥ 80% of it, stop.
3. If a gap exists: find out *why* (single thread? small `M`? denormals? wrong thread count?) — [[ts-slower-than-blas-library]] lists the usual causes in reverse (why your code is slower).
4. Write the smallest kernel that closes the gap, check it against the library output on random and extreme inputs, keep the library path as the fallback.

## Version caveats

Library capabilities move quickly (new ISA kernels in each release of OpenBLAS, oneDNN, ggml, KleidiAI, Accelerate). Treat the table as the structure of the ecosystem and confirm feature support against current release notes before deciding.
