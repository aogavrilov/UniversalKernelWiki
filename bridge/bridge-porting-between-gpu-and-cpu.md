---
id: bridge-porting-between-gpu-and-cpu
type: bridge
title: Porting or dispatching a kernel between GPU and CPU — decide, translate the plan, match the numerics, benchmark both fairly
platforms: [hopper-blackwell, small-nvidia, cpu]
tags: [porting, dispatch, cuda-to-cpu, cpu-to-cuda, numerics, correctness, benchmarking, libraries, fallback, multiversioning]
confidence: medium
evidence_basis: synthesis
see_also: [bridge-simt-simd-concept-map, bridge-roofline-across-platforms, bridge-quantization-ladders]
---

# Moving a kernel between GPU and CPU

A checklist for the common requests: "give this CUDA kernel a CPU fallback", "what would this CPU loop look like on a GPU", "which device should run this op".

## 1. Decide before you port

1. Classify the operation on **both** targets with the roofline: bytes moved, FLOPs, and each target's bandwidth and ridge — [[bridge-roofline-across-platforms]]. A memory-bound op runs at roughly the ratio of the two memory bandwidths, whatever the FLOP ratio says: `kw.py compare <cpu> <gpu> --model-gb <bytes in GB>` prints both ceilings.
2. Count the data movement the roofline does not see: if the tensors live on the other device, the transfer can dominate. None of the three wikis measures PCIe or CPU↔GPU link bandwidth; use the vendor numbers for the actual machine (and see [[bridge-grace-gpu-superchips]] for the coverage gap on superchips).
3. Use a library before writing anything. CPU: BLAS, oneDNN, XNNPACK, KleidiAI, llama.cpp — [[cpu:tech-libraries-and-when-not-to-write-kernels]], [[cpu:ts-slower-than-blas-library]]. GPU: cuBLAS and CUTLASS / CuTe — [[small-nvidia:tech-cutlass-cute-on-legacy]], [[hopper-blackwell:lang-cute-dsl]]. A custom kernel is justified by an odd shape, a fused epilogue or a quantization format the library lacks.

## 2. Translate the plan, not the code

Write down what is blocked, where each tile is staged, what stays in registers, where the reduction happens, and how work is split across cores / SMs; map each item with [[bridge-simt-simd-concept-map]]; then **re-derive every constant** (tile sizes, unroll, threads per block or per core, vector width) from the target's own pages and spec rows: [[small-nvidia:pat-gemm-tile-configs-by-arch]] and [[cpu:pat-gemm-tile-configs-by-isa]] show how different the starting points are.

Portable-source options the wikis cover: Triton for GPU kernels ([[hopper-blackwell:lang-triton]], [[small-nvidia:tech-triton-on-legacy-gpus]]); Google Highway for one SIMD source across AVX2 / AVX-512 / NEON / SVE ([[cpu:tech-portable-simd-highway]]). Neither makes the *tuning* portable.

## 3. Match the numerics before comparing speed

A ported kernel that "does not match" usually differs in summation order or rounding, not in logic:

- Different number of lanes, accumulators, threads, or SVE vector length changes the partial sums; FMA contraction changes where rounding happens; fast-math reassociates — [[cpu:tech-reductions-and-numerics]].
- Narrow intermediates differ by target: fp16 overflow on GPUs without bf16 ([[small-nvidia:ts-fp16-overflow-nan]]), `vpmaddubsw` saturation on AVX2 ([[cpu:ts-avx2-maddubs-saturation]]) — [[bridge-quantization-ladders]].
- Subnormal handling can differ (and costs 10–100× on CPUs when it is not flushed) — [[cpu:ts-denormal-slowdowns]].

Test against a **double-precision reference** with a tolerance of a few ulp × √n, on awkward sizes (0, 1, 7, 33, 1003) because tails are where the order differs; accumulate in fp32 for fp16 / bf16 inputs on both sides.

## 4. Benchmark both sides by the same protocol

Warm up, time many iterations, report the median and spread over several repeats, alternate A/B runs, and **record the clock** of the run. GPU: CUDA events, SM clock, power and temperature — [[small-nvidia:tech-benchmarking-methodology]]; laptops and T4 throttle — [[small-nvidia:ts-laptop-3080-power-thermal]], [[small-nvidia:ts-t4-clock-throttling]]. CPU: pin threads, fix or measure the frequency, avoid dead-code elimination, mind hybrid P/E cores and cloud noise — [[cpu:tech-benchmarking-methodology-cpu]]. Compare each against its library baseline in the same session; a speed-up over a naive baseline is not a result.

## 5. Ship both paths safely

- GPU: build for the architectures you will meet and dispatch on compute capability; "no kernel image is available" is an architecture mismatch — [[small-nvidia:hw-cuda-toolchain-support]], [[small-nvidia:ts-no-kernel-image-available]].
- CPU: detect the ISA at run time and dispatch per translation unit or with `target_clones`; check OS support for AMX and SVE state; "Illegal instruction" means the binary used an extension the CPU or OS lacks — [[cpu:tech-runtime-dispatch-and-multiversioning]], [[cpu:ts-illegal-instruction-sigill]].
- Detect which machine you are on: `python3 scripts/kw.py detect`.

```bash
python3 scripts/kw.py compare "EPYC 9654" "RTX 4090" "H100 SXM5" --model-gb 4.5     # memory-bound ceilings of the candidates
python3 scripts/kw.py query "dispatch" --platform cpu --compact
python3 scripts/kw.py query "no kernel image" --platform small --compact
```
