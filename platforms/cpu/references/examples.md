# Worked query patterns

## 1. "Write a fast SGEMM / dot product for my Ryzen 9 7950X"
```
python3 scripts/cpu_info.py "Ryzen 9 7950X"
python3 scripts/query.py "gemm" --arch zen4 --compact
python3 scripts/get_page.py tech-gemm-microkernel-and-blocking
python3 scripts/get_page.py pat-gemm-tile-configs-by-isa
```
Answer: tier `x86-avx512` but Zen 4 runs 512-bit ops on a 256-bit datapath (same 32 FP32 FLOP/cycle as AVX2); use the 14x32 or 6x16 micro-kernel with named accumulators, KC≈256 for the 32 KB L1 (re-tune), runtime-dispatch AVX-512 vs AVX2, compare against OpenBLAS/BLIS first. Measurement plan: single-thread GFLOP/s vs the 2.9 TFLOPS peak ÷ 16 cores.

## 2. "My binary crashes with illegal instruction on an i9-14900K"
`ts-illegal-instruction-sigill`, `ts-avx512-missing-on-hybrid-intel`: 12th–14th gen and Core Ultra have no AVX-512; build for `x86-64-v3` and dispatch; AVX2 + AVX-VNNI path for int8.

## 3. "What is SME on my M4 and how do I use it?"
`tech-arm-sme-streaming-mode`, `hw-apple-silicon`: streaming mode only, 512-bit SVL (16x16 fp32 tile), `smstart`/`smstop`, use ACLE or Accelerate/KleidiAI rather than raw assembly; no SVE outside streaming mode; verified only at semantic level under QEMU.

## 4. "SVE on Graviton3 vs Graviton4"
`tech-sve-vector-length-agnostic`, `hw-arm-neoverse-graviton`: 256-bit vs 128-bit SVE2; write VLA loops (`svcntw`, `svwhilelt`), never hard-code lanes, reduction order differs.

## 5. "int8 model gives wrong answers on my old Ryzen but not on the server"
`ts-avx2-maddubs-saturation`, `tech-int8-vnni-dotprod-quantization`: Zen 3 has no VNNI; the AVX2 `maddubs` path saturates at 255x127 pairs. Bound activations to 7 bits or widen before multiplying.

## 6. "How fast can a 7B Q4 model decode on my Mac / my EPYC?"
```
python3 scripts/cpu_info.py "M4 Pro" "EPYC 9654" --model-gb 4.5
```
`pat-decode-gemv-memory-bound-cpu`: M4 Pro ≤ 61 tok/s at 100% of 273 GB/s (≈ 36–49 real); EPYC 9654 ≤ 102 tok/s on paper but only if threads and pages spread over all 12 channels (`ts-numa-and-ccd-misplacement`). Upper bounds from spec bandwidth; none measured here.

## 7. "I compiled with -O3 and the dot-product loop is still slow"
`tech-autovectorization-and-compiler-flags`: without `-ffast-math` or `omp simd reduction` GCC vectorizes the multiplies but keeps a serial `vaddss` chain (tested); check the report flags and the assembly.

## 8. "Threads stop scaling on a 2-socket Xeon"
`tech-threading-openmp-affinity-numa`, `ts-numa-and-ccd-misplacement`: parallel first-touch, `OMP_PLACES=cores OMP_PROC_BIND=spread`, SNC mode, interleave shared weights.

## 9. "Docker x86 image is very slow on my M2 MacBook / Snapdragon laptop"
`ts-x86-emulation-on-arm`: emulated; rebuild native arm64; Rosetta/Prism expose AVX2 but not AVX-512 and give no SIMD speed-up.

## 10. "Shipping one binary for AVX2, AVX-512 and AMX machines"
`tech-runtime-dispatch-and-multiversioning`, `tech-amx-tiles`, `tech-portable-simd-highway`: baseline `x86-64-v3`, per-ISA translation units, `__builtin_cpu_supports`, AMX permission call, test every tier in CI (QEMU/Intel SDE).

## 11. "Benchmarks on my laptop differ every run"
`tech-benchmarking-methodology-cpu`, `ts-cpu-laptop-power-thermal`: plug in, fix the governor, warm up, report min/median/spread, alternate A/B runs, record the observed clock.

## 12. "Which CPU is this machine, and what tier?"
```
python3 scripts/detect_cpu.py
```
Then `hw-identify-your-cpu`. (Cloud VMs may hide AVX-512/AMX flags; trust what the guest reports.)

## 13. "Port my AVX2 kernel to NEON (Apple, Graviton2, Snapdragon X)"
`tech-simd-intrinsics-by-isa`: FMA operand order is `vfmaq_f32(acc, a, b)`; no gather; use `vfmaq_laneq_f32` for the broadcast; 8x12 tile with lane-FMA; add `sdot`/`smmla` for int8 — or write once with Highway (`tech-portable-simd-highway`).

## 14. "Is AMX worth it for bf16 inference on Sapphire Rapids?"
`tech-amx-tiles`, `hw-intel-xeon-avx512-amx`: a naive 2x2-tile kernel already ran ~2.7x faster than the AVX-512 fp32 kernel on the test VM (530 GFLOP/s, ≈15% of the architectural ceiling); use oneDNN (`ONEDNN_VERBOSE=1` shows the AMX path) before writing tiles.

## 15. "Test failing: results differ by 1e-7 between my AVX2 and NEON builds"
`tech-reductions-and-numerics`: summation order and FMA contraction (`-ffp-contract`) differ; compare against a double reference with an ulp-scaled tolerance.
