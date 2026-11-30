---
id: hw-arm-neoverse-graviton
type: hardware
title: Arm Neoverse servers — N1/V1/V2/V3, AWS Graviton 2–5, NVIDIA Grace, Altra: SVE widths and cloud thread counts
architecture: [arm-neon, arm-sve]
tags: [neoverse, graviton, aarch64, neon, sve, bf16, i8mm, dotprod, bandwidth, numa, kleidiai]
confidence: medium
evidence_basis: web-checked
needs_verification: true
see_also: [hw-isa-comparison, tech-sve-vector-length-agnostic, tech-int8-vnni-dotprod-quantization, tech-runtime-dispatch-and-multiversioning, hw-cpu-spec-lookup]
---

# Neoverse and cloud Arm CPUs

| Core | ISA | NEON / SVE | Used in |
|---|---|---|---|
| Neoverse N1 | Armv8.2-A | 2 x 128-bit NEON, **dotprod + fp16**, no SVE, no bf16/i8mm | Graviton2 (64 cores, 8 x DDR4), Ampere Altra |
| Neoverse N2 | Armv9.0-A | **SVE2 128-bit** | Azure Cobalt 100, Alibaba Yitian 710 |
| Neoverse V1 | Armv8.4-A (+8.6 parts) | **SVE 2 x 256-bit**, bf16, i8mm | Graviton3 / 3E (64 cores, 8 x DDR5, 2.6 GHz) |
| Neoverse V2 | Armv9.0-A | **SVE2 128-bit** (4 pipes), bf16, i8mm | Graviton4 (96 cores, 12 x DDR5, 2 MB L2/core), NVIDIA Grace (72 cores) |
| Neoverse V3 | Armv9.2-A | SVE2 at 128 bits; four FP/ASIMD pipes (FMLA 4/cycle = 32 FP32 FLOP/cycle) per Arm's V3 optimization guide | Graviton5 (192 cores, 12 x DDR5, GA 2026, 3.3 GHz) |

Web-checked (Wikipedia Neoverse and AWS Graviton pages): SVE widths of V1 (2x256), V2 and N2 (128-bit SVE2), core types and core counts per Graviton, Graviton4 12-channel DDR5 and 2 MB L2 per core, Graviton5 preview Dec 2025 / GA Jun 2026 with 192 Neoverse V3 cores. Bandwidths in `data/cpu-specs.csv` are computed from channel counts and DDR speeds (background knowledge).

## Kernel consequences

1. **The vector length is not constant across Graviton generations**: 256-bit SVE on Graviton3, 128-bit SVE2 on Graviton4 (but four pipes, so FP32 peak per core is the same, 32 FLOP/cycle). Write **vector-length-agnostic** SVE or plain NEON; never hard-code 256 — [[tech-sve-vector-length-agnostic]]. Verified VLA code is in `examples/arm_sve_vla.c`.
2. **NEON is the portable baseline** (Graviton2/Altra, Apple, Snapdragon, Pi). Gate dotprod (`asimddp`), `i8mm`, `bf16` by feature detection — [[hw-cpu-toolchain-support]].
3. **int8 inference:** `sdot` on N1; `smmla` (i8mm) on V1/V2 gives 2x the MACs per instruction — [[tech-int8-vnni-dotprod-quantization]]. Arm's KleidiAI micro-kernels and Arm Compute Library implement these; many frameworks (PyTorch via oneDNN+ACL, llama.cpp, ONNX Runtime) call them.
4. **bf16 matmul:** V1/V2 have bf16 dot/matrix instructions; some frameworks expose a "fast math" switch to run fp32 GEMM in bf16 (for example oneDNN's fpmath mode — name and availability are version-dependent; verify in the AWS Graviton technical guide).
5. **vCPU = physical core on Graviton** (no SMT), whereas on most Intel/AMD cloud instances a vCPU is a hyperthread (AWS C7a/M7a/R7a are an exception). The same `nproc` therefore means different work per thread — [[tech-threading-openmp-affinity-numa]].
6. **Memory bandwidth per core is generous on V2/V3 parts** (Graviton4: 537 GB/s for 96 cores, ≈5.6 GB/s per core; Grace: ≈ 0.5 TB/s for 72 cores) — still below the ridge for GEMV/decode — [[pat-roofline-and-bandwidth-budget-cpu]].
7. **Build targets:** `-mcpu=neoverse-n1`, `neoverse-v1`, `neoverse-v2`, `neoverse-v3` (GCC 15 / LLVM 19); AWS suggests `-mcpu=neoverse-512tvb` for Graviton3–5; a portable server baseline is `-march=armv8.2-a+dotprod+fp16`, or `armv8.6-a+i8mm+bf16` if every target is Graviton3+.
8. Arm Linux kernels differ in base page size (4/16/64 KB); check `getconf PAGESIZE` before assuming 4 KB alignment tricks.
