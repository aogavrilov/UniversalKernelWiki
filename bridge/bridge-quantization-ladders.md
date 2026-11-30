---
id: bridge-quantization-ladders
type: bridge
title: Low-precision ladders side by side — bf16/fp16, int8, int4, fp8, fp6/fp4 on CPUs, small GPUs and Hopper/Blackwell
platforms: [hopper-blackwell, small-nvidia, cpu]
tags: [quantization, int8, int4, fp8, fp4, nvfp4, mxfp4, bf16, fp16, vnni, sdot, dp4a, block-scale, dequantize, accumulation]
confidence: medium
evidence_basis: synthesis
see_also: [bridge-llm-decode-bandwidth-ceiling, bridge-roofline-across-platforms]
---

# Low-precision ladders per platform

Which narrow type is *hardware-supported* depends on the target; the arithmetic hygiene (wide accumulator, scales in the epilogue, no silent saturation) is the same everywhere. Check the exact target before suggesting a type — a data type that exists in the framework may be emulated, slow or absent in hardware.

| Type | CPU (cpu) | Small NVIDIA GPU (small-nvidia) | Hopper / datacenter Blackwell (hopper-blackwell) |
|---|---|---|---|
| fp16 / bf16 | fp16 and bf16 helped by AVX512-FP16 / AVX512-BF16 / Arm bf16 and fp16 extensions, with fp32 accumulation — [[cpu:tech-bf16-fp16-mixed-precision-cpu]] | fp16 tensor cores from Volta; bf16 only from Ampere (SM80), slow or unsupported on V100 / T4 — [[small-nvidia:ts-bf16-slow-or-unsupported]], [[small-nvidia:tech-fp16-bf16-numerics-legacy]]; GTX 10xx fp16 runs at 1/64 rate — [[small-nvidia:hw-pascal-sm60-sm61]] | native on the tensor cores of both generations |
| int8 | x86: `vpdpbusd` (AVX-VNNI, AVX512-VNNI), AMX int8; AArch64: `sdot`, `smmla` (i8mm), SME — [[cpu:tech-int8-vnni-dotprod-quantization]] | `dp4a` from SM61, int8 tensor cores (IMMA) on T4 and Ampere+; none on V100 — [[small-nvidia:tech-int8-int4-quantization-turing]] | no dedicated wiki page; `tcgen05` has a `kind::i8` MMA ([[hopper-blackwell:hw-tcgen05-mma]]) and int8 GEMM appears in source PRs, e.g. [[hopper-blackwell:pr-sglang-3035]] (SM90 Int8 GEMM), `pr-sglang-2752`, `pr-sglang-3730`, `pr-sglang-10714` — fp8 and fp4 are the focus |
| int4 | weight-only int4 (unpack and widen in registers, dot product in int8) is common practice but not covered by a cpu page; the int8 half is [[cpu:tech-int8-vnni-dotprod-quantization]] | int4 tensor cores on Turing, Ampere and Ada (SM75–SM89; not listed for SM120); weight-only int4 dequantized in registers for decode (Marlin-style kernels need SM80+) | no dedicated wiki page |
| fp8 (E4M3 / E5M2) | not covered in the cpu wiki | Ada (SM89) and consumer Blackwell (SM120), `mma.sync … e4m3`; confidence low — [[small-nvidia:tech-fp8-fp4-ada-blackwell-consumer]] | Hopper and Blackwell; block-scale GEMM — [[hopper-blackwell:kernel-fp8-block-scale-gemm]], [[hopper-blackwell:kernel-deepgemm]] |
| fp6 / fp4, block-scaled (MXFP4, NVFP4) | not covered | SM120 warp-level `mma.sync` with block-scale operands, library support still maturing; confidence low | SM100 `tcgen05` block-scale kinds (`mxf8f6f4`, `mxf4`, `mxf4nvf4`) — [[hopper-blackwell:hw-nvfp4]], [[hopper-blackwell:kernel-nvfp4-gemm]], [[hopper-blackwell:technique-fine-grained-quantization]] |

## Rules that hold on every platform

1. **Accumulate wide.** int32 for int8 products, fp32 for fp16 / bf16 / fp8 / fp4 products. The narrow type is for storage and multiplication, not for the running sum.
2. **Apply scales in the epilogue**, not per element in the inner loop. CPU: dequantize the int32 result after the dot product — [[cpu:pat-int8-matmul-with-zero-points]]. GPU: accumulate in fp32, then multiply by `scale_a × scale_b` — [[small-nvidia:tech-fp8-fp4-ada-blackwell-consumer]].
3. **Know where the narrow intermediate is.** It is the usual source of silent wrong answers:
   - x86 AVX2 `vpmaddubsw` clamps each adjacent pair to int16, so u8 × s8 data with large values gives wrong sums that AVX-VNNI computes correctly — [[cpu:ts-avx2-maddubs-saturation]]. VNNI itself wraps (`vpdpbusd`) or saturates only the final int32 sum (`vpdpbusds`); a u8 × s8 int32 accumulator can overflow beyond K ≈ 65,800 — [[cpu:tech-int8-vnni-dotprod-quantization]].
   - fp16 has a maximum of 65504: attention scores, norms and residual streams overflow to inf / NaN where bf16 is unavailable — [[small-nvidia:ts-fp16-overflow-nan]].
   - FP4 and FP8 need a scale per block or per tensor to cover the range; the scale *encoding* is part of the format.
4. **Do not rename scale encodings.** The Blackwell sources retained in `hopper-blackwell` show a contest task calling NVFP4 scales `e4m3fnuz` while its reference builds `float8_e4m3fn`, and MXFP4 uses an 8-bit exponent-only scale per 32 elements; treat the exact format as part of the interface and copy it from the source being ported — [[hopper-blackwell:hw-nvfp4]].
5. **Weight layout is part of the instruction.** VNNI wants `[k/4][n][4]` weights (AMX int8 uses the same packing), tensor-core MMA wants fragment-friendly layouts loaded by `ldmatrix` or TMA; pack once, offline — [[cpu:tech-amx-tiles]], [[small-nvidia:tech-ldmatrix-and-smem-layout]].
6. **Decode benefits in proportion to bytes saved**, so the lowest type the hardware can *dequantize fast* usually wins: [[bridge-llm-decode-bandwidth-ceiling]]. Prefill and large batches are compute-bound and need the matrix unit's native format, not dequantize-to-fp16.
7. **Validate with task metrics.** Calibration data, per-layer outliers and perplexity checks decide whether int4 / fp4 is acceptable; no wiki here measured model quality.

## Picking a rung for a target (quick reference)

| Target | Reasonable first choices (hardware-supported, not a quality claim) |
|---|---|
| Pascal GTX 10xx / P40 | int8 via `dp4a`, fp32; avoid fp16 math — [[small-nvidia:tech-cuda-core-paths-no-tensor-cores]] |
| V100 | fp16 tensor cores; int8 / int4 weight-only to save bandwidth |
| T4, RTX 20 / 30 | fp16, int8, int4 tensor cores; bf16 from Ampere |
| RTX 40 | add fp8 (SM89) |
| RTX 50 / RTX PRO Blackwell | fp8, fp6 / fp4 on SM120 (check library support, confidence low) |
| H100 / H200 | fp8 with fine-grained scales |
| B200 / B300 | fp8, NVFP4 / MXFP4 via `tcgen05` block scaling |
| x86 with AMX | bf16 / int8 tiles; with AVX-VNNI only: int8 `vpdpbusd`; AVX2 only: int8 with the saturation caveat |
| Arm with i8mm / dotprod | int8 `smmla` / `sdot`; SME on Apple M4 / M5 |

```bash
python3 scripts/kw.py query "int8 dot" --platform all --compact
python3 scripts/kw.py get cpu:ts-avx2-maddubs-saturation
python3 scripts/kw.py get hopper-blackwell:hw-nvfp4 --frontmatter-only
```
