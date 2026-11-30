---
id: pat-int8-matmul-with-zero-points
type: pattern
title: int8 matmul end to end — unsigned-offset trick, zero points, int32 accumulation, dequantize epilogue
architecture: [x86-avx2, x86-avx512, x86-amx, arm-neon, arm-sve]
tags: [int8, quantization, vnni, dotprod, i8mm, gemm, microkernel, packing, conversion, llm-inference]
confidence: medium
evidence_basis: official-doc+knowledge
see_also: [tech-int8-vnni-dotprod-quantization, tech-amx-tiles, pat-gemm-tile-configs-by-isa, tech-reductions-and-numerics, ts-avx2-maddubs-saturation, tech-softmax-exp-elementwise-fusion]
---

# int8 matmul with zero points

Goal: `C[m,n] = Σ_k (a_q[m,k] − za) · (w_q[k,n] − zw) · sa · sw[n]` computed with integer dot instructions, then converted to float once per output. The algebra below is what every quantized CPU kernel (oneDNN, ggml, XNNPACK, KleidiAI) implements in some form; the dot instruction itself is verified in [[tech-int8-vnni-dotprod-quantization]].

## Algebra

Let `dot = Σ_k a_q·w_q` (the integer instruction output, int32). Expanding the zero points:

```
Σ (a−za)(w−zw) = dot − zw·Σa − za·Σw + K·za·zw
```

- `Σ_k a_q[m,k]` — row sums of A: computed once per activation row at quantization time.
- `Σ_k w_q[k,n]` — column sums of W: computed once when packing weights (offline).
- Symmetric weights (`zw = 0`, the common case for int8/int4 weights) remove the first correction: `dot − za·colsum(w)`.
- Symmetric activations (`za = 0`) remove both.

## The unsigned-activation trick (x86 `vpdpbusd`, `vpmaddubsw`)

`vpdpbusd` multiplies **unsigned** bytes of one operand with **signed** bytes of the other. If activations are signed int8, shift them to unsigned (`a_u = a + 128`) and subtract `128·colsum(w)` afterwards — the same correction as `za = −128`:

```
Σ a·w = Σ (a+128)·w − 128·colsum(w)
```

Arm `sdot` is signed × signed and `usdot` (i8mm) is unsigned × signed; neither needs the shift for signed data.

## Structure of the kernel

```
for each C tile (MR × NR):
    acc_i32[MR][NR] = 0
    for k in 0..K step (4 for vpdpbusd/sdot, 8 for smmla, 64 for AMX tdpbssd):
        acc_i32 = dot_instruction(acc_i32, A_tile_packed[k], W_tile_packed[k])   # weights in [k/4][n][4] layout
    # epilogue, still in registers:
    acc_i32 -= correction_terms                    # rowsum(A)·zw, colsum(W)·za, K·za·zw, or 128·colsum(W)
    c = float(acc_i32) * (sa * sw[n])              # per-tensor, per-channel, or per-block scales
    c += bias[n]; c = activation(c)                # fuse bias + activation + residual here
    store c (fp32/bf16/fp16) or requantize: round(c / s_out) + z_out, clamp to int8
```

## Pitfalls

1. **Overflow:** one int32 accumulator can hold about K ≤ 65,800 products of u8 × s8 (|p| ≤ 255·128 = 32,640; s8 × s8 about K ≤ 131,000). Longer K: accumulate in blocks and add to a wider accumulator. Never use the saturating forms (`vpdpbusds`, `maddubs`) unless inputs are bounded — [[ts-avx2-maddubs-saturation]].
2. **Block-wise scales (e.g. 32 elements per scale):** keep one int32 accumulator **per block**, convert to float, multiply by the block's scale pair, then add to the float accumulator — integer sums cannot cross a scale boundary.
3. **Rounding on requantization:** use round-to-nearest-even (`vcvtps2dq`, `fcvtns`) not truncation; clamp to [−128, 127] (or [−127, 127] to keep symmetry).
4. **Layout:** the instruction decides it — VNNI `[k/4][n][4]`, `smmla` 2×8 blocks, AMX VNNI tiles. Pack offline; keep activations contiguous along k.
5. **Test with extremes** (all 255/127/−128, zero points at ±128) against a scalar int64 reference; random data hides saturation and sign errors.
6. **Dispatch:** same math, different instruction per tier (AVX2 `maddubs` path with bounded activations, VNNI, `sdot`, `smmla`, AMX) — [[tech-runtime-dispatch-and-multiversioning]] — and keep the bit-exact integer result identical across tiers (it is, until the float epilogue).

The float epilogue is where fused elementwise work belongs — [[tech-softmax-exp-elementwise-fusion]].
