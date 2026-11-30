---
id: tech-triton-on-legacy-gpus
type: technique
title: Triton on V100 / T4 / 3080 Laptop — what works and what to check
architecture: [all]
tags: [triton, gemm, softmax, fp16, pytorch]
confidence: low
evidence_basis: knowledge
needs_verification: true
see_also: [tech-attention-on-legacy-gpus, tech-cutlass-cute-on-legacy]
---

# Triton on older GPUs

Triton's documentation targets recent GPUs, and the oldest supported architecture shifts between releases. Treat compatibility as **version-dependent**:

| GPU | Expectation | Check |
|---|---|---|
| 3080 Laptop (SM86) | Fully supported path (`mma.m16n8k16`, `cp.async` pipelining via `num_stages`) | none |
| T4 (SM75) | Commonly works for FP16 `tl.dot` with `m16n8k8`; no `cp.async`, so `num_stages` pipelining is limited; bf16 unsupported | run a small `tl.dot` test |
| V100 (SM70) | Support has been dropped or degraded in newer Triton releases (Volta MMA path); may need an older Triton pin | `python -c "import triton"` + a test kernel on your version |

## Smoke test

```python
import torch, triton, triton.language as tl

@triton.jit
def mm(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        A = tl.load(a + rm[:, None] * K + (k + rk)[None, :])
        B = tl.load(b + (k + rk)[:, None] * N + rn[None, :])
        acc += tl.dot(A, B)                     # lowers to mma.sync on supported archs
    tl.store(c + rm[:, None] * N + rn[None, :], acc.to(tl.float16))

M = N = K = 256
a = torch.randn(M, K, device="cuda", dtype=torch.float16)
b = torch.randn(K, N, device="cuda", dtype=torch.float16)
c = torch.empty(M, N, device="cuda", dtype=torch.float16)
mm[(M // 64, N // 64)](a, b, c, M, N, K, BM=64, BN=64, BK=32)
torch.testing.assert_close(c, a @ b, atol=1e-1, rtol=1e-2)
```

If this compiles and matches, the arch is usable for your Triton version. Then autotune:

- `num_warps` 4 or 8; `num_stages` 2 on SM70/75 (no async copy), 3–4 on SM86 (watch the 99 KB limit).
- Tile sizes: start at 64x64x32 for T4 (64 KB smem, 40 SMs), 128x128x32 for V100 and 3080L.
- Avoid bf16 on V100/T4.

## Alternatives when Triton is not viable

Use cuBLAS/cuBLASLt for GEMM, CUTLASS 2.x templates — [[tech-cutlass-cute-on-legacy]] — or the PyTorch SDPA backends — [[tech-attention-on-legacy-gpus]].

## Other GPUs

| GPU | Expectation |
|---|---|
| Pascal (SM60/61) | not supported by current Triton releases (verify; older pins may work for simple kernels) |
| RTX 20xx / GTX 16xx (SM75) | as T4; GTX 16xx has no tensor cores, so `tl.dot` is slow |
| A100/A30, RTX 30xx / A-series (SM80/86), RTX 40xx / L-series (SM89) | supported; SM89 can use FP8 `tl.dot` in recent versions |
| RTX 50xx (SM120) | needs a Triton release with Blackwell support and CUDA 12.8+ ptxas; features beyond FP16/bf16 vary — verify |
