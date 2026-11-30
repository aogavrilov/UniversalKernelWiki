# Worked query patterns

## 1. "Write an FP16 GEMM for my T4"
```
python3 scripts/query.py "gemm" --arch T4 --compact
python3 scripts/get_page.py pat-gemm-tile-configs-by-arch
python3 scripts/get_page.py tech-async-pipelining-without-cp-async
python3 scripts/get_page.py tech-tensor-core-mma-by-arch
```
Answer: SM75, `mma.sync.m16n8k8` + `ldmatrix`, register double buffering (no cp.async), 128x128x32 or 128x256x32, ≤ 64 KB smem. Mention power-capped clocks (`ts-t4-clock-throttling`) and a measurement plan (ncu tensor pipe %).

## 2. "Use cp.async / TMA / wgmma on my V100"
Not available. State what is available on SM70 (`m8n8k4`, WMMA, plain `LDS`), cite `hw-arch-comparison`, give register-staged pipelining.

## 3. "FlashAttention fails on my GPU"
```
python3 scripts/query.py "flash attention" --compact
```
V100: no FA1/FA2 → SDPA efficient/xformers. T4: FA1 only. 3080 Laptop: FA2 OK. Mark as version-dependent (`tech-attention-on-legacy-gpus`).

## 4. "no kernel image is available" on V100 with a new PyTorch
`ts-no-kernel-image-available` + `hw-cuda-toolchain-support`: CUDA 13 removed Volta; install a CUDA 12.x build.

## 5. "My laptop 3080 gives different TFLOPS every run"
`ts-laptop-3080-power-thermal`, `tech-benchmarking-methodology`: plug in, log clocks, warm up, report median/p10/p90, A/B alternate.

## 6. "How fast can a 7B model decode on T4?"
`pat-decode-gemv-memory-bound`: bandwidth bound; INT4 ≈ 4 GB → ≤ ~80 tok/s theoretical at 320 GB/s; measure copy bandwidth first.

## 7. "Which dtype should I train in?"
`tech-fp16-bf16-numerics-legacy`: V100/T4 → FP16 + GradScaler + FP32 accumulate; 3080 Laptop → bf16 native.

## 8. "Port my A100 kernel to the 3080 Laptop"
`hw-rtx3080-laptop-sm86`, `tech-cp-async-sm86`, `pat-gemm-tile-configs-by-arch`: same instructions, but 99 KB smem/block (vs 163 KB), fewer stages/smaller tiles, GeForce half-rate FP32-accumulate tensor math, retune.

## 9. "Why does ncu show low tensor pipe use?"
`ts-low-tensor-core-utilization` checklist, then `tech-profiling-nsight-legacy`.

## 10. "Quantize to INT4 for T4"
`tech-int8-int4-quantization-turing` (medium confidence, verify library support) and `pat-decode-gemv-memory-bound`.

## 11. "Which small GPU for decode of a 7B model?"
```
python3 scripts/gpu_info.py 3090 4090 a6000 l4 --compact
```
`pat-decode-gemv-memory-bound`: ceiling = bandwidth / weight bytes. INT4 7B ≈ 4 GB → ≤ ~250 tok/s on 4090 vs ≤ ~75 on L4 (spec bandwidth, upper bounds). On Ada/SM120 benchmark with buffers larger than L2 (`hw-ada-sm89`).

## 12. "Optimize for my GTX 1080 Ti / P40"
`hw-pascal-sm60-sm61`, `tech-cuda-core-paths-no-tensor-cores`: no tensor cores; FP16 math is 1/64 rate on SM61 → FP32 or INT8 via `__dp4a`; CUDA ≤ 12.x only.

## 13. "FP8 on my RTX 4090 / FP4 on my RTX 5090"
`tech-fp8-fp4-ada-blackwell-consumer`: FP8 `mma.sync m16n8k32` on SM89 (solid); FP4/block-scaled on SM120 needs CUDA 12.8+, `sm_120a`-class builds and library support — low confidence, verify.

## 14. "My kernel tuned for A100 is slow / fails on a 4090"
`hw-ampere-sm80-reference`, `tech-cp-async-sm86`: shared memory 163 KB → 99 KB per block, threads/SM 2048 → 1536; retune stages/tiles; recompile for `sm_89`.
