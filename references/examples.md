# Worked query patterns

Each pattern: the question, the command sequence, and what to put in the answer. Commands run from the skill root. Keep keywords to 1–3 distinctive English words.

## 1. "Write an FP8 GEMM for H100"
```bash
python3 scripts/kw.py where "FP8 GEMM H100"                      # -> hopper-blackwell
python3 scripts/kw.py query "fp8 gemm" --arch H100 --compact
python3 scripts/kw.py get kernel-fp8-block-scale-gemm
python3 scripts/kw.py get kernel-deepgemm --follow
python3 scripts/kw.py info h100                                  # SM count, bandwidth, dense FP8 peak, ridge point
```
Answer: target sm90; the kernel family and its scale layout; the pipeline / warp-specialization techniques the page links; performance claims with GPU, dtype, shape, metric, value and `source_id`; the confidence of each page; a measurement plan.

## 2. "My RTX 3080 laptop is much slower than expected"
```bash
python3 scripts/kw.py get ts-laptop-3080-power-thermal
python3 scripts/kw.py get tech-benchmarking-methodology
python3 scripts/kw.py info "3080 laptop"
python3 scripts/kw.py detect                                     # confirms which GPU is actually selected
```
Answer: TGP and clocks first (log SM clock, power, temperature during the run), wrong-GPU selection on hybrid laptops, then roofline against the *measured* clock (`kw.py info "3080 laptop" --mhz <measured>`).

## 3. "NVFP4 on an RTX 5090 versus a B200" — the Blackwell ambiguity
```bash
python3 scripts/kw.py where "nvfp4 blackwell"                    # both GPU platforms, with an explanatory note
python3 scripts/kw.py get hopper-blackwell:hw-nvfp4              # SM100: tcgen05 block-scale kinds
python3 scripts/kw.py get small-nvidia:tech-fp8-fp4-ada-blackwell-consumer
python3 scripts/kw.py get bridge-quantization-ladders
```
Answer: say that the two are different targets (SM100 `tcgen05` + TMEM versus SM120 warp-level `mma.sync` with block scaling); give each platform's confidence (SM120 FP4 is `low`); do not transfer a datacenter kernel to SM120 or the reverse.

## 4. "AVX-512 is missing on my 13th-gen Core"
```bash
python3 scripts/kw.py get ts-avx512-missing-on-hybrid-intel
python3 scripts/kw.py get hw-isa-comparison
python3 scripts/kw.py get tech-runtime-dispatch-and-multiversioning
python3 scripts/kw.py detect
```
Answer: the CPU tier is `x86-avx2` (+ AVX-VNNI); AVX-512 is not available on that part; give the AVX2 / AVX-VNNI path and a runtime-dispatch plan for machines that do have it.

## 5. "int8 GEMV on Zen 4"
```bash
python3 scripts/kw.py query "int8 dot" --arch zen4 --compact
python3 scripts/kw.py get tech-int8-vnni-dotprod-quantization
python3 scripts/kw.py get pat-int8-matmul-with-zero-points
python3 scripts/kw.py info "ryzen 9 7950x" --model-gb 4
```
Answer: Zen 4 has AVX512-VNNI (`vpdpbusd`) but no AVX-VNNI-INT8; the u8 x s8 offset trick; weight packing `[k/4][n][4]`; the bandwidth-bound decode ceiling from `info`; thread placement for bandwidth.

## 6. "Where should a 7B 4-bit model decode: EPYC 9654, RTX 4090 or H100?"
```bash
python3 scripts/kw.py compare "EPYC 9654" "RTX 4090" "H100 SXM5" --model-gb 4.5
python3 scripts/kw.py get bridge-llm-decode-bandwidth-ceiling
```
Answer: the ceilings (102 / 224 / 744 tokens/s at 100 % of spec bandwidth, computed), the realistic bands (EPYC 61–82 at 60–80 %; RTX 4090 112–179 and H100 372–596 at 50–80 %), memory capacity as a separate gate (the table prints `n/a (does not fit)` when the weights exceed device memory), and that nothing was measured on a model.

## 7. "Port this CUDA softmax to AVX2"
```bash
python3 scripts/kw.py get bridge-porting-between-gpu-and-cpu
python3 scripts/kw.py get bridge-simt-simd-concept-map
python3 scripts/kw.py get tech-softmax-exp-elementwise-fusion
python3 scripts/kw.py get pat-softmax-layernorm-fused
```
Answer: translate the plan (row per warp -> row per thread or vector group; warp-shuffle reduction -> vector accumulators and one horizontal sum; `exp` approximation), then match numerics with a double-precision reference on awkward sizes.

## 8. "GH200: what runs where?"
```bash
python3 scripts/kw.py where "GH200"
python3 scripts/kw.py get bridge-grace-gpu-superchips
python3 scripts/kw.py compare "nvidia grace" "GH200 144" --model-gb 4.5
```
Answer: GPU half = Hopper (`hopper-blackwell`), Grace half = Neoverse V2 (`cpu`, tier `arm-sve`, 128-bit SVE2); each half gets its own roofline; the CPU-GPU link is not covered by the wikis.

## 9. "Why is my kernel at 40 % of peak?"
```bash
python3 scripts/kw.py info "<device>" --mhz <measured SM clock>      # GPU rows; --ghz <measured all-core clock> for a CPU row
python3 scripts/kw.py get bridge-roofline-across-platforms
python3 scripts/kw.py query --type troubleshooting --platform small --compact
```
Answer: compute intensity (FLOP/B) of the kernel against the ridge threshold; if memory-bound, bytes are the lever; if compute-bound, check clocks, tensor-pipe or SIMD-port utilization, tails and register pressure with the platform's profiling page.

## 10. "no kernel image is available for execution on the device"
```bash
python3 scripts/kw.py get ts-no-kernel-image-available
python3 scripts/kw.py get hw-cuda-toolchain-support
python3 scripts/kw.py detect
```
Answer: compare the device's compute capability with the `-gencode` list and the wheel's built architectures; note that CUDA 13.0 removed offline compilation for Maxwell, Pascal and Volta (per `hw-cuda-toolchain-support`) and give the fix for the user's toolkit.

## 11. "How did SGLang / vLLM / FlashInfer implement X for SM100?"
```bash
python3 scripts/kw.py query "grouped gemm" --platform hb --type kernel
python3 scripts/kw.py query "fused moe" --platform hb --compact
python3 scripts/kw.py get kernel-fused-moe --follow
python3 scripts/kw.py get pr-sglang-3035 | head -40
```
Answer: cite the wiki page, then the PR ids it lists; report performance claims with all six fields; say when the source is a PR description rather than a measurement you reproduced.
