# Primer — topic map across the three wikis

Page ids are unique across platforms; `python3 scripts/kw.py get <id>` finds them, `platform:id` is always accepted. Pages are grouped by topic; the platform is the first part of each link. For a topic map of one platform in more depth see `platforms/<id>/references/primer.md`.

## Pick the platform
- Device or architecture to platform: [[bridge:bridge-which-platform]], `kw.py where`, `kw.py detect`
- How much to trust a page: [[bridge:bridge-evidence-and-confidence]]

## Hardware facts
- What each generation can and cannot do: [[small-nvidia:hw-arch-comparison]] (SM60 to SM120), [[cpu:hw-isa-comparison]] (x86 and Arm CPUs), [[hopper-blackwell:hw-tcgen05-mma]] / [[hopper-blackwell:hw-tma]] (Hopper and datacenter Blackwell)
- Family pages: [[small-nvidia:hw-pascal-sm60-sm61]], [[small-nvidia:hw-v100-sm70]], [[small-nvidia:hw-t4-sm75]], [[small-nvidia:hw-ampere-sm86-family]], [[small-nvidia:hw-ada-sm89]], [[small-nvidia:hw-blackwell-consumer-sm120]], [[cpu:hw-intel-core-client]], [[cpu:hw-intel-xeon-avx512-amx]], [[cpu:hw-amd-zen]], [[cpu:hw-apple-silicon]], [[cpu:hw-arm-neoverse-graviton]], [[cpu:hw-snapdragon-x-and-small-arm]]
- Memory hierarchy: [[small-nvidia:hw-memory-hierarchy-legacy]], [[cpu:hw-cpu-memory-hierarchy]]
- Spec lookup: `kw.py info`, `kw.py compare`; [[small-nvidia:hw-gpu-spec-lookup]], [[cpu:hw-cpu-spec-lookup]]
- Toolchains and flags: [[small-nvidia:hw-cuda-toolchain-support]], [[cpu:hw-cpu-toolchain-support]], [[cpu:hw-identify-your-cpu]]

## Roofline, bandwidth, LLM decode
- [[bridge:bridge-roofline-across-platforms]], [[bridge:bridge-llm-decode-bandwidth-ceiling]]
- [[small-nvidia:pat-roofline-and-bandwidth-budget]], [[cpu:pat-roofline-and-bandwidth-budget-cpu]], [[hopper-blackwell:pattern-memory-bound]], [[hopper-blackwell:pattern-compute-bound]]
- [[small-nvidia:pat-decode-gemv-memory-bound]], [[cpu:pat-decode-gemv-memory-bound-cpu]]

## Matrix units
- Hopper / Blackwell: [[hopper-blackwell:hw-tma]], [[hopper-blackwell:hw-tcgen05-mma]], [[hopper-blackwell:hw-tmem]], [[hopper-blackwell:hw-2sm-cooperative]], [[hopper-blackwell:hw-clc]], [[hopper-blackwell:hw-mbarrier]], [[hopper-blackwell:migration-wgmma-to-tcgen05]], [[hopper-blackwell:migration-register-to-tmem]]
- Small GPUs: [[small-nvidia:tech-tensor-core-mma-by-arch]], [[small-nvidia:tech-ldmatrix-and-smem-layout]], [[small-nvidia:tech-sparsity-2-4-sm86]]
- CPUs: [[cpu:tech-amx-tiles]], [[cpu:tech-arm-sme-streaming-mode]], [[cpu:tech-int8-vnni-dotprod-quantization]]

## GEMM
- Hopper / Blackwell: [[hopper-blackwell:kernel-deepgemm]], [[hopper-blackwell:kernel-fp8-block-scale-gemm]], [[hopper-blackwell:kernel-grouped-gemm]], [[hopper-blackwell:kernel-nvfp4-gemm]], [[hopper-blackwell:kernel-gated-dual-gemm]], [[hopper-blackwell:technique-tile-scheduling]], [[hopper-blackwell:technique-persistent-kernels]], [[hopper-blackwell:technique-ping-pong-scheduling]], [[hopper-blackwell:technique-pipeline-stages]], [[hopper-blackwell:technique-warp-specialization]]
- Small GPUs: [[small-nvidia:pat-gemm-tile-configs-by-arch]], [[small-nvidia:tech-cp-async-sm86]], [[small-nvidia:tech-split-k-stream-k-and-wave-quantization]], [[small-nvidia:tech-cutlass-cute-on-legacy]]
- CPUs: [[cpu:tech-gemm-microkernel-and-blocking]], [[cpu:pat-gemm-tile-configs-by-isa]], [[cpu:ts-slower-than-blas-library]]

## Attention, MoE, LLM kernels
- [[hopper-blackwell:kernel-flash-attention-4]], [[hopper-blackwell:kernel-flashmla]], [[hopper-blackwell:kernel-sparse-mla]], [[hopper-blackwell:kernel-nsa]], [[hopper-blackwell:kernel-fused-moe]], [[hopper-blackwell:kernel-gated-delta-net]], [[hopper-blackwell:pattern-moe-load-imbalance]]
- [[small-nvidia:tech-attention-on-legacy-gpus]]

## Elementwise, softmax, reductions, fusion
- GPU: [[small-nvidia:pat-softmax-layernorm-fused]], [[small-nvidia:tech-warp-shuffle-reductions]], [[hopper-blackwell:technique-software-exp]], [[hopper-blackwell:technique-epilogue-fusion]], [[hopper-blackwell:technique-kernel-fusion]]
- CPU: [[cpu:tech-softmax-exp-elementwise-fusion]], [[cpu:tech-reductions-and-numerics]]

## Memory access and layout
- GPU: [[small-nvidia:tech-coalescing-vectorized-loads]], [[hopper-blackwell:technique-vectorized-loads]], [[hopper-blackwell:technique-swizzling]], [[hopper-blackwell:technique-cache-policy]], [[hopper-blackwell:technique-double-buffering]]
- CPU: [[cpu:tech-cache-blocking-and-tiling]], [[cpu:tech-prefetch-nontemporal-and-huge-pages]], [[cpu:ts-false-sharing-and-line-size]]

## Occupancy, threads, scheduling
- GPU: [[small-nvidia:tech-occupancy-registers-smem]], [[hopper-blackwell:technique-register-budgeting]], [[hopper-blackwell:pattern-register-pressure]], [[hopper-blackwell:pattern-low-sm-utilization]], [[hopper-blackwell:pattern-tail-effect]], [[hopper-blackwell:pattern-pipeline-stalls]]
- CPU: [[cpu:tech-threading-openmp-affinity-numa]], [[cpu:ts-thread-oversubscription]], [[cpu:ts-numa-and-ccd-misplacement]]
- Concept map: [[bridge:bridge-simt-simd-concept-map]]

## Precision and quantization
- [[bridge:bridge-quantization-ladders]]
- [[hopper-blackwell:hw-nvfp4]], [[hopper-blackwell:technique-fine-grained-quantization]], [[small-nvidia:tech-fp16-bf16-numerics-legacy]], [[small-nvidia:tech-int8-int4-quantization-turing]], [[small-nvidia:tech-fp8-fp4-ada-blackwell-consumer]], [[cpu:tech-bf16-fp16-mixed-precision-cpu]], [[cpu:pat-int8-matmul-with-zero-points]]

## Languages, DSLs, portability
- [[hopper-blackwell:lang-cuda-cpp]], [[hopper-blackwell:lang-cute-dsl]], [[hopper-blackwell:lang-ptx]], [[hopper-blackwell:lang-triton]], [[small-nvidia:tech-triton-on-legacy-gpus]]
- [[cpu:tech-simd-intrinsics-by-isa]], [[cpu:tech-portable-simd-highway]], [[cpu:tech-autovectorization-and-compiler-flags]], [[cpu:tech-runtime-dispatch-and-multiversioning]], [[cpu:tech-libraries-and-when-not-to-write-kernels]]
- Moving between GPU and CPU: [[bridge:bridge-porting-between-gpu-and-cpu]]

## Profiling and benchmarking
- [[small-nvidia:tech-profiling-nsight-legacy]], [[small-nvidia:tech-benchmarking-methodology]], [[cpu:tech-profiling-perf-vtune-uprof]], [[cpu:tech-benchmarking-methodology-cpu]]

## Troubleshooting
- GPU: [[small-nvidia:ts-no-kernel-image-available]], [[small-nvidia:ts-low-tensor-core-utilization]], [[small-nvidia:ts-laptop-3080-power-thermal]], [[small-nvidia:ts-t4-clock-throttling]], [[small-nvidia:ts-wsl2-windows-cuda-gotchas]], [[small-nvidia:ts-bf16-slow-or-unsupported]], [[small-nvidia:ts-fp16-overflow-nan]]
- CPU: [[cpu:ts-illegal-instruction-sigill]], [[cpu:ts-avx512-missing-on-hybrid-intel]], [[cpu:ts-avx2-maddubs-saturation]], [[cpu:ts-denormal-slowdowns]], [[cpu:ts-cpu-laptop-power-thermal]], [[cpu:ts-x86-emulation-on-arm]], [[cpu:ts-accumulator-spills-and-register-pressure]]

## Superchips and Hopper / Blackwell product questions
- [[bridge:bridge-grace-gpu-superchips]]; datacenter spec rows: `kw.py info h100 h200 b200 gb200`
- PR evidence ("how did vLLM / SGLang / FlashInfer / CUTLASS implement X?"): `kw.py query "<topic>" --platform hb`, then `kw.py get pr-<repo>-<number>`
