---
id: bridge-grace-gpu-superchips
type: bridge
title: GH200 / GB200 / GB300 — a Grace Arm CPU next to a Hopper or Blackwell GPU: which wiki covers which half, and what is not covered
platforms: [hopper-blackwell, cpu]
tags: [gh200, gb200, gb300, grace, neoverse-v2, superchip, host-cpu, sve2, hbm, lpddr5x, nvl72, coverage-gap]
confidence: medium
evidence_basis: synthesis
see_also: [bridge-which-platform, bridge-roofline-across-platforms]
---

# Grace + GPU superchips

NVIDIA's superchips put an Arm CPU (Grace, 72 Neoverse V2 cores) in the same module as a datacenter GPU: GH200 pairs it with a Hopper GPU, GB200 and GB300 with Blackwell GPUs. For this skill the module is **two targets**:

| Half | What runs there | Platform | Start with |
|---|---|---|---|
| GPU (Hopper SM90 in GH200; Blackwell SM100 in GB200; SM103 in GB300) | CUDA kernels, TMA / wgmma / tcgen05 code | `hopper-blackwell` | [[hopper-blackwell:hw-tma]], [[hopper-blackwell:hw-tcgen05-mma]], [[hopper-blackwell:lang-cuda-cpp]] |
| Grace CPU (Neoverse V2, tier `arm-sve`) | host code, data preparation, CPU-side kernels, offload logic | `cpu` | [[cpu:hw-arm-neoverse-graviton]], [[cpu:tech-sve-vector-length-agnostic]], [[cpu:hw-cpu-toolchain-support]] |

## Numbers from the spec tables (not measured)

```bash
python3 scripts/kw.py info "nvidia grace" gh200 gb200 gb300
python3 scripts/kw.py compare "nvidia grace" "GH200 144" "GB200" --model-gb 4.5
```

| Item | Value | Source in this skill |
|---|---|---|
| Grace CPU | 72 cores, Neoverse V2, SVE2 at 128-bit (4 pipes), bf16 and i8mm, no SMT; 32 FP32 FLOP/cycle/core; ~7.8 TFLOPS FP32 at the 3.4 GHz boost in the table; LPDDR5X ≈ 512 GB/s (the table row; the CPU table's note adds that the 480 GB memory option is the one quoted at about 0.5 TB/s); FP32 ridge ≈ 15 FLOP/B. Channel count and power are not in the table | `data/cpu-specs.csv` (basis `mixed`), [[cpu:hw-arm-neoverse-graviton]] |
| GH200 GPU memory | 96 GB HBM3 at up to 4000 GB/s, or 144 GB HBM3e at up to 4900 GB/s; dense FP16 tensor 990 TFLOPS (NVIDIA's dense figure, consistent with its sparse figure ÷ 2) | `data/dc-gpu-specs.csv` (basis `web`) |
| GB200 GPU memory | 186 GB HBM3E at 8000 GB/s per GPU in NVL72 | `data/dc-gpu-specs.csv` |
| GB300 GPU memory | 279 GB HBM3E at 8000 GB/s per GPU in NVL72 | `data/dc-gpu-specs.csv` |

NVIDIA does not publish the enabled SM count or L2 size for GH200 on the pages used for the table; those cells are empty on purpose (`data/dc-gpu-specs-sources.md`).

## Consequences for kernel work

- The two halves sit in very different roofline regimes. Compared at FP32, Grace's ridge is about 15 FLOP/B against about 20 for the H100 (67 TFLOPS FP32 over 3.35 TB/s); the 200–310 FLOP/B figures in the spec table are the GPU's *dense tensor-core* ridge and have no Grace counterpart short of SVE2 int8 dot products. Grace's ~0.5 TB/s is roughly an order of magnitude below the HBM next to it (4–8 TB/s in the table), so the same operation can be memory-bound on one half and compute-bound on the other. Do the roofline for each half separately: [[bridge-roofline-across-platforms]]; decode ceiling of each half: [[bridge-llm-decode-bandwidth-ceiling]].
- 128-bit SVE2 gives little extra peak over NEON on Neoverse V2 (four 128-bit pipes for both); SVE helps through predicates, gathers and `svdot` — [[cpu:tech-sve-vector-length-agnostic]]. Compile with `-mcpu=neoverse-v2` (or `-mcpu=native` on the machine).
- Thread placement still matters: no SMT, so one thread per core. Grace-class parts expose one or two NUMA nodes ([[cpu:hw-arm-neoverse-graviton]]); check `numactl -H` on the actual module, because the wiki has no page on GH200 / GB200 NUMA layout — [[cpu:tech-threading-openmp-affinity-numa]].

## What none of the three wikis covers

- The CPU↔GPU link of the superchip (bandwidth, coherence, unified-memory page migration behaviour, `cudaMemPrefetchAsync` on these systems) — no page in `hopper-blackwell`, `small-nvidia` or `cpu` describes it; the `hopper-blackwell` corpus has no GH200-specific page, only the spec rows above. Treat any claim about it as unsupported by this skill and check NVIDIA's documentation.
- Multi-GPU NVLink topologies (NVL72, HGX) beyond the product names in the spec table.
- Software stacks specific to Arm + GPU systems (container images, driver versions).

State these gaps in an answer instead of extrapolating from the individual pages.
