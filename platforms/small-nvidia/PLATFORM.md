> Part of **UniversalKernelWiki**, platform `small-nvidia`. Commands in this document use paths relative to this directory: `python3 scripts/query.py …` means `python3 platforms/small-nvidia/scripts/query.py …` from the skill root (or run it after `cd platforms/small-nvidia`). From the skill root prefer `python3 scripts/kw.py …`, which routes between platforms; cross-platform guidance is in `bridge/`.

# SmallGPUKernelWiki — kernel optimization for Pascal → consumer Blackwell

A structured, searchable set of pages on what these GPUs can and cannot do and how to write fast kernels for them, plus a spec table (`data/gpu-specs.csv`, ~80 cards) with a lookup script. The skill root is the directory this file lives in; scripts resolve it automatically.

## Evidence boundaries (read this first)

- This is a **curated synthesis, not an audited PR corpus**. Each page carries `confidence` (verified / high / medium / low) and `evidence_basis` (official-doc, web-checked, knowledge). Treat `medium`/`low` and `needs_verification: true` pages as "check before relying on it". Nothing was benchmarked on hardware.
- Web-checked when written: CUDA 13.0 removed Maxwell/Pascal/Volta offline compilation; per-compute-capability limits (threads, blocks, shared memory) for 7.5–12.x from the CUDA programming guide; compute capabilities of ~35 cards from NVIDIA's CUDA GPU list; Pascal SM60 vs SM61 differences (FP16 rates, dp4a, shared memory) from the Pascal tuning guide; SM counts for most RTX 20/30/40/50 and Tesla/L/A cards from Wikipedia tables; RTX 5090 specs from Notebookcheck.
- Spec rows have a `basis` column (web / mixed / knowledge). L2, power and reference boost clocks are not independently verified for every row. Peaks vary by board and, for laptops, TGP — **measure on the actual device**.
- Lowest-confidence areas: consumer Blackwell (SM120) FP4/TMA/cluster details, FP8 library APIs, Triton/FlashAttention version support, per-SKU tensor-core accumulate rates on Ada.

## When to engage

Engage when the target (or the machine at hand) is one of: Pascal (P100, GTX 10xx, Titan X/Xp, P40, P4), V100/Titan V, T4/RTX 20xx/GTX 16xx, A100/A30, RTX 30xx/RTX A-series/A2/A10/A40, RTX 40xx/L4/L40/L40S/RTX 6000 Ada, RTX 50xx/RTX PRO Blackwell, or any laptop version of these. If the GPU is unclear, ask or run `nvidia-smi --query-gpu=name,compute_cap --format=csv`.

## Navigation paths

1. **"What can this GPU do?"** → `python3 scripts/gpu_info.py <name>`, then `hw-arch-comparison` and the family page: `hw-pascal-sm60-sm61`, `hw-v100-sm70`, `hw-t4-sm75` / `hw-turing-geforce-sm75`, `hw-ampere-sm80-reference`, `hw-ampere-sm86-family` / `hw-rtx3080-laptop-sm86`, `hw-ada-sm89`, `hw-blackwell-consumer-sm120`.
2. **"How do I write/optimize kernel X?"** → `python3 scripts/query.py "<topic>" --arch 4090`, then `get_page.py <id>`; start from `pat-*` pages.
3. **"Why is it slow / wrong?"** → `python3 scripts/query.py --type troubleshooting`, `pat-roofline-and-bandwidth-budget`.
4. **"Which library/dtype works on this GPU?"** → `tech-attention-on-legacy-gpus`, `tech-triton-on-legacy-gpus`, `tech-cutlass-cute-on-legacy`, `tech-fp16-bf16-numerics-legacy`, `tech-int8-int4-quantization-turing`, `tech-fp8-fp4-ada-blackwell-consumer`, `hw-cuda-toolchain-support`.
5. **"Laptop"** → `hw-rtx3080-laptop-sm86`, `ts-laptop-3080-power-thermal`, `ts-wsl2-windows-cuda-gotchas`, `tech-benchmarking-methodology`.

## Tools (run from the skill root; stdlib only)

```
python3 scripts/gpu_info.py a6000                      # specs, FP32 peak, ridge point (data/gpu-specs.csv)
python3 scripts/gpu_info.py 4090 3090 p100 --compact
python3 scripts/gpu_info.py --arch ada --class gaming
python3 scripts/query.py "double buffering" --arch T4  # aliases: P100, 1080ti, V100, T4, 3090, A6000, 4090, L4, 5090 ...
python3 scripts/query.py --tag cp-async --type technique
python3 scripts/get_page.py tech-tensor-core-mma-by-arch --follow-links
python3 scripts/grep_wiki.py "ldmatrix" -i
python3 scripts/validate.py                            # frontmatter + link integrity
python3 scripts/generate_indices.py                    # regenerate queries/*.md
```

## Output contract

1. **State the target arch** (sm60/61/70/75/80/86/89/120); if advice differs per GPU, say so per GPU.
2. **Cite page ids** and repeat a page's confidence when below `high`.
3. **Never recommend an instruction the target lacks** (see `hw-arch-comparison`): no tensor cores on Pascal and GTX 16xx; no `cp.async` before SM80; no bf16/TF32 before SM80; no FP8 before SM89; no `tcgen05`/TMEM on SM120; no TMA/`wgmma` on any GPU here. Offer the legacy equivalent.
4. **Give a measurement plan** (ncu metrics or a microbenchmark), and recompute peaks from measured clocks/bandwidth; on Ada/SM120 benchmark with buffers larger than L2.
5. Flag version-dependent claims (Triton, FlashAttention, FP4 libraries, PyTorch wheels) for verification against the installed version.

## Scope rules

- First-class: CUDA C++, PTX, Triton, CUTLASS 2.x / CuTe atoms. Mentioned only: cuDNN, TensorRT.
- Single-GPU kernel work. Maxwell and older, Jetson/embedded, Hopper and datacenter Blackwell are out of scope.
- English canonical content.

## Companion docs

`references/primer.md` (topic map), `references/schema.md` (frontmatter, confidence, vocabulary), `references/examples.md` (worked queries), `README.md` (install, maintenance).
