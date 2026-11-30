# Sources for datacenter_hopper_blackwell.csv

Convention: all tensor-core dense values = NVIDIA's published sparse figure / 2, only where NVIDIA's own footnote says the figure is "with sparsity" (or "dense is one-half of sparse"). All fetches done 2026-10-11.

URLs (short names used below):
- [H100-page] https://www.nvidia.com/en-us/data-center/h100/ (current page; columns H100 SXM and H100 NVL; footnote "* With sparsity")
- [H200-page] https://www.nvidia.com/en-us/data-center/h200/ (columns H200 SXM, H200 NVL; footnote "With sparsity"; marked preliminary)
- [H100-datasheet] https://openzeka.com/wp-content/uploads/2023/12/h100-datasheet-1.pdf (copy of NVIDIA H100 datasheet hosted by a reseller; columns SXM / PCIe / NVL-as-2-card-pair)
- [H100-PCIe-datasheet-cisco] https://bxin.cisco.com/c/dam/en/us/products/collateral/servers-unified-computing/ucs-c-series-rack-servers/nvidia-h100-80-gpu.pdf (NVIDIA-authored, copyright 2023 NVIDIA; footnote "* Shown with sparsity. Specifications 1/2 lower without sparsity.")
- [H100-PCIe-brief] https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf (NVIDIA H100 PCIe Product Brief PB-11133-001_v02, Nov 2022: 80 GB HBM2e, 5120-bit, 2000 GB/s, 1593 MHz mem clock, boost 1755 MHz, base 1125 MHz, TDP 350 W default / 200 W min)
- [Hopper-blog] https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/ (SM / core / L2 / bus table; preliminary figures)
- [Hopper-whitepaper-mirror] https://www.ece.lsu.edu/koppel/gp/refs/gtc22-whitepaper-hopper.pdf (university-hosted copy of NVIDIA H100 whitepaper, Table 3; boost clock and bandwidth "Not Finalized")
- [Hopper-tuning] https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html (L2 = 50 MB in H100)
- [GH200-datasheet] https://www.amax.com/content/files/2023/12/NVIDIA_GH200_Grace_Hopper_Superchip_Datasheet.pdf (NVIDIA GH200 datasheet hosted by a reseller)
- [GH200-blog] https://developer.nvidia.com/blog/nvidia-grace-hopper-superchip-architecture-in-depth/ (says up to 144 SMs; 60 MB L2: full-die numbers, not used)
- [CUDA-GPUs] https://developer.nvidia.com/cuda-gpus (compute capability: H100/H200/GH200 = 9.0; GB200/B200 = 10.0; GB300/B300 = 10.3)
- [Blackwell-datasheet] https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf (NVIDIA Blackwell datasheet linked from nvidia.com/en-us/data-center/hgx/; has "Individual Blackwell GPU Specifications" for GB200 NVL72 and HGX B200)
- [BlackwellUltra-datasheet] https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf (NVIDIA Blackwell Ultra datasheet linked from nvidia.com/en-us/data-center/gb300-nvl72/ and the HGX page; GB300 NVL72 and HGX B300 per-GPU columns)
- [HGX-page] https://www.nvidia.com/en-us/data-center/hgx/ (HGX B200 / B300 8-GPU totals)
- [DGX-B200-page] https://www.nvidia.com/en-us/data-center/dgx-b200/
- [DGX-B300-page] https://www.nvidia.com/en-us/data-center/dgx-b300/
- [GB200-page] https://www.nvidia.com/en-us/data-center/gb200-nvl72/
- [GB300-page] https://www.nvidia.com/en-us/data-center/gb300-nvl72/
- [BlackwellUltra-blog] https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/
- [Blackwell-tuning] https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html (GB200 L2 = 126 MB; B200 HBM capacity up to 180 GB)
- [DGX-B200-guide] https://docs.nvidia.com/dgx/dgxb200-user-guide/dgxb200-user-guide.pdf (1,440 GB total over 8 GPUs; per-GPU power cap up to 1000 W)
- [C&C-B200] https://chipsandcheese.com/p/nvidias-b200-keeping-the-cuda-juggernaut (third party; 148 SMs total, 74 enabled per die, 126 MB L2). Used only for B200 sms.

Column `fp32_tflops_published`: NVIDIA's own FP32 figure, filled only where a fetched NVIDIA page or datasheet states it (H100 SXM5 67, H100 PCIe 51, H100 NVL 60 TFLOPS). It is used by `kw.py info` / `compare` when no boost clock is tabulated and is marked with `*` there. Other rows stay empty rather than guessed.

## Per-row

### H100 SXM5 80GB
- H100-page: mem_gb 80, bw_gbs 3350 (3.35 TB/s), tdp_w 700 ("up to 700W configurable"), tc_fp16 (1,979 sparse / 2 = 989.5), tc_fp8 (3,958 / 2 = 1979). Footnote: "With sparsity".
- Hopper-blog + Hopper-whitepaper-mirror: sms 132, fp32_cores 16896 (128 per SM), bus_bits 5120 (HBM3), l2_mb 50. Blog values are labelled preliminary; SMs/cores/bus consistent with final product FP32 67 TFLOPS.
- Hopper-tuning: l2_mb 50 confirmed.
- H100-datasheet: cross-check (3.35 TB/s; 1,979 sparse).
- CUDA-GPUs: cc 9.0.
- Disagreement: Hopper blog / whitepaper show 3000 GB/s bandwidth and 1000/2000 dense TFLOPS FP16/FP8; both marked preliminary / "Not Finalized". Final product page value kept (3350; 989.5/1979).
- boost_mhz empty: NVIDIA says "Not Finalized" and no later NVIDIA page was found.

### H100 PCIe 80GB
- H100-datasheet and H100-PCIe-datasheet-cisco: mem_gb 80, bw 2 TB/s, TDP 300-350 W configurable, tc_fp16 (1,513 sparse / 2 = 756.5), tc_fp8 (3,026 / 2 = 1513).
- H100-PCIe-brief: mem_type HBM2e, bus_bits 5120, bw 2000 GB/s, boost_mhz 1755, tdp_w 350.
- Hopper-blog: sms 114, fp32_cores 14592, l2_mb 50 (cross-check: 14592 x 2 x 1.755 GHz = 51.2 TFLOPS matches datasheet FP32 51 TFLOPS).
- CUDA-GPUs: cc 9.0.
- Not on current H100-page (it now lists SXM and NVL only).

### H100 NVL 94GB
- H100-page: mem_gb 94, bw 3900 (3.9 TB/s), tdp 350-400 W configurable (400 used), tc_fp16 (1,671 sparse / 2 = 835.5), tc_fp8 (3,341 / 2 = 1670.5).
- CUDA-GPUs: cc 9.0 (H100 family).
- Disagreement: the older H100-datasheet lists "H100 NVL" as a pair of cards (188 GB; 7.8 TB/s aggregate; 3,958 FP16 sparse and 7,916 FP8 sparse for the pair = 1,979 / 3,958 sparse per card, i.e. equal to SXM), marked preliminary. Current NVIDIA page gives per-GPU 94 GB, 3.9 TB/s and 1,671 / 3,341 sparse; the current page was kept. 94 GB and 3.9 TB/s agree in both (188/2, 7.8/2).
- Not documented in fetched primary sources, left empty: sms, fp32_cores, mem_type, bus_bits, l2_mb, boost_mhz. FP32 60 TFLOPS on H100-page.

### H200 SXM 141GB
- H200-page: mem_gb 141, bw 4800, tdp 700 W configurable, tc_fp16 (1,979 sparse / 2 = 989.5), tc_fp8 (3,958 / 2 = 1979).
- BlackwellUltra-blog Table 2: confirms 141 GB HBM3E and 4.8 TB/s for H200 (also gives mem_type HBM3e).
- CUDA-GPUs: cc 9.0.
- sms, fp32_cores, bus_bits, l2_mb, boost left empty: not stated on NVIDIA pages.

### H200 NVL
- H200-page: mem_gb 141, bw 4800, tdp "up to 600 W configurable", tc_fp16 (1,671 / 2 = 835.5), tc_fp8 (3,341 / 2 = 1670.5). PCIe dual-slot air-cooled.
- CUDA-GPUs: cc 9.0. mem_type from BlackwellUltra-blog (H200 = HBM3E).

### GH200 96GB HBM3 and GH200 144GB HBM3e
- GH200-datasheet: GPU memory 96 GB HBM3 "up to 4 TB/s"; 144 GB HBM3e "up to 4.9 TB/s"; FP8 3,958 sparse | 1,979; FP16 1,979 sparse | 990 (footnote "* With sparsity" on the first figure; second figure taken as dense, consistent with /2). Module TDP programmable 450-1000 W (CPU + GPU + memory), so tdp_w left empty.
- CUDA-GPUs: cc 9.0 (GH200).
- GH200-blog: "up to 144 SMs" and 60 MB L2 are full-die figures, not used. Enabled SM count for GH200 not documented in fetched NVIDIA pages (nvidia.com/en-us/data-center/grace-hopper-superchip/ has no GPU specs).
- Datasheet is the reseller-hosted copy of NVIDIA's document; the nvidia.com page itself gave no capacities.

### B200 (HGX B200 per GPU)
- Blackwell-datasheet (Individual Blackwell GPU Specifications, HGX B200 column): FP4 18 PF, FP8 9 PF, FP16/BF16 4.5 PF (all sparse; footnote "Dense is one-half of the sparse spec shown"); GPU memory 180 GB HBM3E; bandwidth 7.7 TB/s; max TDP configurable up to 1,000 W; system memory bandwidth 62 TB/s for 8 GPUs.
- HGX-page and DGX-B200-page: 8-GPU totals consistent (FP4 144 sparse | 72 dense PF; FP8 72 PF sparse; FP16 36 PF sparse; total memory 1.4 TB / 1,440 GB). 72 PF dense FP4 / 8 = 9 PF.
- Blackwell-tuning: B200 HBM capacity up to 180 GB; GB200 L2 126 MB (applied to B200, same cc 10.0 die; not stated explicitly for B200). DGX-B200-guide: 1,440 GB / 8 = 180 GB; per-GPU power cap max 1000 W.
- CUDA-GPUs: cc 10.0.
- C&C-B200 (third party): sms 148 (74 enabled per 80-SM die). fp32_cores 18944 = 148 x 128 (128 FP32 cores per SM is documented for Blackwell Ultra in BlackwellUltra-blog; assumed identical for cc 10.0). NVIDIA does not publish B200 SM count on the product pages seen; this is why basis = mixed.
- Disagreements: bandwidth 7.7 TB/s (Blackwell-datasheet, kept) vs 64 TB/s / 8 = 8 TB/s (DGX-B200-page) vs "8 TB/s" max (BlackwellUltra-blog Table 2 for Blackwell). Cornell Virtual Workshop page (cvw.cac.cornell.edu) says 160 SMs (full die) and 4096-bit; not used. bus_bits left empty (8192 stated only for Blackwell Ultra).

### B300 (HGX B300 per GPU)
- BlackwellUltra-datasheet (HGX B300 column): FP4 18 PF sparse / 14 PF dense (per-GPU row), FP8 9 PF sparse, FP16/BF16 4.5 PF (printed "PLFOPS"), memory 270 GB HBM3E, bandwidth 7.7 TB/s, TDP configurable up to 1,100 W; system FP4 144 sparse / 108 dense PF.
- HGX-page: 8-GPU totals consistent (FP4 144 | 108 PF; FP8 72 PF sparse; FP16 36 PF; total memory 2.1 TB).
- BlackwellUltra-blog: bus 8,192-bit (16 x 512-bit), 160 SMs "up to ... varies by SKU", 288 GB max, 128 CUDA cores per SM, TDP up to 1,400 W (for the GB300 class).
- CUDA-GPUs: cc 10.3.
- Disagreement inside datasheet: per-GPU dense FP4 printed as 14 PF but system dense total 108 PF / 8 = 13.5 PF; 13500 used. sms, fp32_cores, l2_mb, boost left empty (not stated).

### GB200 (per GPU in NVL72)
- Blackwell-datasheet (GB200 NVL72 column): FP4 20 PF, FP8 10 PF, FP16/BF16 5 PF (sparse; dense = half), 186 GB HBM3E, 8 TB/s, configurable up to 1,200 W.
- GB200-page: superchip (2 GPUs) 372 GB HBM3E / 16 TB/s => 186 GB and 8 TB/s per GPU; NVL72 FP4 1,440 sparse | 720 dense PF; FP8 720; FP16 360 PF sparse (consistent with /72).
- Blackwell-tuning: l2_mb 126 for GB200.
- CUDA-GPUs: cc 10.0.
- sms, fp32_cores, bus_bits, boost empty (not published).

### GB300 (per GPU in NVL72)
- BlackwellUltra-datasheet (GB300 NVL72 column): FP4 20 PF sparse / 15 PF dense; FP8 10 PF sparse; FP16/BF16 5 PF (sparse); 279 GB HBM3E; 8 TB/s; configurable up to 1,400 W.
- BlackwellUltra-blog Table 2: FP4 dense 15 PF, FP8 dense 5 PF (agrees with datasheet /2), 8,192-bit bus, 288 GB max, 8 TB/s, up to 1,400 W.
- GB300-page: NVL72 totals FP4 1440 | 1080 PF; FP8 720; FP16 360 (consistent with /72). The page does not label the two FP4 values.
- CUDA-GPUs: cc 10.3.
- sms, fp32_cores, l2_mb, boost empty (not stated).

## Rows skipped
None skipped. Rows with notably many empty cells: H100 NVL, H200 SXM/NVL, GH200 (SM count, bus width, L2, boost not published on fetched NVIDIA pages), GB200/B300/GB300 (SM counts not published).

## Fetch failures / blocked
- resources.nvidia.com tensor-core datasheet and Hopper whitepaper links redirected to nvidia.com home (not retrievable); mirrors used where noted.
- AnandTech (H100 NVL) disallowed by robots; igorslab cross-check was inconclusive (said HBM3e in text, HBM3 in title) and was not used.
