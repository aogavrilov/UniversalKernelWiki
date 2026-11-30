#!/usr/bin/env python3
"""Look up GPU specs from data/gpu-specs.csv and derive FP32 peak and ridge point.

Examples:
  python3 scripts/gpu_info.py "a6000"
  python3 scripts/gpu_info.py 4090 3090 --compact
  python3 scripts/gpu_info.py --arch ada --class gaming
  python3 scripts/gpu_info.py "3080 laptop" --mhz 1400      # use your measured SM clock
  python3 scripts/gpu_info.py --list
Without a name, lists all rows matching the filters.
"""
import argparse
import csv
import re

from _wiki import ROOT

CC_TO_SM = {"6.0": "sm60", "6.1": "sm61", "7.0": "sm70", "7.5": "sm75", "8.0": "sm80",
            "8.6": "sm86", "8.9": "sm89", "12.0": "sm120"}


def norm(s: str) -> str:
    return re.sub(r"[\s\-_]+", "", s.lower())


def load():
    with open(ROOT / "data" / "gpu-specs.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def derive(r, mhz=None):
    cores = fnum(r["fp32_cores"])
    f = mhz or fnum(r["boost_mhz"])
    bw = fnum(r["bw_gbs"])
    out = {}
    if cores and f:
        out["fp32_tflops"] = cores * 2 * f / 1e6
        if bw:
            out["ridge_fp32"] = out["fp32_tflops"] * 1e3 / bw      # FLOP/B
    return out, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--arch", help="pascal|volta|turing|ampere|ada|blackwell-consumer or sm61, sm86, ...")
    ap.add_argument("--class", dest="klass", help="datacenter|workstation|gaming|gaming-laptop")
    ap.add_argument("--mhz", type=float, help="override SM clock (MHz) for the FP32 estimate")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    rows = load()
    sel = []
    for r in rows:
        if a.arch:
            key = a.arch.lower()
            if key not in (r["arch"], CC_TO_SM.get(r["cc"], "")):
                continue
        if a.klass and r["class"] != a.klass:
            continue
        if a.names:
            n = norm(r["name"])
            if not any(all(norm(tok) in n for tok in q.split()) or norm(q) in n for q in a.names):
                continue
        sel.append(r)

    if not sel:
        print("no matching GPU (try fewer words, e.g. '3090', 'a6000', 'p100')")
        return
    if a.list or a.compact:
        for r in sel:
            d, f = derive(r, a.mhz)
            fp = f"{d['fp32_tflops']:.1f}" if "fp32_tflops" in d else "var"
            print(f"{r['name']:<36} {CC_TO_SM.get(r['cc'], r['cc']):<6} SM={r['sms']:<4} "
                  f"{r['mem_gb']}GB {r['mem_type']:<6} {r['bw_gbs']:>6} GB/s  FP32~{fp} TFLOPS  [{r['basis']}]")
        return
    for r in sel:
        d, f = derive(r, a.mhz)
        print(f"== {r['name']}  ({r['class']}, {r['arch']}, {CC_TO_SM.get(r['cc'], r['cc'])}) ==")
        print(f"  SMs {r['sms']} | FP32 cores {r['fp32_cores']} | tensor cores {r['tensor_cores']}"
              + ("  (NONE)" if r["tensor_cores"] == "0" else ""))
        print(f"  Memory {r['mem_gb']} GB {r['mem_type']} {r['bus_bits']}-bit, {r['bw_gbs']} GB/s | L2 {r['l2_mb'] or '?'} MB | power {r['tdp_w']} W")
        if "fp32_tflops" in d:
            print(f"  FP32 peak ~ {d['fp32_tflops']:.1f} TFLOPS at {f:.0f} MHz"
                  + ("" if a.mhz else " (reference boost; sustained is usually lower)"))
            if "ridge_fp32" in d:
                print(f"  FP32 ridge point ~ {d['ridge_fp32']:.0f} FLOP/B (peak / spec bandwidth)")
        else:
            print("  FP32 peak: clock varies (laptop); pass --mhz <measured SM clock>")
        print(f"  basis: {r['basis']} | notes: {r['notes']}")
    print("\nbasis: web = SMs/cores/bandwidth from fetched pages; mixed = partly background knowledge; "
          "knowledge = background knowledge only. L2, power and boost clocks are reference values and "
          "may differ per board. Tensor-core peaks are not tabulated: measure a large cuBLAS GEMM.")


if __name__ == "__main__":
    main()
