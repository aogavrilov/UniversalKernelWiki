#!/usr/bin/env python3
"""Look up CPU specs from data/cpu-specs.csv and derive FP32 peak, ridge point and decode ceilings.

Examples:
  python3 scripts/cpu_info.py "9950x"
  python3 scripts/cpu_info.py 7950x "m4 max" "graviton3" --compact
  python3 scripts/cpu_info.py --arch avx512 --class server        # tier ids or ISA words: avx2 avx512 amx neon sve sme
  python3 scripts/cpu_info.py "285k" --ghz 4.8                    # use your measured all-core clock under load
  python3 scripts/cpu_info.py "m4 pro" --model-gb 4.5             # bandwidth ceiling on tokens/s for a 4.5 GB model
  python3 scripts/cpu_info.py --list
"""
import argparse
import csv
import re

from _wiki import ROOT


def norm(s: str) -> str:
    return re.sub(r"[\s\-_]+", "", s.lower())


def load():
    with open(ROOT / "data" / "cpu-specs.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def arch_ok(want: str, have: str) -> bool:
    w = want.lower().strip()
    if w in ("x86", "arm"):
        return have.startswith(w)
    return w == have or f"x86-{w}" == have or f"arm-{w}" == have


def peaks(r, ghz=None):
    """FP32 GFLOPS from P cores only: cores x FLOP/cycle x GHz. E-cores are excluded."""
    cores, fpc = fnum(r["p_cores"]), fnum(r["fp32_flops_cycle"])
    out = {}
    if not (cores and fpc):
        return out
    clocks = {"override": ghz} if ghz else {"base": fnum(r["base_ghz"]), "boost": fnum(r["boost_ghz"])}
    bw = fnum(r["mem_bw_gbs"])
    for k, g in clocks.items():
        if g:
            gf = cores * fpc * g
            out[k] = (g, gf, gf / bw if bw else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--arch", help="x86-avx2|x86-avx512|x86-amx|arm-neon|arm-sve|arm-sme or avx2 avx512 amx neon sve sme x86 arm")
    ap.add_argument("--class", dest="klass", help="desktop|laptop|server|workstation|cloud|sbc")
    ap.add_argument("--vendor")
    ap.add_argument("--ghz", type=float, help="override core clock (GHz) for the FP32 estimate")
    ap.add_argument("--model-gb", type=float, help="weights size in GB: print the bandwidth-bound decode ceiling (tokens/s)")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    sel = []
    for r in load():
        if a.arch and not arch_ok(a.arch, r["arch"]):
            continue
        if a.klass and r["class"] != a.klass:
            continue
        if a.vendor and a.vendor.lower() not in r["vendor"].lower():
            continue
        if a.names:
            n = norm(r["name"] + " " + r["uarch"])
            if not any(all(norm(t) in n for t in q.split()) or norm(q) in n for q in a.names):
                continue
        sel.append(r)

    if not sel:
        print("no matching CPU (try fewer words, e.g. '9950x', 'm4 max', 'graviton3', 'xeon 6980')")
        return

    if a.list or a.compact:
        for r in sel:
            pk = peaks(r, a.ghz)
            best = pk.get("override") or pk.get("boost") or pk.get("base")
            fp = f"{best[1] / 1000:.2f}" if best else "n/a"
            cores = f"{r['p_cores']}P" + (f"+{r['e_cores']}E" if r["e_cores"] not in ("", "0") else "")
            print(f"{r['name']:<44} {r['arch']:<11} {cores:<7} bw={r['mem_bw_gbs'] or '?':>6} GB/s  "
                  f"FP32(P)~{fp} TFLOPS  [{r['basis']}]")
        return

    for r in sel:
        print(f"== {r['name']}  ({r['class']}, {r['vendor']} {r['uarch']}, tier {r['arch']}) ==")
        e = f" + {r['e_cores']} E/LP cores" if r["e_cores"] not in ("", "0") else ""
        print(f"  cores {r['p_cores']} P{e} | threads {r['threads']} | FP32 {r['fp32_flops_cycle'] or '?'} FLOP/cycle/P-core (best ISA, FMA only)")
        print(f"  L1D {r['l1d_kb'] or '?'} KB | L2 {r['l2_kb_core'] or 'shared/see notes'} KB/core | L3/SLC {r['l3_mb'] or '?'} MB")
        print(f"  memory {r['mem_type']} x{r['mem_channels'] or '?'} ch, {r['mem_bw_gbs'] or '?'} GB/s | clocks {r['base_ghz'] or '-'} / {r['boost_ghz'] or '-'} GHz | power {r['tdp_w'] or '?'} W")
        pk = peaks(r, a.ghz)
        for k, (g, gf, ridge) in pk.items():
            tag = {"base": "at base", "boost": "at boost", "override": "at --ghz"}[k]
            extra = f"; ridge ~{ridge:.0f} FLOP/B" if ridge else ""
            print(f"  FP32 peak (P-cores) ~ {gf / 1000:.2f} TFLOPS {tag} {g:.2f} GHz{extra}")
        if not pk:
            print("  FP32 peak: not available (missing clock or FLOP/cycle); pass --ghz <measured clock>")
        bw = fnum(r["mem_bw_gbs"])
        cores = (fnum(r["p_cores"]) or 0) + (fnum(r["e_cores"]) or 0)
        if bw and cores:
            print(f"  bandwidth per core ~ {bw / cores:.1f} GB/s (spec / all cores)")
        if a.model_gb and bw:
            print(f"  decode ceiling for a {a.model_gb:g} GB model ~ {bw / a.model_gb:.1f} tokens/s at 100% of spec bandwidth "
                  f"(real: ~{0.6 * bw / a.model_gb:.0f}-{0.8 * bw / a.model_gb:.0f})")
        print(f"  basis: {r['basis']} | notes: {r['notes']}")
    print("\nbasis: web = counts/clocks/bandwidth taken from pages fetched while writing; mixed = partly background "
          "knowledge; knowledge = background knowledge only. FP32 peak counts P cores only and assumes full FMA "
          "throughput at the stated clock; sustained all-core clocks under AVX load are lower, so pass --ghz with a "
          "measured value. Spec bandwidth is theoretical: STREAM-like kernels reach roughly 60-90% of it. "
          "Matrix-unit peaks (AMX, SME, i8mm) are not tabulated: measure a large GEMM.")


if __name__ == "__main__":
    main()
