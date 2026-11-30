#!/usr/bin/env python3
"""Detect this machine's CPU model, core counts, key ISA flags and the CPUKernelWiki tier id.

Stdlib only. Linux (/proc/cpuinfo, lscpu), macOS (sysctl), Windows (ctypes + platform).
  python3 scripts/detect_cpu.py
  python3 scripts/detect_cpu.py --json
"""
import argparse
import ctypes
import json
import os
import platform
import re
import subprocess
import sys

X86_FLAGS = ["sse4_2", "avx", "avx2", "fma", "f16c", "avx_vnni", "avx512f", "avx512bw", "avx512vl", "avx512dq",
             "avx512_vnni", "avx512_bf16", "avx512_fp16", "amx_tile", "amx_int8", "amx_bf16", "amx_fp16"]
ARM_FLAGS = ["asimd", "asimddp", "asimdhp", "fphp", "i8mm", "bf16", "sve", "sve2", "sme", "sme2"]


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def linux():
    info = {"model": "", "flags": set(), "logical": os.cpu_count()}
    txt = open("/proc/cpuinfo", encoding="utf-8", errors="replace").read() if os.path.exists("/proc/cpuinfo") else ""
    for line in txt.splitlines():
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        if k in ("model name", "Model", "Hardware") and not info["model"]:
            info["model"] = v
        if k in ("flags", "Features") and not info["flags"]:
            info["flags"] = set(v.split())
    out = sh(["lscpu"])
    for pat, key in ((r"Thread\(s\) per core:\s+(\d+)", "tpc"), (r"Core\(s\) per socket:\s+(\d+)", "cps"),
                     (r"Socket\(s\):\s+(\d+)", "sockets"), (r"NUMA node\(s\):\s+(\d+)", "numa")):
        m = re.search(pat, out)
        if m:
            info[key] = int(m.group(1))
    if "model" in info and not info["model"]:
        m = re.search(r"Model name:\s+(.+)", out)
        info["model"] = m.group(1).strip() if m else platform.processor()
    return info


def macos():
    info = {"model": sh(["sysctl", "-n", "machdep.cpu.brand_string"]), "flags": set(), "logical": os.cpu_count()}
    for n in ("hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu", "hw.cachelinesize", "hw.pagesize",
              "hw.l1dcachesize", "hw.l2cachesize"):
        v = sh(["sysctl", "-n", n])
        if v:
            info[n] = v
    for line in sh(["sysctl", "hw.optional"]).splitlines():
        k, _, v = line.partition(":")
        if v.strip() == "1":
            name = k.split(".")[-1].lower().replace("feat_", "")
            info["flags"].add({"dotprod": "asimddp", "fp16": "asimdhp", "i8mm": "i8mm", "bf16": "bf16",
                               "sme": "sme", "sme2": "sme2", "advsimd": "asimd"}.get(name, name))
    if platform.machine() == "arm64":
        info["flags"].add("asimd")
    else:
        info["flags"] |= {f.lower().replace(".", "_") for f in sh(["sysctl", "-n", "machdep.cpu.features"]).split()}
        info["flags"] |= {f.lower().replace(".", "_") for f in sh(["sysctl", "-n", "machdep.cpu.leaf7_features"]).split()}
    return info


def windows():
    info = {"model": platform.processor(), "flags": set(), "logical": os.cpu_count()}
    k32 = ctypes.windll.kernel32
    # PF_* constants from winnt.h
    table = {"avx": 39, "avx2": 40, "avx512f": 41, "asimd": 29, "asimddp": 43, "sve": 46, "sve2": 47}
    for name, pf in table.items():
        try:
            if k32.IsProcessorFeaturePresent(pf):
                info["flags"].add(name)
        except Exception:
            pass
    if "avx2" in info["flags"]:
        info["flags"].add("fma")          # no PF_* constant for FMA3; every AVX2 x86 CPU has it
    out = sh(["powershell", "-NoProfile", "-Command",
              "Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json"])
    try:
        d = json.loads(out)
        info["model"] = d.get("Name", info["model"]).strip()
        info["cores"] = d.get("NumberOfCores")
        info["logical"] = d.get("NumberOfLogicalProcessors")
    except Exception:
        pass
    return info


def tier(flags, machine):
    m = machine.lower()
    if m in ("x86_64", "amd64", "i386", "i686"):
        if "amx_tile" in flags:
            return "x86-amx"
        if "avx512f" in flags:
            return "x86-avx512"
        if "avx2" in flags and ("fma" in flags or "fma3" in flags):
            return "x86-avx2"
        return "x86-baseline (below AVX2: most of this wiki does not apply)"
    if m in ("aarch64", "arm64"):
        if "sme" in flags:
            return "arm-sme"
        if "sve" in flags or "sve2" in flags:
            return "arm-sve"
        return "arm-neon"
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    sysname = platform.system()
    info = {"Linux": linux, "Darwin": macos, "Windows": windows}.get(sysname, lambda: {"model": platform.processor(), "flags": set(), "logical": os.cpu_count()})()
    flags = info["flags"]
    want = X86_FLAGS if platform.machine().lower() in ("x86_64", "amd64") else ARM_FLAGS
    shown = [f for f in want if f in flags or (f == "asimdhp" and "fphp" in flags)]
    t = tier(flags, platform.machine())
    out = {"os": sysname, "machine": platform.machine(), "model": info.get("model"), "logical_cpus": info.get("logical"),
           "tier": t, "flags": shown}
    for k, v in info.items():
        if k not in ("model", "flags", "logical"):
            out[k] = v
    if a.json:
        print(json.dumps(out, indent=2, default=str))
        return
    print(f"OS / machine : {sysname} / {platform.machine()}")
    print(f"CPU          : {out['model']}")
    print(f"logical CPUs : {out['logical_cpus']}" + "".join(f" | {k}={v}" for k, v in out.items()
                                                           if k not in ("os", "machine", "model", "logical_cpus", "tier", "flags")))
    print(f"ISA flags    : {' '.join(shown) if shown else '(none of the tracked flags found)'}")
    print(f"wiki tier    : {t}")
    if sysname == "Windows" and platform.machine().lower() in ("amd64", "x86_64") and "avx2" not in flags:
        print("note         : flags come from IsProcessorFeaturePresent; AVX2/AVX-512 may be missing under emulation or old Windows builds")
    print("next         : python3 scripts/cpu_info.py \"<model words>\"   (e.g. the model name above)")


if __name__ == "__main__":
    main()
