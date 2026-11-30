#!/usr/bin/env python3
"""UniversalKernelWiki — one entry point for the bundled kernel-optimization wikis (stdlib only).

Platforms (see data/platforms.json): hopper-blackwell, small-nvidia, cpu, plus the cross-platform `bridge` pages.

  kw.py where  "H100 wgmma"                 which platform(s) answer this, and why
  kw.py query  "double buffering" --arch 4090 [--platform auto|all|hb|small|cpu|bridge] [--tag T] [--type TY] [--limit N] [--compact]
  kw.py get    hw-tma | small-nvidia:hw-t4-sm75 | bridge-which-platform [--frontmatter-only] [--follow] [--body-only] [--include-code]
  kw.py grep   "ldmatrix" [-i] [--platform P] [--context N]
  kw.py info   4090 h100 "epyc 9654" [--compact] [--mhz N] [--ghz N] [--model-gb N]
  kw.py compare 4090 h100 b200 "epyc 9654" "m4 pro" [--model-gb 4.5]
  kw.py detect                              this machine: NVIDIA GPUs (nvidia-smi) and CPU -> platform + next commands
  kw.py preflight PROJECT_ROOT [--entry RELATIVE_SCRIPT] [--config RELATIVE_CONFIG] [--json]
  kw.py platforms | index | validate [--quick] | selftest
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

try:  # Windows consoles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
try:
    REG = json.loads((ROOT / "data" / "platforms.json").read_text(encoding="utf-8"))
except (OSError, ValueError) as _e:
    sys.exit(f"kw.py: cannot read data/platforms.json ({_e}); is this the UniversalKernelWiki folder?")
PLATS: dict = REG["platforms"]
PIDS = list(PLATS)
GPU_PIDS = ("hopper-blackwell", "small-nvidia")
BRIDGE_DIR = ROOT / REG["bridge"]["dir"]
SHORT = {"hopper-blackwell": "hb", "small-nvidia": "small", "cpu": "cpu"}


# --------------------------------------------------------------------------- helpers
def pdir(pid: str) -> Path:
    return ROOT / PLATS[pid]["dir"]


def run_platform(pid: str, script: str, args: list[str], timeout: int = 300):
    """Run one platform script in its own directory with its own root; returns (rc, stdout, stderr)."""
    d = pdir(pid)
    env = dict(os.environ)
    for p in PLATS.values():          # a stray override must never point a platform at another root
        env.pop(p["env"], None)
    env[PLATS[pid]["env"]] = str(d)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [sys.executable, "-B", str(d / "scripts" / script), *args]
    try:
        r = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s: {script}"
    return r.returncode, r.stdout, r.stderr


def resolve_platform(name: str):
    n = name.strip().lower()
    if n in ("auto", "all"):
        return n
    if n == "bridge" or n in REG["bridge"].get("aliases", []):
        return "bridge"
    for pid, p in PLATS.items():
        if n == pid or n in p.get("aliases", []):
            return pid
    raise SystemExit(f"unknown platform {name!r}; use auto, all, bridge, " + ", ".join(f"{p} ({SHORT[p]})" for p in PIDS))


def header(title: str):
    print(f"\n=== {title} " + "=" * max(3, 70 - len(title)))


def read_fm(path: Path):
    """Very small frontmatter reader (scalars, inline lists, block lists). Returns (dict, body)."""
    txt = path.read_text(encoding="utf-8", errors="replace")
    if not txt.startswith("---"):
        return {}, txt
    end = txt.find("\n---", 3)
    if end == -1:
        return {}, txt
    fm, body = txt[3:end], txt[end + 4:]
    d: dict = {}
    key = None
    for line in fm.splitlines():
        m = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if m:
            key, v = m.group(1), m.group(2).strip()
            if v.startswith("[") and v.endswith("]"):
                d[key] = [x.strip().strip("'\"") for x in v[1:-1].split(",") if x.strip()]
            elif v == "":
                d[key] = []
            else:
                d[key] = v.strip("'\"")
        elif key is not None and line.lstrip().startswith("- ") and isinstance(d.get(key), list):
            d[key].append(line.strip()[2:].strip().strip("'\""))
    return d, body


# --------------------------------------------------------------------------- routing
def words(s: str) -> list[str]:
    s = s.lower().replace("_", " ")
    out = []
    for w in re.split(r"[^a-z0-9а-яё.+:]+", s):
        w = w.strip(".+:")
        out.extend(x for x in w.split(".") if x)       # cp.async -> cp async ; llama.cpp -> llama cpp
    return out


NEG_NEXT = {"l4": {"cache"}}                                   # "L4 cache" is a cache level, not the L4 GPU
UNIT_WORDS = {"element", "elements", "item", "items", "row", "rows", "column", "columns", "col", "cols", "byte", "bytes", "kb", "mb", "thread",
              "threads", "block", "blocks", "iteration", "iterations", "sample", "samples", "token", "tokens", "point", "points", "value", "values",
              "float", "floats", "int", "ints", "dim", "dims", "batch", "hz", "px", "pixels", "x"}      # "softmax over 4080 elements" is not an RTX 4080


def _blocked(comp: str, qw: list, end: int) -> bool:
    nxt = qw[end] if end < len(qw) else ""
    if nxt in NEG_NEXT.get(comp, ()):
        return True
    return bool(re.fullmatch(r"[1-5]\d{3}", comp)) and nxt in UNIT_WORDS


def match(tw: tuple, qw: list[str]) -> bool:
    n = len(tw)
    comp = "".join(tw)
    if n and any(tuple(qw[i:i + n]) == tw and not _blocked(comp, qw, i + n) for i in range(len(qw) - n + 1)):
        return True
    if n == 1 and len(comp) >= 6 and re.fullmatch(r"[а-яё]+", comp):      # Russian endings: видеокарте, процессорах (not "процесс")
        if any(w.startswith(comp[:-1]) for w in qw):
            return True
    if len(comp) >= 5:                                   # "rtx3080" == "rtx 3080", "sm90a" == "sm 90a"
        for k in range(1, 5):
            for i in range(len(qw) - k + 1):
                if "".join(qw[i:i + k]) == comp and not _blocked(comp, qw, i + k):
                    return True
    return False


SHORT_OK = {"t4", "l4", "p4"}
GENERIC_DERIVED = {"turing", "pascal", "ada", "titan", "milan", "cobalt"}      # also ordinary words; only explicit routing-terms lines may use them


def usable_alias(tw: tuple, pid: str) -> bool:
    comp = "".join(tw)
    if len(comp) <= 2 and comp not in SHORT_OK:
        return False
    if re.fullmatch(r"[0-9.:+]+", comp):
        return pid == "small-nvidia" and re.fullmatch(r"[1-5]\d{3}", comp) is not None
    return True


_TERMS = None
_NOTES: dict = {}
_OOS: list = []


def load_terms():
    global _TERMS
    if _TERMS is not None:
        return _TERMS
    seen, terms = set(), []

    def add(pid, strength, raw, derived=False):
        tw = tuple(words(raw))
        if not tw or (derived and (not usable_alias(tw, pid) or "".join(tw) in GENERIC_DERIVED)):
            return
        k = (pid, strength, tw)
        if k not in seen:
            seen.add(k)
            terms.append((pid, strength, tw, raw))

    # 1. curated file
    for line in (ROOT / "data" / "routing-terms.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("oos |"):
            for raw in line.split("|", 1)[1].split(","):
                if raw.strip():
                    _OOS.append((tuple(words(raw)), raw.strip()))
            continue
        parts = [x.strip() for x in line.split("|", 2)]
        if len(parts) != 3:
            continue
        pid, strength, rest = parts
        if pid == "note":
            _NOTES[tuple(words(strength))] = rest
            continue
        targets = list(GPU_PIDS) if pid == "gpu-generic" else [pid]
        for t in targets:
            for raw in rest.split(","):
                if raw.strip():
                    add(t, strength.lower(), raw.strip())
    # 2. architecture lines of the two txt alias files
    for pid, pat in (("small-nvidia", r"^sm\d+$"), ("cpu", r"^(x86|arm)-\w+$")):
        f = pdir(pid) / "data" / "aliases.txt"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, vals = line.split(":", 1)
            if re.match(pat, key.strip()):
                add(pid, "strong", key.strip(), derived=True)
                for v in vals.split(","):
                    add(pid, "strong", v.strip().strip('"'), derived=True)
    # 3. device names of the spec tables
    for pid, rel in (("small-nvidia", "platforms/small-nvidia/data/gpu-specs.csv"), ("hopper-blackwell", "data/dc-gpu-specs.csv"),
                     ("cpu", "platforms/cpu/data/cpu-specs.csv")):
        f = ROOT / rel
        if f.exists():
            with open(f, encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    add(pid, "strong", r["name"], derived=True)
    _TERMS = terms
    return terms


class Route:
    def __init__(self, selected, mode, hits, notes):
        self.selected, self.mode, self.hits, self.notes = selected, mode, hits, notes


SM_PLATFORM = {**{n: "hopper-blackwell" for n in (90, 100, 103)}, **{n: "small-nvidia" for n in (60, 61, 70, 75, 80, 86, 89, 120, 121)}}
OOS_NOTE = ("Out of scope for this skill: {terms}. It covers NVIDIA Hopper / datacenter Blackwell, Pascal-to-Ada and consumer Blackwell GPUs, and x86-64 / AArch64 CPUs; "
            "anything below applies to those targets only.")


def rule_hits(text: str, qw: list) -> dict:
    """Pattern rules that the plain term lists cannot express. Returns {platform: [label, ...]} (strong hits)."""
    low = text.lower()
    out: dict = {}

    def add(pid, label):
        out.setdefault(pid, []).append(label)
    for m in re.finditer(r"\b(?:sm|compute)[ _]?(\d{2,3})[a-z]?\b", low):
        pid = SM_PLATFORM.get(int(m.group(1)))
        if pid:
            add(pid, m.group(0))
    for m in re.finditer(r"\b(?:compute capability|cc|sm)\s*(\d{1,2})\.(\d)\b", low):
        pid = SM_PLATFORM.get(int(m.group(1)) * 10 + int(m.group(2)))
        if pid:
            add(pid, m.group(0))
    if re.search(r"\bi[3579][ -]\d{4,5}[a-z]{0,2}\b", low):                       # "i7-11800H" without the word Core
        add("cpu", "intel core model")
    if re.search(r"\bm[1-5]\b", low) and (set(qw) & {"apple", "mac", "macbook", "imac", "mini", "studio", "silicon", "pro", "max", "ultra"}):
        add("cpu", "apple m-series")
    return out


def route(text: str, arch: str | None = None) -> Route:
    qw = words(text + (" " + arch if arch else ""))
    terms = load_terms()
    hits = {p: {"strong": [], "family": [], "weak": []} for p in PIDS}
    for pid, strength, tw, raw in terms:
        if match(tw, qw) and raw not in hits[pid][strength]:
            hits[pid][strength].append(raw)
    for pid, labels in rule_hits(text + (" " + arch if arch else ""), qw).items():
        hits[pid]["strong"].extend(x for x in labels if x not in hits[pid]["strong"])
    if set(qw) & {"altra", "ampereone", "computing"}:                 # Ampere Computing CPUs are not the Ampere GPU generation
        hits["small-nvidia"]["strong"] = [x for x in hits["small-nvidia"]["strong"] if x != "ampere"]
    strong = [p for p in PIDS if hits[p]["strong"]]
    notes = []
    for tw, txt in _NOTES.items():
        if tw == ("blackwell",) and strong:               # ambiguity note only when the family name decided the routing
            continue
        if match(tw, qw) and txt not in notes:
            notes.append(txt)
    oos = [raw for tw, raw in _OOS if match(tw, qw)]
    if oos:
        notes.append(OOS_NOTE.format(terms=", ".join(dict.fromkeys(oos))))
    if strong:
        sel = list(strong)
        if (set(qw) & {"gh200", "gb200", "gb300"}) and (set(qw) & {"cpu", "host", "grace", "arm", "neoverse", "sve", "sve2", "процессор"}) and "cpu" not in sel:
            sel.append("cpu")                                  # superchip: the question is about the Grace half as well
            hits["cpu"]["strong"].append("grace host cpu")
        return Route(sel, "strong", hits, notes)
    fam = [p for p in PIDS if hits[p]["family"]]
    if fam:
        return Route(fam, "family", hits, notes)
    wk = {p: len(hits[p]["weak"]) for p in PIDS}
    m = max(wk.values())
    if m > 0:
        return Route([p for p in PIDS if wk[p] == m], "weak", hits, notes)
    return Route(list(PIDS), "none", hits, notes)


def _specific(got: list) -> list:
    """Drop matched terms that are only part of a longer matched term (zen+ next to zen 4, avx next to avx 512)."""
    tws = [(g, words(g)) for g in got]
    keep = [g for g, w in tws if not any(w != w2 and len(w2) > len(w) and any(w2[i:i + len(w)] == w for i in range(len(w2) - len(w) + 1)) for _, w2 in tws)]
    return keep or got


def describe_route(r: Route):
    if r.mode == "none":
        print("  no device or architecture recognised -> every platform is searched:")
    for p in r.selected:
        got = _specific(r.hits[p][r.mode]) if r.mode in ("strong", "family", "weak") else []
        why = f"matched {r.mode}: {', '.join(got[:6])}" if got else ""
        print(f"  {p:<17} {PLATS[p]['label']}" + (f"\n  {'':<17} {why}" if why else ""))
    for n in r.notes:
        print(f"  note: {n}")
    if r.mode == "weak":
        print("  (only generic vocabulary matched; add the GPU/CPU model or use --platform all to widen)")
    if r.mode == "family":
        print("  (family name only; add the product name or SM number to narrow)")


def cmd_where(a):
    text = " ".join(a.text)
    r = route(text)
    print(f'Query: "{text}"')
    print("Platforms:")
    describe_route(r)
    print("  bridge            cross-platform pages are searched as well (kw.py query ... --platform bridge)")


# --------------------------------------------------------------------------- bridge pages
def bridge_pages():
    out = []
    if BRIDGE_DIR.is_dir():
        for f in sorted(BRIDGE_DIR.glob("*.md")):
            fm, body = read_fm(f)
            out.append({"id": fm.get("id", f.stem), "fm": fm, "body": body, "path": f})
    return out


STOP = {"the", "and", "for", "with", "how", "what", "this", "that", "from", "into", "kernel", "kernels", "on", "to", "of", "in", "a", "is",
        "why", "best", "way", "my", "do", "does", "can", "should", "when", "which", "an", "are", "it", "be", "at", "or", "we", "you", "your",
        "there", "would", "could", "need", "want", "help", "please", "about", "not", "so", "if", "than", "then", "me", "our", "i", "write", "make", "using", "use"}


def bridge_search(text: str, limit: int, tag=None, ptype=None):
    qw = [w for w in words(text) if len(w) >= 3 and w not in STOP]
    res = []
    for pg in bridge_pages():
        fm = pg["fm"]
        if tag and tag.lower() not in [t.lower() for t in fm.get("tags", [])]:
            continue
        if ptype and ptype not in ("bridge", fm.get("type", "bridge")):
            continue
        title, tags, pid = fm.get("title", "").lower(), " ".join(fm.get("tags", [])).lower(), fm.get("id", "").lower()
        body = pg["body"].lower()
        score = 0
        for w in qw:
            score += 3 * (w in title) + 2 * (w in tags or w in pid) + min(3, body.count(w))
        if score or (not qw and not text.strip()):
            res.append((score, pg))
    res.sort(key=lambda x: -x[0])
    return res[:limit]


def print_bridge(res, compact=False):
    if not res:
        print("(no bridge page matches)")
        return
    for score, pg in res:
        fm = pg["fm"]
        line = f"{fm.get('id')}  [bridge; platforms={','.join(fm.get('platforms', []))}; conf={fm.get('confidence', '?')}]  {fm.get('title', '')}"
        print(line)
        if not compact:
            print(f"    {pg['path'].relative_to(ROOT).as_posix()}")


# --------------------------------------------------------------------------- query / get / grep
def map_type(pid: str, t: str | None):
    if not t:
        return None, False
    p = PLATS[pid]
    t = p.get("type_map", {}).get(t, t)
    return (t, True) if t in p["types"] else (None, True)


def kw_tokens(text: str, cap: int = 12) -> list[str]:
    """Split a free-text question into keywords: strip punctuation, drop filler words once the question has >= 4 words."""
    toks = [t.strip("?!,;:()[]{}\"'`") for t in text.split()]
    toks = [t[:-1] if len(t) > 1 and t.endswith(".") else t for t in toks if t]
    if len(toks) >= 4:
        kept = [t for t in toks if t.lower() not in STOP]
        toks = kept or toks
    return toks[:cap]


# ---- --arch resolution: the alias files of small-nvidia / cpu, the spec tables, and hb's product mapping
_ARCH = None
ARCH_FILLER = {"nvidia", "geforce", "amd", "intel", "apple", "tesla", "gpu", "cpu", "processor"}


def _norm(s: str) -> str:
    return re.sub(r"[\s_.\-]+", "", s.lower())


def arch_maps() -> dict:
    global _ARCH
    if _ARCH is None:
        m: dict = {}
        for pid, pat in (("small-nvidia", r"^sm\d+$"), ("cpu", r"^(x86|arm)-\w+$")):
            f = pdir(pid) / "data" / "aliases.txt"
            if not f.exists():
                continue
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                key, vals = line.split(":", 1)
                key = key.strip()
                if re.match(pat, key):
                    for v in [key] + [x.strip().strip('"') for x in vals.split(",")]:
                        if v:
                            m.setdefault(_norm(v), {})[pid] = key
        extra = ROOT / "data" / "arch-extra.txt"                           # cloud instance families and similar aliases
        if extra.exists():
            for line in extra.read_text(encoding="utf-8").splitlines():
                parts = [x.strip() for x in line.split("|")]
                if len(parts) == 3 and not line.lstrip().startswith("#") and parts[0] in PLATS:
                    for v in parts[2].split(","):
                        if v.strip():
                            m.setdefault(_norm(v), {})[parts[0]] = parts[1]
        for tag in ("avx2", "avx512", "amx", "neon", "sve", "sme"):       # bare ISA words also work as --arch on cpu
            m.setdefault(tag, {})["cpu"] = tag
        _ARCH = m
    return _ARCH


def resolve_arch(arch: str) -> dict:
    """{platform: value to pass to that platform's arch flag} for the platforms that know this architecture / device alias."""
    maps = arch_maps()
    n = _norm(arch)
    if n in maps:
        return dict(maps[n])
    stripped = [w for w in words(arch) if w not in ARCH_FILLER]
    if stripped and _norm(" ".join(stripped)) in maps:
        return dict(maps[_norm(" ".join(stripped))])
    out: dict = {}
    if re.fullmatch(r"sm_?(90|100|103)[a-z]?|hopper|blackwell", arch.strip().lower()) or route(arch).hits["hopper-blackwell"]["strong"]:
        out["hopper-blackwell"] = arch
    rows = best_rows(arch, all_spec_rows())                      # device name -> its architecture id
    for pid, getter in (("small-nvidia", lambda r: "sm" + r["cc"].replace(".", "") if r.get("cc") else None), ("cpu", lambda r: r.get("arch"))):
        vals = {getter(r["raw"]) for r in rows if r["platform"] == pid}
        if len(vals) == 1 and None not in vals:
            out.setdefault(pid, vals.pop())
    return out


def relaxed_query(pid: str, kws: list, opts: list, limit: int) -> str:
    """small-nvidia and cpu queries AND their keywords. When nothing matches all of them, list pages that match some words, best first."""
    cand = [w for w in kws if len(w) >= 3 and w.lower() not in STOP and not w.startswith("-")]
    if len(cand) > 6:                                         # one subprocess per keyword: keep the longest (rarest) six
        keep = set(sorted(range(len(cand)), key=lambda i: -len(cand[i]))[:6])
        cand = [w for i, w in enumerate(cand) if i in keep]
    rest = list(opts)
    if "--compact" not in rest:
        rest.append("--compact")
    hits: dict = {}
    for w in cand:
        rc, out, err = run_platform(pid, PLATS[pid]["query"], rest + ["--", w])
        for line in out.splitlines():
            if line and not line.startswith((" ", "#", "no matches")):
                hits.setdefault(line, []).append(w)
    if not hits:
        return ""
    ranked = sorted(hits.items(), key=lambda kv: -len(kv[1]))[:limit]
    return ("(no page matches all keywords; pages matching some of them, best first - add --strict to disable)\n"
            + "\n".join(f"{line}   <- {', '.join(ws)}" for line, ws in ranked))


def cmd_query(a):
    text = " ".join(a.text)
    kws = kw_tokens(text)
    if not kws and not (a.tag or a.type or a.arch):
        sys.exit("kw.py query: give keywords, --tag, --type or --arch, e.g.  kw.py query 'double buffering' --arch T4")
    if re.search(r"[а-яё]", text.lower()):
        print("[hint] the wikis are in English: translate the keywords (e.g. 'матричное умножение' -> 'matmul gemm')", file=sys.stderr)
    sel = resolve_platform(a.platform)
    auto = sel in ("auto", "all")
    known = resolve_arch(a.arch) if a.arch else {}
    if a.arch and not known:
        print(f"[warn] --arch {a.arch!r} is not an alias of any platform (examples: sm89, 4090, h100, b200, zen4, m4, graviton3); it is used as a literal filter value", file=sys.stderr)
    if sel == "auto":
        r = route(text, a.arch)
        if r.mode == "strong" or not known:
            plats, mode = r.selected, r.mode
        else:
            plats, mode = [p for p in PIDS if p in known], "arch"
        print(f"[router] {', '.join(plats)} ({mode}) + bridge")
        for n in r.notes:
            print(f"[router] note: {n}")
    elif sel == "all":
        plats = list(PIDS)
    elif sel == "bridge":
        plats = []
    else:
        plats = [sel]
    limit = a.limit or (10 if len(plats) == 1 and not auto else 5)
    for pid in plats:
        header(f"{pid} - {PLATS[pid]['label']}")
        t, asked = map_type(pid, a.type.lower() if a.type else None)
        if asked and t is None:
            msg = f"type '{a.type}' does not exist on {pid}; types: {', '.join(PLATS[pid]['types'])}"
            if not auto:
                sys.exit(f"kw.py query: {msg}")
            print(f"({msg})")
            continue
        opts = []
        if t:
            opts += ["--type", t]
        if a.tag:
            opts += ["--tag", a.tag]
        if a.arch:
            if pid in known:
                opts += [PLATS[pid]["arch_flag"], known[pid]]
            elif known and auto:
                print(f"(--arch {a.arch} is not a target of this platform; skipped)")
                continue
            else:
                if known:
                    print(f"[warn] --arch {a.arch!r} is not known on {pid}; used as a literal filter value", file=sys.stderr)
                opts += [PLATS[pid]["arch_flag"], a.arch]
        opts += ["--limit", str(limit)]
        if a.compact:
            opts.append("--compact")
        rc, out, err = run_platform(pid, PLATS[pid]["query"], opts + ["--", *kws])
        out = out.rstrip()
        if rc != 0 and err.strip():
            print(err.strip().splitlines()[-1], file=sys.stderr)
        if out.lower().startswith("no matches") and not a.strict and len([w for w in kws if len(w) >= 3 and w.lower() not in STOP]) >= 2:
            out = relaxed_query(pid, kws, opts, limit) or out
        if out.lower().startswith("no matches"):
            out = f"no matches on {pid} (try fewer or different keywords, or: kw.py grep '<regex>' --platform {SHORT[pid]})"
        print(out if out else "(no results)")
    if sel in ("auto", "all", "bridge"):
        header("bridge - cross-platform pages")
        print_bridge(bridge_search(" ".join(kws), 3 if sel != "bridge" else limit, a.tag, a.type.lower() if a.type else None), a.compact)


_INDEX = None


def load_index(refresh=False):
    global _INDEX
    if _INDEX is not None and not refresh:
        return _INDEX
    f = ROOT / "data" / "page-index.json"
    if f.exists() and not refresh:
        try:
            idx = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(idx, dict) and isinstance(idx.get("pages"), list):
                _INDEX = idx
                return _INDEX
        except (OSError, ValueError):
            pass                                              # damaged index: rebuild it in memory
    _INDEX = build_index()
    return _INDEX


def build_index():
    pages = []
    for pid in PIDS:
        for f in sorted((pdir(pid) / "wiki").rglob("*.md")):
            fm, _ = read_fm(f)
            if "id" not in fm:
                continue
            arch = fm.get("architecture") or fm.get("architectures") or []
            pages.append({"id": fm["id"], "platform": pid, "type": fm.get("type", ""), "title": fm.get("title", ""),
                          "arch": arch if isinstance(arch, list) else [arch], "confidence": fm.get("confidence", ""),
                          "path": f.relative_to(ROOT).as_posix()})
    for pg in bridge_pages():
        fm = pg["fm"]
        pages.append({"id": fm.get("id", pg["path"].stem), "platform": "bridge", "type": "bridge", "title": fm.get("title", ""),
                      "arch": fm.get("platforms", []), "confidence": fm.get("confidence", ""),
                      "path": pg["path"].relative_to(ROOT).as_posix()})
    return {"version": 1, "pages": pages}


SOURCE_PREFIXES = ("pr-", "doc-", "blog-", "contest-")
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def _inside(p: Path, d: Path) -> bool:
    try:
        p.resolve().relative_to(d.resolve())
        return True
    except (ValueError, OSError):
        return False


def _locate_file(p: Path):
    """An existing regular file inside the skill -> (platform | 'bridge' | 'root', lookup string); otherwise None."""
    try:
        rp = p.resolve()
        if not rp.is_file() or not _inside(rp, ROOT):
            return None
    except OSError:
        return None
    for pid in PIDS:
        if _inside(rp, pdir(pid)):
            return pid, rp.relative_to(pdir(pid).resolve()).as_posix()
    if _inside(rp, BRIDGE_DIR):
        for pg in bridge_pages():
            if pg["path"].resolve() == rp:
                return "bridge", pg["id"]
        return None
    return "root", rp.relative_to(ROOT.resolve()).as_posix()


def find_page(ident: str):
    """Return (platform, lookup) for a page id, 'platform:id', a source id or a path inside the skill; (None, ident) when not found.
    Paths are confined to the skill tree; an ambiguous relative name (README.md) is an error that lists the candidates."""
    ident = ident.strip().replace("\\", "/")                        # Windows paths (references\primer.md) mean the same as references/primer.md
    plat = None
    if ":" in ident and not re.match(r"^[A-Za-z]:[\\/]", ident):
        head, tail = ident.split(":", 1)
        try:
            r = resolve_platform(head)
        except SystemExit:
            r = None
        if r in PIDS or r == "bridge":
            plat, ident = r, tail.strip()
    if not ident or ".." in Path(ident).parts:
        return None, ident
    for p in load_index()["pages"]:
        if p["id"] == ident and (plat is None or p["platform"] == plat):
            return p["platform"], ident
    if plat in (None, "hopper-blackwell") and ident.startswith(SOURCE_PREFIXES) and SAFE_ID.match(ident):
        return "hopper-blackwell", ident
    found: dict = {}
    if "/" in ident and plat in (None, "bridge") and not Path(ident).expanduser().is_absolute():
        loc = _locate_file(ROOT / ident)                          # a path with directories is read from the skill root first (references/primer.md)
        if loc:
            return loc
    def add(p: Path):
        loc = _locate_file(p)
        if loc and (plat is None or loc[0] == plat):
            found.setdefault(loc, loc)
    pe = Path(ident).expanduser()
    if pe.is_absolute():
        add(pe)
    else:
        for t in [ident] + ([] if ident.endswith(".md") else [ident + ".md"]):
            for pid in ([plat] if plat in PIDS else ([] if plat == "bridge" else PIDS)):
                add(pdir(pid) / t)
            if plat in (None, "bridge"):
                add(BRIDGE_DIR / t)
            if plat is None:
                add(ROOT / t)
    if len(found) > 1:
        sys.exit(f"kw.py: {ident!r} is ambiguous: " + ", ".join(f"{p}:{l}" for p, l in found) + " - prefix it with a platform, e.g. " + next(iter(found))[0] + ":" + ident)
    if found:
        return next(iter(found))
    return None, ident


def frontmatter_text(txt: str) -> str:
    if not txt.startswith("---"):
        return ""
    end = txt.find("\n---", 3)
    return txt[3:end].strip("\n") if end != -1 else ""


def cmd_get(a):
    plat, ident = find_page(a.page)
    if plat is None:
        close = [p["id"] for p in load_index()["pages"] if ident.lower() in p["id"].lower()][:8] if ident and ".." not in ident else []
        sys.exit(f"page not found: {a.page}" + (f"\nsimilar ids: {', '.join(close)}" if close else "") + "\n(use an id from queries/all-pages.md, 'platform:id', or a path inside the skill)")
    print(f"[platform: {plat}]", file=sys.stderr)
    path, direct = None, False
    if plat == "bridge":
        pg = next((x for x in bridge_pages() if x["id"] == ident), None)
        path = pg["path"] if pg else None
    elif plat == "root":
        path = ROOT / ident
    else:
        ent = next((x for x in load_index()["pages"] if x["id"] == ident and x["platform"] == plat), None)
        cand = (ROOT / ent["path"]) if ent else (pdir(plat) / ident)
        path = cand if cand.is_file() else None
        if ent is None and path is not None and _inside(path, pdir(plat) / "wiki"):       # a path to a wiki page: use the page's id
            wid = read_fm(path)[0].get("id")
            if wid and any(x["id"] == wid and x["platform"] == plat for x in load_index()["pages"]):
                ident, ent = wid, True
        direct = ent is None and path is not None                 # README.md, sources/..., data files: not addressable by the platform tool
    if plat in ("bridge", "root") or (path and (a.body_only or direct)):
        if path is None:
            sys.exit(f"page not found: {a.page}")
        txt = path.read_text(encoding="utf-8", errors="replace")
        for ours, asked in (("follow", a.follow), ("include-code", a.include_code)):
            if asked:
                print(f"[note] --{ours} has no effect here (platform {plat}); ignored", file=sys.stderr)
        if a.frontmatter_only:
            fm_txt = frontmatter_text(txt)
            print(fm_txt if fm_txt else "(no frontmatter)")
        elif a.body_only:
            print(read_fm(path)[1].lstrip("\n").rstrip("\n"))
        else:
            sys.stdout.write(txt if txt.endswith("\n") else txt + "\n")
        return
    p = PLATS[plat]
    args = []
    flags = p["get_flags"]
    for ours, asked in (("frontmatter-only", a.frontmatter_only), ("body-only", a.body_only), ("follow", a.follow), ("include-code", a.include_code)):
        if asked:
            if ours in flags:
                args.append(flags[ours])
            else:
                print(f"[note] --{ours} is not supported by platform {plat}; ignored", file=sys.stderr)
    rc, out, err = run_platform(plat, p["get"], [*args, ident])
    sys.stdout.write(out)
    if rc != 0:
        lines = err.strip().splitlines()
        sys.stderr.write((err if len(lines) <= 3 else lines[-1] + "\n") if lines else f"{p['get']} failed (rc {rc})\n")
        sys.exit(rc)


def cmd_grep(a):
    flags = re.I if a.ignore_case else 0
    try:
        rx = re.compile(a.pattern, flags)
    except re.error as e:
        sys.exit(f"kw.py grep: invalid regex {a.pattern!r}: {e}")
    sel = resolve_platform(a.platform)
    plats = list(PIDS) if sel in ("auto", "all") else ([] if sel == "bridge" else [sel])
    if sel == "auto":
        r = route(a.pattern)
        if r.mode != "none":
            plats = r.selected
    for pid in plats:
        header(f"{pid}")
        if pid == "hopper-blackwell":
            args = ["--only", "wiki", "--context", str(a.context), "--limit", "10", "--", a.pattern]
            if not a.ignore_case and a.pattern != a.pattern.lower():
                print("(note: the hopper-blackwell search ignores case)")
        else:
            args = ["--context", str(a.context)] + (["-i"] if a.ignore_case else []) + ["--", a.pattern]
        rc, out, err = run_platform(pid, PLATS[pid]["grep"], args)
        if rc != 0 and err.strip():
            print(err.strip().splitlines()[-1], file=sys.stderr)
        lines = out.rstrip().splitlines()
        print("\n".join(lines[: a.max_lines]) if lines else "(no matches)")
        if len(lines) > a.max_lines:
            print(f"... {len(lines) - a.max_lines} more lines (use --max-lines)")
    if sel in ("auto", "all", "bridge"):
        header("bridge")
        lines = []
        for pg in bridge_pages():
            for i, line in enumerate(pg["path"].read_text(encoding="utf-8").splitlines(), 1):
                if rx.search(line):
                    lines.append(f"{pg['path'].relative_to(ROOT).as_posix()}:{i}: {line.strip()[:200]}")
        print("\n".join(lines[: a.max_lines]) if lines else "(no matches)")
        if len(lines) > a.max_lines:
            print(f"... {len(lines) - a.max_lines} more lines (use --max-lines)")


# --------------------------------------------------------------------------- specs: info / compare
def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def read_csv(rel):
    with open(ROOT / rel, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt(x, nd=1, comma=True):
    """Half-up rounding (Python's round() is half-even: 756.5 -> 756 but 989.5 -> 990)."""
    if x is None:
        return "-"
    d = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return f"{d:,}" if comma else f"{d}"


CC_SM = {"9.0": "sm90", "10.0": "sm100", "10.3": "sm103"}
BAND_GPU, BAND_CPU = (0.5, 0.8), (0.6, 0.8)                     # share of spec bandwidth that real decode loops reach
SPEC_FILLER = {"nvidia", "geforce", "amd", "intel", "apple", "tesla", "gpu", "cpu", "processor", "graphics", "card"}
LOOSE_DROP = re.compile(r"^(\d+(gb|tb|g)|hbm\d*e?|gddr\d*x?|lpddr\d*x?|ddr\d*|sxm\d*|pcie|pci)$")     # capacity / memory type / form factor


def _stok(w: str, nt: list) -> bool:                            # "144" matches "144gb" (unit suffix); "a100" does not match "a1000"; a bare letter matches nothing extra
    return w in nt or (any(c.isdigit() for c in w) and any(re.fullmatch(re.escape(w) + r"[a-z]+", x) for x in nt))


def _score(qt: list, nt: list):
    """None = no match; else (tier, extra): tier 0 = same name, tier 1 = all query tokens present; extra = unmatched name tokens."""
    if not qt or not nt:
        return None
    if qt == nt or "".join(qt) == "".join(nt):
        return (0, 0)
    if all(_stok(w, nt) for w in qt):
        return (1, max(0, len(nt) - len(qt)))
    q = "".join(qt)
    for k in range(1, 5):
        for i in range(len(nt) - k + 1):
            if "".join(nt[i:i + k]) == q:
                return (1, len(nt) - k)
    return None


def _rank(qt: list, rows: list):
    out = []
    for i, r in enumerate(rows):
        s = _score(qt, [w for w in words(r["name"]) if w not in SPEC_FILLER])
        if s is not None:
            out.append((s, i, r))
    out.sort(key=lambda x: (x[0], x[1]))
    return [(s, r) for s, _, r in out]


def find_rows(q: str, rows: list):
    """Rank spec rows for a free-text device name. Returns ([(score, row), ...] best first, note or None).
    Exact name first, then fewest extra name tokens. When nothing matches, capacity / memory-type / form-factor words are dropped and the note says so."""
    qt = [w for w in words(q) if w not in SPEC_FILLER]
    ms = _rank(qt, rows)
    if ms:
        return ms, None
    loose = [w for w in qt if not LOOSE_DROP.match(w)]
    if loose and loose != qt:
        ms = _rank(loose, rows)
        if ms:
            dropped = " ".join(w for w in qt if w not in loose)
            return ms, f"no row has {dropped!r}; matched on {' '.join(loose)!r} only - check the memory size / variant of the row shown"
    return [], None


def closest_rows(q: str, rows: list, n: int = 5) -> list:
    """Rows that share at least one name token with the query (same series), most shared tokens first; for a miss message."""
    qt = {w for w in words(q) if w not in SPEC_FILLER and len(w) >= 2}
    scored = [(len(qt & set(words(r["name"]))), i, r["name"]) for i, r in enumerate(rows)]
    return [name for s, i, name in sorted((x for x in scored if x[0] > 0), key=lambda x: (-x[0], x[1]))[:n]]


def best_rows(q: str, rows: list) -> list:
    ms, _ = find_rows(q, rows)
    return [r for s, r in ms if s == ms[0][0]] if ms else []


_ROWS = None


def all_spec_rows():
    """One record per device over the three spec tables (raw = the CSV row)."""
    global _ROWS
    if _ROWS is not None:
        return _ROWS
    rows = []
    for r in read_csv("platforms/small-nvidia/data/gpu-specs.csv"):
        c, f = fnum(r["fp32_cores"]), fnum(r["boost_mhz"])
        rows.append(dict(platform="small-nvidia", name=r["name"], raw=r, mem=fnum(r["mem_gb"]), bw=fnum(r["bw_gbs"]),
                         fp32=(c * 2 * f / 1e6 if c and f else None), fp32_flag="", tensor=None))
    for r in read_csv("data/dc-gpu-specs.csv"):
        c, f, pub = fnum(r["fp32_cores"]), fnum(r["boost_mhz"]), fnum(r["fp32_tflops_published"])
        fp32, flag = (c * 2 * f / 1e6, "") if c and f else ((pub, "*") if pub else (None, ""))
        rows.append(dict(platform="hopper-blackwell", name=r["name"], raw=r, mem=fnum(r["mem_gb"]), bw=fnum(r["bw_gbs"]),
                         fp32=fp32, fp32_flag=flag, tensor=fnum(r["tc_fp16_dense_tflops"])))
    for r in read_csv("platforms/cpu/data/cpu-specs.csv"):
        c, fpc, g = fnum(r["p_cores"]), fnum(r["fp32_flops_cycle"]), fnum(r["boost_ghz"])
        rows.append(dict(platform="cpu", name=r["name"], raw=r, mem=None, bw=fnum(r["mem_bw_gbs"]),
                         fp32=(c * fpc * g / 1e3 if c and fpc and g else None), fp32_flag="", tensor=None))
    _ROWS = rows
    return rows


def decode_line(bw, mem_gb, model_gb, band) -> str:
    """Decode-ceiling sentence for one device; says so when the weights do not fit."""
    if not bw:
        return ""
    if mem_gb and model_gb > mem_gb:
        return f"  decode ceiling: a {model_gb:g} GB model does not fit in this device's {mem_gb:g} GB of memory"
    top = bw / model_gb
    return (f"  decode ceiling for a {model_gb:g} GB model ~ {fmt(top, 0, False)} tokens/s at 100% of spec bandwidth "
            f"(real: ~{fmt(top * band[0], 0, False)}-{fmt(top * band[1], 0, False)}; one device, batch 1, no KV cache)")


def dc_info(rec, a):
    r = rec["raw"]
    sm = CC_SM.get(r["cc"], "cc" + r["cc"])
    print(f"== NVIDIA {r['name']}  ({r['class']}, {r['arch']}, {sm}) ==")
    print(f"  SMs {r['sms'] or '?'} | FP32 cores {r['fp32_cores'] or '?'}")
    print(f"  Memory {r['mem_gb'] or '?'} GB {r['mem_type'] or '?'}{(' ' + r['bus_bits'] + '-bit') if r['bus_bits'] else ''}, {r['bw_gbs'] or '?'} GB/s"
          f" | L2 {r['l2_mb'] or '?'} MB | power {r['tdp_w'] or '?'} W")
    bw = rec["bw"]
    peaks = [("FP16/BF16", fnum(r["tc_fp16_dense_tflops"])), ("FP8", fnum(r["tc_fp8_dense_tflops"])), ("FP4", fnum(r["tc_fp4_dense_tflops"]))]
    print("  Dense tensor-core peak (TFLOPS): " + " | ".join(f"{n} {fmt(v, 1) if v else 'n/a'}" for n, v in peaks))
    if bw:
        print("  Tensor ridge point (peak / HBM bandwidth, FLOP/B): " + " | ".join(f"{n} {fmt(v * 1e3 / bw, 0, False)}" for n, v in peaks if v))
    c, f, pub = fnum(r["fp32_cores"]), fnum(r["boost_mhz"]), fnum(r["fp32_tflops_published"])
    mhz = a.mhz or f
    if c and mhz:
        fp = c * 2 * mhz / 1e6
        print(f"  FP32 peak ~ {fmt(fp, 1)} TFLOPS at {mhz:.0f} MHz {'(--mhz)' if a.mhz else 'boost'}" + (f"; FP32 ridge ~ {fmt(fp * 1e3 / bw, 0, False)} FLOP/B" if bw else ""))
    elif pub:
        print(f"  FP32 peak ~ {fmt(pub, 0)} TFLOPS (NVIDIA-published; boost clock not tabulated)" + (f"; FP32 ridge ~ {fmt(pub * 1e3 / bw, 0, False)} FLOP/B" if bw else ""))
        if a.mhz:
            print("  [note] --mhz not applied: this row has no FP32 core count / boost clock in the table")
    elif a.mhz:
        print("  [note] --mhz not applied: no FP32 core count in the table for this part")
    if a.model_gb:
        line = decode_line(bw, rec["mem"], a.model_gb, BAND_GPU)
        if line:
            print(line)
    if not a.compact:
        print(f"  basis: {r['basis']} | notes: {r['notes']}")


def split_blocks(out: str):
    """Parse gpu_info.py / cpu_info.py output into ({row name: [lines]}, footer text)."""
    blocks: dict = {}
    cur, footer = None, []
    for line in out.splitlines():
        m = re.match(r"^== (.+?)\s{2}\(", line)
        if m:
            cur = m.group(1)
            blocks[cur] = [line]
        elif cur is not None and line.startswith("  "):
            blocks[cur].append(line)
        elif line.strip() == "":
            cur = None
        elif line.startswith("basis:"):
            footer.append(line)
    return blocks, "\n".join(footer)


def platform_rows(pid: str, recs: list, a):
    """Run the platform's own info tool for exactly these rows; print its block for each (plus our decode-ceiling line on GPU rows)."""
    args = [r["name"] for r in recs]
    if a.compact:
        args.append("--compact")
    if pid == "small-nvidia" and a.mhz:
        args += ["--mhz", str(a.mhz)]
    if pid == "cpu":
        if a.ghz:
            args += ["--ghz", str(a.ghz)]
        if a.model_gb:
            args += ["--model-gb", str(a.model_gb)]
    rc, out, err = run_platform(pid, PLATS[pid]["info"], args)
    if a.compact:
        got = {}
        for r in recs:
            for line in out.splitlines():
                if re.match(re.escape(r["name"]) + r"\s{2,}", line) or (len(r["name"]) >= 36 and line.startswith(r["name"] + " ")):
                    got[r["name"]] = [line]
                    break
        footer = ""
    else:
        got, footer = split_blocks(out)
    for r in recs:
        lines = got.get(r["name"])
        if lines is None:
            print(f"(no output from {PLATS[pid]['info']} for '{r['name']}'" + (f": {err.strip().splitlines()[-1]}" if rc and err.strip() else ")"))
            continue
        print("\n".join(lines))
        if pid == "small-nvidia" and a.model_gb:
            line = decode_line(r["bw"], r["mem"], a.model_gb, BAND_GPU)
            if line:
                print(line)
    if footer and not a.compact:
        print("\n" + footer)


NOT_TABULATED = " - H800 and H20 are Hopper parts (platform hopper-blackwell) but have no row in data/dc-gpu-specs.csv: no NVIDIA-published figures were collected for them"


def cmd_info(a):
    names = [n for n in a.names if n.strip()]
    if not names:
        sys.exit("kw.py info: give at least one device name, e.g.  kw.py info 4090 h100 'epyc 9654'")
    rows = all_spec_rows()
    picked, seen, missed = [], set(), []
    for q in names:
        ms, note = find_rows(q, rows)
        if not ms:
            missed.append(q)
            continue
        if note:
            print(f"({q!r}: {note})")
        if len(ms) > 1:
            rest = [r["name"] for _, r in ms[a.per_name:]]
            print(f"({q!r} matches {len(ms)} rows" + (f"; not shown: {', '.join(rest[:6])}{' ...' if len(rest) > 6 else ''}; add words or use --per-name" if rest else ": all shown") + ")")
        for _, r in ms[: a.per_name]:
            if (r["platform"], r["name"]) not in seen:
                seen.add((r["platform"], r["name"]))
                picked.append(r)
    for q in missed:
        near = closest_rows(q, rows)
        print(f"(no match for {q!r} in any spec table)" + (NOT_TABULATED if set(words(q)) & {"h800", "h20"} else "")
              + (f" - same series in the tables: {', '.join(near)}" if near else ""))
    if not picked:
        sys.exit("kw.py info: no matching device (try fewer words: '4090', 'h100', 'epyc 9654', 'm4 pro', 'graviton3'; kw.py info --help)")
    for pid in ("small-nvidia", "cpu", "hopper-blackwell"):
        recs = [r for r in picked if r["platform"] == pid]
        if not recs:
            continue
        header(pid + (" (data/dc-gpu-specs.csv)" if pid == "hopper-blackwell" else ""))
        if pid == "hopper-blackwell":
            for r in recs:
                dc_info(r, a)
            print("\nbasis: tensor peaks are NVIDIA's published sparse figures divided by 2 (dense); empty cells are values NVIDIA does not publish. Sources: data/dc-gpu-specs-sources.md")
        else:
            platform_rows(pid, recs, a)
    kinds = {r["platform"] for r in picked}
    if a.mhz and not kinds & set(GPU_PIDS):
        print("[note] --mhz is a GPU clock; no GPU row matched", file=sys.stderr)
    if a.ghz and "cpu" not in kinds:
        print("[note] --ghz is a CPU clock; no CPU row matched", file=sys.stderr)


def cmd_compare(a):
    rows = all_spec_rows()
    picked, seen = [], set()
    for q in a.names:
        if not q.strip():
            sys.exit("kw.py compare: empty device name")
        ms, note = find_rows(q, rows)
        if not ms:
            near = closest_rows(q, rows)
            print(f"(no match for {q!r})" + (f" - same series in the tables: {', '.join(near)}" if near else ""))
            continue
        if note:
            print(f"({q!r}: {note})")
        if len(ms) > 1:
            rest = [r["name"] for _, r in ms[a.per_name:]]
            print(f"({q!r} matches {len(ms)} rows; showing {', '.join(r['name'] for _, r in ms[:a.per_name])}" + (f"; also: {', '.join(rest[:5])}{' ...' if len(rest) > 5 else ''}" if rest else "") + "; add words or --per-name to change)")
        for _, r in ms[: a.per_name]:
            if (r["platform"], r["name"]) not in seen:
                seen.add((r["platform"], r["name"]))
                picked.append(r)
    if not picked:
        sys.exit("kw.py compare: nothing matched")
    cols = ["target", "platform", "mem GB", "BW GB/s", "FP32 TFLOPS", "FP32 ridge", "tensor FP16 dense", "tensor ridge"]
    if a.model_gb:
        cols.append(f"decode tok/s ({a.model_gb:g} GB)")
    table, star = [], False
    for r in picked:
        bw = r["bw"]
        fl = r["fp32_flag"]
        star = star or bool(fl)
        line = [r["name"], SHORT[r["platform"]], fmt(r["mem"], 0, False) if r["mem"] else "-", fmt(bw, 0), (fmt(r["fp32"], 1 if not fl else 0) + fl) if r["fp32"] else "-",
                (fmt(r["fp32"] * 1e3 / bw, 0, False) if r["fp32"] and bw else "-"),
                (fmt(r["tensor"], 0) if r["tensor"] else "n/a"),
                (fmt(r["tensor"] * 1e3 / bw, 0, False) if r["tensor"] and bw else "-")]
        if a.model_gb:
            line.append("n/a (does not fit)" if r["mem"] and a.model_gb > r["mem"] else (fmt(bw / a.model_gb, 0, False) if bw else "-"))
        table.append(line)
    w = [max(len(str(x[i])) for x in [cols] + table) for i in range(len(cols))]
    print(" | ".join(c.ljust(w[i]) for i, c in enumerate(cols)))
    print("-+-".join("-" * x for x in w))
    for line in table:
        print(" | ".join(str(c).ljust(w[i]) for i, c in enumerate(line)))
    print("\nFP32 TFLOPS = cores x 2 x boost clock (GPUs) or P-cores x FLOP/cycle x boost GHz (CPUs); ridge = peak / memory bandwidth in FLOP/B."
          + ("\n* NVIDIA-published FP32 figure (boost clock not tabulated)." if star else "")
          + "\nTensor columns exist only where a dense tensor-core peak is tabulated (datacenter Hopper/Blackwell); AMX, SME and the small-GPU tensor cores are not tabulated: measure a large GEMM."
          + ("\nDecode ceiling = bandwidth / weight bytes (batch 1, ignores KV cache and overheads); real systems reach roughly 50-80% (GPUs) and 60-80% (CPUs). Capacity is a separate gate: 'n/a (does not fit)' means the weights exceed device memory." if a.model_gb else ""))


# --------------------------------------------------------------------------- detect
OUT_OF_SCOPE_CC = {"5": "Maxwell (CUDA 13 dropped offline compilation for it; not covered)", "6.2": "Jetson TX2 / Parker (not covered)",
                   "7.2": "Jetson Xavier (not covered)", "8.7": "Jetson Orin (not covered)"}


def classify_gpu(name: str, cc: str | None):
    """Map an nvidia-smi name / compute capability to a platform and an sm id. A known compute capability that no platform covers gives (None, sm)."""
    sm = None
    if cc:
        m = re.match(r"(\d+)\.(\d+)", cc.strip())
        if m:
            sm = f"sm{m.group(1)}{m.group(2)}"
    if sm:
        return SM_PLATFORM.get(int(sm[2:])), sm
    r = route(name)
    return (r.selected[0] if r.mode == "strong" else None), sm


def clean_cpu_name(s: str) -> str:
    """'11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz' -> 'Core i7-11800H'; 'AMD Ryzen 9 7950X 16-Core Processor' -> 'Ryzen 9 7950X'."""
    s = re.sub(r"\((?:R|TM|tm|r)\)", "", s)
    s = re.sub(r"@.*$", "", s)
    s = re.sub(r"\b\d+(?:st|nd|rd|th) Gen\b", "", s)
    s = re.sub(r"\b\d+-Core Processor\b|\bProcessor\b|\bCPU\b|\bwith Radeon.*$|\bw/ .*$", "", s)
    return re.sub(r"\s+", " ", s.replace("Intel", "").replace("AMD", "")).strip()


def spec_rows_for_gpu(name: str):
    ms, note = find_rows(re.sub(r"\bGPU\b|\bGeneration\b", " ", name), [r for r in all_spec_rows() if r["platform"] != "cpu"])
    return ms, note


def cmd_detect(a):
    print("== NVIDIA GPUs ==")
    smi = shutil.which("nvidia-smi")
    if smi:
        out, problem = "", None
        try:
            r = subprocess.run([smi, "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=30)
            out = r.stdout
            if r.returncode != 0:
                problem = (r.stderr.strip() or r.stdout.strip() or f"exit code {r.returncode}").splitlines()[0]
                out = ""
        except subprocess.TimeoutExpired:
            problem = "nvidia-smi did not answer within 30 s (hung driver?)"
        except OSError as e:
            problem = f"nvidia-smi could not be run: {e}"
        if problem:
            print(f"  nvidia-smi failed: {problem}")
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            name = parts[0]
            cc = parts[1] if len(parts) > 1 and re.match(r"\d+\.\d+", parts[1]) else None
            pid, sm = classify_gpu(name, cc)
            print(f"  {name} | compute capability {cc or 'unknown'}{f' ({sm})' if sm else ''} | memory {parts[2] if len(parts) > 2 else '?'} | driver {parts[3] if len(parts) > 3 else '?'}")
            if pid:
                print(f"    -> platform: {pid}")
                ms, note = spec_rows_for_gpu(name)
                if ms:
                    best = ms[0][1]
                    print(f"    -> spec row: {best['name']}" + (f"  ({note})" if note else "") + (f"  [+{len(ms) - 1} similar rows]" if len(ms) > 1 else ""))
                    print(f"    -> next: kw.py info '{best['name']}' ; kw.py query '<topic>' --platform {SHORT[pid]}")
                else:
                    print(f"    -> next: kw.py query '<topic>' --platform {SHORT[pid]}   (no spec row for this exact name; try kw.py info '<model number>')")
            else:
                cckey = (cc or "").strip()
                why = OUT_OF_SCOPE_CC.get(cckey) or OUT_OF_SCOPE_CC.get(cckey.split(".")[0]) if cckey else None
                print(f"    -> platform: none - " + (why or "compute capability not covered by any platform (covered: 6.0 6.1 7.0 7.5 8.0 8.6 8.9 9.0 10.0 10.3 12.0 12.1); try kw.py where '<name>'"))
            if re.search(r"GH200|GB200|GB300|GB10\b", name.upper()):
                print("    -> Grace superchip: the Arm CPU half is covered by platform cpu (see CPU below and: kw.py get bridge-grace-gpu-superchips)")
        if not out.strip() and not problem:
            print("  nvidia-smi returned no devices")
    else:
        print("  nvidia-smi not found: no NVIDIA driver on this machine (or run this on the GPU host)")
    print("\n== CPU ==")
    rc, out, err = run_platform("cpu", PLATS["cpu"]["detect"], [])
    print((out.rstrip() or err.rstrip()).replace("python3 scripts/cpu_info.py", "python3 scripts/kw.py info"))
    m = re.search(r"^CPU\s*:\s*(.+)$", out, re.M)
    if m:
        cpu_rows = [r for r in all_spec_rows() if r["platform"] == "cpu"]
        name = clean_cpu_name(m.group(1))
        ms, note = find_rows(name, cpu_rows)
        if ms and ms[0][0] == (0, 0):                              # only an exact name counts: "Xeon" alone must not pick some Xeon row
            print(f"spec row     : {ms[0][1]['name']}   ->  kw.py info '{ms[0][1]['name']}'")
        else:
            near = closest_rows(name, cpu_rows)
            print(f"spec row     : none for '{name}' (the table has {len(cpu_rows)} CPUs)" + (f"; rows with the same words: {', '.join(near)}" if near else "")
                  + "; the ISA tier above is what the wiki needs")


# --------------------------------------------------------------------------- platforms / index / validate / selftest
def cmd_platforms(a):
    idx = load_index()["pages"]
    for pid in PIDS:
        n = sum(1 for p in idx if p["platform"] == pid)
        print(f"{pid:<17} {'(' + SHORT[pid] + ')':<9} {n:>3} wiki pages  {PLATS[pid]['label']}\n{'':<27} evidence: {PLATS[pid]['evidence']}")
    n = sum(1 for p in idx if p["platform"] == "bridge")
    print(f"{'bridge':<17} {'(bridge)':<9} {n:>3} pages       {REG['bridge']['label']}")


def cmd_index(a):
    idx = build_index()
    (ROOT / "data" / "page-index.json").write_text(json.dumps(idx, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    out = ["# All wiki pages by platform", "", "Auto-generated by `python3 scripts/kw.py index` — do not edit. Fetch a page with `python3 scripts/kw.py get <id>`.", ""]
    for pid in PIDS + ["bridge"]:
        pg = [p for p in idx["pages"] if p["platform"] == pid]
        label = PLATS[pid]["label"] if pid in PLATS else REG["bridge"]["label"]
        out += [f"## {pid} — {label} ({len(pg)} pages)", "", "| id | type | title | architecture | confidence |", "|---|---|---|---|---|"]
        for p in sorted(pg, key=lambda x: (x["type"], x["id"])):
            out.append(f"| `{p['id']}` | {p['type']} | {p['title'].replace('|', '/')} | {', '.join(p['arch'])} | {p['confidence']} |")
        out.append("")
    (ROOT / "queries" / "all-pages.md").write_text("\n".join(out), encoding="utf-8")
    tm = ["# Which platform answers which hardware or topic", "", "Auto-generated from `data/routing-terms.txt`, the alias files and the spec tables. `python3 scripts/kw.py where \"<text>\"` shows the decision for any query.", ""]
    for pid in PIDS:
        for strength in ("strong", "family"):
            t = sorted({raw for p, s, tw, raw in load_terms() if p == pid and s == strength})
            if t:
                tm += [f"## {pid} — {strength} terms ({len(t)})", "", ", ".join(f"`{x}`" for x in t), ""]
    (ROOT / "queries" / "target-map.md").write_text("\n".join(tm), encoding="utf-8")
    print(f"indexed {len(idx['pages'])} pages -> data/page-index.json, queries/all-pages.md, queries/target-map.md")


LINK_RX = re.compile(r"\[\[([^\]\n]+)\]\]")


MAX_FOLDER_DEPTH = 9                                    # folders including the root folder; the upload limit is 10 and counts the file name
WIN_PATH_BUDGET = 215                                   # leaves ~44 characters for the install prefix under the 260-character limit


def cmd_validate(a):
    errors, warns = [], []
    # 1. registry
    for pid, p in PLATS.items():
        d = pdir(pid)
        if not d.is_dir():
            errors.append(f"{pid}: directory {p['dir']} missing")
            continue
        for k in ("query", "get", "grep", "validate"):
            if not (d / "scripts" / p[k]).exists():
                errors.append(f"{pid}: script {p[k]} missing")
        if (d / "SKILL.md").exists():
            errors.append(f"{pid}: nested SKILL.md present (it would register as a separate skill; rename it to PLATFORM.md)")
    if not (ROOT / "SKILL.md").exists():
        errors.append("root SKILL.md missing")
    # 2. platform validators
    if not a.quick:
        for pid in PIDS:
            rc, out, err = run_platform(pid, PLATS[pid]["validate"], [], timeout=600)
            tail = (out.strip().splitlines() or [err.strip()[-120:]])[-1]
            print(f"[{pid}] validate.py rc={rc}: {tail}")
            if rc != 0:
                errors.append(f"{pid}: platform validator failed")
    # 2b. Windows installs: classic MAX_PATH is 260 characters including the install prefix (C:\Users\<name>\.claude\skills\ is already ~30)
    longest = max(((len(str(f.relative_to(ROOT))) + len("UniversalKernelWiki") + 1, f) for f in ROOT.rglob("*") if f.is_file() and "__pycache__" not in f.parts), default=(0, None), key=lambda t: t[0])
    if longest[0] > WIN_PATH_BUDGET:
        errors.append(f"path too long for Windows installs ({longest[0]} > {WIN_PATH_BUDGET} chars): {longest[1].relative_to(ROOT).as_posix()} - shorten the local name and keep the original in upstream_path")
    # 2c. claude.ai rejects skill zips whose paths are more than 10 folders deep (the file name counts): keep every path at 9 folders including the root folder
    deepest = max(((len(f.relative_to(ROOT).parts), f) for f in ROOT.rglob("*") if f.is_file() and "__pycache__" not in f.parts), default=(0, None), key=lambda t: t[0])
    if deepest[0] > MAX_FOLDER_DEPTH:
        errors.append(f"path too deep for the claude.ai skill upload ({deepest[0]} > {MAX_FOLDER_DEPTH} levels): {deepest[1].relative_to(ROOT).as_posix()} - fold the lower directories into the file name")
    # 3. id uniqueness across platforms + bridge links
    idx = build_index()["pages"]
    seen: dict = {}
    for p in idx:
        if p["id"] in seen:
            errors.append(f"duplicate page id {p['id']} in {seen[p['id']]} and {p['platform']}")
        seen[p["id"]] = p["platform"]
    for pg in bridge_pages():
        fm = pg["fm"]
        for k in ("id", "type", "title", "platforms", "confidence", "evidence_basis"):
            if k not in fm:
                errors.append(f"bridge/{pg['path'].name}: frontmatter field '{k}' missing")
        if fm.get("id") != pg["path"].stem:
            errors.append(f"bridge/{pg['path'].name}: id '{fm.get('id')}' differs from file name")
        for pl in fm.get("platforms", []):
            if pl not in PIDS:
                errors.append(f"{fm.get('id')}: unknown platform '{pl}' in platforms")
        text = pg["path"].read_text(encoding="utf-8")
        refs = LINK_RX.findall(text) + [f"{x}" for x in fm.get("see_also", [])]
        if not re.search(r"```", pg["body"]):
            warns.append(f"{fm.get('id')}: no code block (a command example helps)")
        for ref in refs:
            ref = ref.strip()
            if ":" in ref:
                pl, i = ref.split(":", 1)
                try:
                    pl = resolve_platform(pl)
                except SystemExit:
                    errors.append(f"{fm.get('id')}: link [[{ref}]] has unknown platform")
                    continue
                if i.startswith(SOURCE_PREFIXES) and pl == "hopper-blackwell":
                    continue
                if not any(p["id"] == i and p["platform"] == pl for p in idx):
                    errors.append(f"{fm.get('id')}: link [[{ref}]] does not resolve")
            elif not any(p["id"] == ref and p["platform"] == "bridge" for p in idx):
                errors.append(f"{fm.get('id')}: link [[{ref}]] needs a platform prefix (platform:id) or must be a bridge page id")
    # 3b. links in the root reference documents
    for doc in sorted((ROOT / "references").glob("*.md")):
        for ref in LINK_RX.findall(doc.read_text(encoding="utf-8")):
            ref = ref.strip()
            if ":" not in ref:
                errors.append(f"references/{doc.name}: link [[{ref}]] needs a platform prefix")
                continue
            pl, i = ref.split(":", 1)
            try:
                pl = resolve_platform(pl)
            except SystemExit:
                errors.append(f"references/{doc.name}: link [[{ref}]] has unknown platform")
                continue
            if i.startswith(SOURCE_PREFIXES) and pl == "hopper-blackwell":
                continue
            if not any(p["id"] == i and p["platform"] == pl for p in idx):
                errors.append(f"references/{doc.name}: link [[{ref}]] does not resolve")
    # 4. specs table
    cols = None
    for r in read_csv("data/dc-gpu-specs.csv"):
        cols = cols or list(r.keys())
        for k in ("sms", "fp32_cores", "mem_gb", "bus_bits", "bw_gbs", "l2_mb", "tdp_w", "boost_mhz", "fp32_tflops_published", "tc_fp16_dense_tflops", "tc_fp8_dense_tflops", "tc_fp4_dense_tflops"):
            if r[k] and fnum(r[k]) is None:
                errors.append(f"dc-gpu-specs.csv: {r['name']}: '{k}' is not numeric ({r[k]!r})")
        if None in r.values() or None in r:
            errors.append(f"dc-gpu-specs.csv: {r['name']}: wrong column count")
    # 5. index freshness
    f = ROOT / "data" / "page-index.json"
    stale = True
    if f.exists():
        saved = json.loads(f.read_text(encoding="utf-8"))
        stale = saved.get("pages") != idx
    if stale:
        warns.append("data/page-index.json is stale: run `python3 scripts/kw.py index`")
    for w in warns:
        print("WARN", w)
    for e in errors:
        print("ERROR", e)
    n_b = sum(1 for p in idx if p["platform"] == "bridge")
    print(f"{len(idx)} pages ({n_b} bridge), {len(errors)} errors, {len(warns)} warnings")
    sys.exit(1 if errors else 0)


ROUTE_CASES = [
    ("h100 wgmma pipeline", {"hopper-blackwell"}), ("B200 tcgen05 TMEM", {"hopper-blackwell"}), ("sm_90a", {"hopper-blackwell"}),
    ("sm100 cluster launch control", {"hopper-blackwell"}), ("GB200 NVL72", {"hopper-blackwell"}), ("H20", {"hopper-blackwell"}),
    ("hopper", {"hopper-blackwell"}), ("DeepGEMM FP8", {"hopper-blackwell"}), ("оптимизация ядра для H100", {"hopper-blackwell"}),
    ("RTX 3080 Laptop cp.async", {"small-nvidia"}), ("V100 T4 tensor core", {"small-nvidia"}), ("A100", {"small-nvidia"}),
    ("RTX 5090", {"small-nvidia"}), ("sm_86", {"small-nvidia"}), ("sm_120", {"small-nvidia"}), ("T4", {"small-nvidia"}), ("L4", {"small-nvidia"}),
    ("nvidia L40S", {"small-nvidia"}), ("turing", {"small-nvidia"}), ("volta", {"small-nvidia"}), ("rtx3080", {"small-nvidia"}),
    ("GTX 1080 Ti dp4a", {"small-nvidia"}), ("RTX 4090 vs H100 roofline", {"small-nvidia", "hopper-blackwell"}),
    ("blackwell kernel", {"hopper-blackwell", "small-nvidia"}),
    ("AVX-512 gemm on Zen 4", {"cpu"}), ("Apple M4 SME", {"cpu"}), ("graviton3 sve", {"cpu"}), ("Raspberry Pi 5 NEON", {"cpu"}),
    ("Xeon 6980P AMX", {"cpu"}), ("Ryzen 9 7950X", {"cpu"}), ("openmp numa scaling", {"cpu"}), ("x86-64-v3", {"cpu"}), ("snapdragon x2 elite sve", {"cpu"}),
    ("H100 and EPYC 9654 decode", {"hopper-blackwell", "cpu"}), ("port cuda kernel to avx2", {"cpu"}),
    ("cuda occupancy", {"hopper-blackwell", "small-nvidia"}),
    ("оптимизация softmax на видеокарте", {"hopper-blackwell", "small-nvidia"}), ("умножение матриц на процессоре", {"cpu"}),
    ("AVX-512 missing on my 13th-gen Core", {"cpu"}), ("nvfp4 blackwell", {"hopper-blackwell", "small-nvidia"}), ("GH200", {"hopper-blackwell"}),
    ("RTX PRO 6000 Blackwell", {"small-nvidia"}), ("B200 vs MI300", {"hopper-blackwell"}), ("Jetson Orin", {"hopper-blackwell", "small-nvidia", "cpu"}),
    ("optimize softmax", {"hopper-blackwell", "small-nvidia", "cpu"}), ("LLM decode throughput", {"hopper-blackwell", "small-nvidia", "cpu"}),
    ("Ampere Altra Neoverse N1 NEON", {"cpu"}), ("how many cycles is an L4 cache hit", {"hopper-blackwell", "small-nvidia", "cpu"}),
    ("softmax over 4080 elements", {"hopper-blackwell", "small-nvidia", "cpu"}), ("RTX 4080 gemm", {"small-nvidia"}),
    ("p4d instance gemm", {"small-nvidia"}), ("g5 instance tuning", {"small-nvidia"}), ("p5 H100 cluster", {"hopper-blackwell"}), ("c7g sve", {"cpu"}),
    ("sm_103a", {"hopper-blackwell"}), ("sm_121a", {"small-nvidia"}), ("compute capability 8.9", {"small-nvidia"}), ("cc 9.0", {"hopper-blackwell"}),
    ("M4 Pro SME", {"cpu"}), ("Mac mini M4 memory bandwidth", {"cpu"}), ("GH200 CPU side", {"hopper-blackwell", "cpu"}),
    ("Эпик 9654 против H100", {"hopper-blackwell", "cpu"}), ("PTX mma.sync on ARM CPU", {"small-nvidia", "cpu"}), ("Strix Halo", {"cpu"}),
    ("Core i5-1135G7", {"cpu"}), ("процесс компиляции", {"hopper-blackwell", "small-nvidia", "cpu"}), ("Graviton3 vs Altra", {"cpu"}),
]


def cmd_selftest(a):
    fails, n = [], 0

    def check(ok, label):
        nonlocal n
        n += 1
        if not ok:
            fails.append(label)
            print("FAIL", label)

    for text, want in ROUTE_CASES:
        got = set(route(text).selected)
        check(got == want, f"route({text!r}) -> {sorted(got)}, expected {sorted(want)}")
    check(any("Grace" in x for x in route("gh200").notes), "GH200 note about Grace CPU")
    check(classify_gpu("NVIDIA H100 80GB HBM3", "9.0")[0] == "hopper-blackwell", "classify H100")
    check(classify_gpu("NVIDIA B200", "10.0")[0] == "hopper-blackwell", "classify B200")
    check(classify_gpu("NVIDIA GeForce RTX 3080 Laptop GPU", "8.6")[0] == "small-nvidia", "classify 3080 laptop")
    check(classify_gpu("NVIDIA GeForce RTX 5090", "12.0")[0] == "small-nvidia", "classify 5090")
    check(classify_gpu("Tesla T4", "7.5")[0] == "small-nvidia", "classify T4")
    # functional: each platform answers a query and returns a page
    probes = [("hopper-blackwell", "tma", "hw-tma"), ("small-nvidia", "cp.async", "hw-t4-sm75"), ("cpu", "avx2", "hw-isa-comparison")]
    for pid, kw, page in probes:
        rc, out, _ = run_platform(pid, PLATS[pid]["query"], [kw, "--limit", "3", "--compact"])
        check(rc == 0 and out.strip() != "", f"{pid}: query '{kw}' returned nothing")
        plat, ident = find_page(page)
        check(plat == pid, f"find_page({page}) -> {plat}, expected {pid}")
        rc, out, _ = run_platform(pid, PLATS[pid]["get"], [ident, "--frontmatter-only"])
        check(rc == 0 and page in out, f"{pid}: get {page}")
    check(find_page("bridge-which-platform")[0] == "bridge", "find_page(bridge-which-platform)")
    check(find_page("pr-cutlass-2472")[0] == "hopper-blackwell", "find_page(pr-cutlass-2472)")
    check(find_page("cpu:hw-isa-comparison")[0] == "cpu", "find_page(cpu:hw-isa-comparison)")
    # specs cross-check against the platform tools
    rows = {r["name"]: r for r in all_spec_rows()}
    r = rows.get("RTX 4090")
    check(r is not None and abs(r["fp32"] - 82.6) < 0.1, "RTX 4090 FP32 peak 82.6 TFLOPS")
    _, out, _ = run_platform("small-nvidia", "gpu_info.py", ["4090", "--compact"])
    check("82.6 TFLOPS" in out, "gpu_info agrees on RTX 4090 FP32 peak")
    r = rows.get("Ryzen 9 7950X")
    check(r is not None and abs(r["fp32"] - 2.918) < 0.01, "Ryzen 9 7950X FP32 peak 2.92 TFLOPS")
    _, out, _ = run_platform("cpu", "cpu_info.py", ["Ryzen 9 7950X"])
    check(re.search(r"~ 2\.9[12] TFLOPS at boost", out) is not None, "cpu_info agrees on 7950X boost peak")
    h = rows.get("H100 SXM5 80GB")
    check(h is not None and abs(h["tensor"] * 1e3 / h["bw"] - 295.4) < 0.5, "H100 SXM5 tensor ridge ~295 FLOP/B")
    # out-of-scope notes, CLI behaviour that earlier reviews caught
    check(any("Out of scope" in x for x in route("B200 vs MI300").notes), "out-of-scope note for MI300")
    check(fmt(989.5, 0, False) == "990" and fmt(756.5, 0, False) == "757" and fmt(312.5, 0, False) == "313", "half-up rounding")
    check(find_page("../../../../etc/passwd")[0] is None and find_page("hb:../../etc/passwd")[0] is None and find_page("/etc/passwd")[0] is None, "get cannot leave the skill tree")
    check(find_page("platforms/hopper-blackwell/wiki/hardware")[0] is None, "a directory is not a page")
    check(find_page("cpu:README.md")[0] == "cpu" and find_page("bridge:bridge-which-platform")[0] == "bridge", "prefixed lookups")
    check(find_page(str(ROOT / "bridge" / "bridge-which-platform.md"))[0] == "bridge", "absolute path to a bridge page")
    check(resolve_arch("m4").get("cpu") == "arm-sme" and resolve_arch("a10g").get("small-nvidia") == "sm86" and resolve_arch("Apple M4 Pro").get("cpu") == "arm-sme", "arch alias resolution")
    check(resolve_arch("H100").get("hopper-blackwell") and not resolve_arch("bogusarch"), "arch resolution: hb product names, unknown values")
    check(kw_tokens("how do I write a fast softmax kernel for the H100?") == ["fast", "softmax", "H100"], "keyword extraction")
    check(kw_tokens("-O3 vectorization") == ["-O3", "vectorization"], "flag-like keywords survive")
    ranked = lambda q: [r["name"] for _, r in find_rows(q, rows_list)[0]]
    rows_list = all_spec_rows()
    check(ranked("RTX 4070")[0] == "RTX 4070" and ranked("rtx 4090")[0] == "RTX 4090" and ranked("GTX 1660")[0] == "GTX 1660", "exact name ranks first")
    check(find_rows("NVIDIA GeForce RTX 4090", rows_list)[0] and find_rows("AMD EPYC 9654", rows_list)[0] and find_rows("Intel Xeon Platinum 8480+", rows_list)[0], "vendor-prefixed names match")
    check(not find_rows("bogus", rows_list)[0] and not find_rows("m2", [r for r in rows_list if "SXM2" in r["name"]])[0], "no substring matches")
    ms, note = find_rows("A100 80GB", rows_list)
    check(ms and note and "80gb" in note, "A100 80GB falls back to the A100 row and says why")
    check(decode_line(1008, 24, 40, BAND_GPU).endswith("of memory") and "tokens/s" in decode_line(1008, 24, 4.5, BAND_GPU), "decode ceiling respects capacity")
    check(classify_gpu("NVIDIA GeForce GTX 980", "5.2") == (None, "sm52") and classify_gpu("Orin", "8.7") == (None, "sm87"), "out-of-scope compute capabilities")
    rc, out, err = run_platform("small-nvidia", "query.py", ["--limit", "2", "--compact", "--", "-O3", "register"])
    check("unrecognized" not in err, "platform query scripts accept -- before keywords")
    check(route("i7-11800H").selected == ["cpu"] and route("11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz").selected == ["cpu"], "bare Intel Core model number routes to cpu")
    check(clean_cpu_name("11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz") == "Core i7-11800H" and clean_cpu_name("AMD Ryzen 9 7950X 16-Core Processor") == "Ryzen 9 7950X", "CPU name cleaning")
    check(find_rows(clean_cpu_name("AMD Ryzen 9 7950X 16-Core Processor"), [r for r in rows_list if r["platform"] == "cpu"])[0][0][1]["name"] == "Ryzen 9 7950X", "detected CPU name finds its row")
    check("Core i7-13700H" in closest_rows("Core i7-11700K", [r for r in rows_list if r["platform"] == "cpu"]) and not closest_rows("bogus", rows_list), "closest rows for a miss")
    check(find_page("references\\primer.md") == find_page("references/primer.md") and find_page("references/primer.md")[0] == "root" and find_page("bridge\\bridge-which-platform.md")[0] == "bridge", "backslash paths resolve like slash paths")
    check(max(len(f.relative_to(ROOT).parts) for f in ROOT.rglob("*") if f.is_file() and "__pycache__" not in f.parts) <= MAX_FOLDER_DEPTH, "no path deeper than the claude.ai upload limit")
    print(f"selftest: {n - len(fails)}/{n} passed")
    sys.exit(1 if fails else 0)


# --------------------------------------------------------------------------- main
def _num(kind, positive=True):
    def conv(s):
        try:
            v = kind(s)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{s!r} is not a number")
        if (isinstance(v, float) and not math.isfinite(v)) or (v <= 0 if positive else v < 0):
            raise argparse.ArgumentTypeError(f"{s!r} must be {'a positive' if positive else 'a non-negative'} {'integer' if kind is int else 'finite number'}")
        return v
    return conv


pos_int, nonneg_int, pos_float = _num(int), _num(int, False), _num(float)


def cmd_preflight(a):
    """Run the read-only training-code audit without importing project code."""
    args = [sys.executable, "-I", "-B", str(ROOT / "scripts" / "training_preflight.py"), a.project]
    for path in a.entry:
        args.extend(["--entry", path])
    for path in a.config:
        args.extend(["--config", path])
    if a.json:
        args.append("--json")
    raise SystemExit(subprocess.call(args))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Text that starts with '-' (compiler flags such as -O3): put the options first, then --, then the text:  kw.py query --platform cpu -- -O3 vectorization")
    sub = ap.add_subparsers(dest="cmd", required=True)
    plat_help = "auto (default: router decides) | all | hb | small | cpu | bridge (long names and aliases also work)"

    s = sub.add_parser("where", help="which platform(s) answer this text")
    s.add_argument("text", nargs="+")
    s.set_defaults(fn=cmd_where)

    s = sub.add_parser("query", help="search the wikis")
    s.add_argument("text", nargs="*", help="1-3 distinctive English keywords (a whole question also works)")
    s.add_argument("--platform", default="auto", help=plat_help)
    s.add_argument("--arch", help="GPU / CPU model or architecture: sm89, 4090, H100, b200, zen4, m4, graviton3 ...")
    s.add_argument("--tag")
    s.add_argument("--type", help="hardware | technique | pattern | troubleshooting (small, cpu); hb also: kernel, language, migration, pr, blog, doc, contest")
    s.add_argument("--limit", type=pos_int)
    s.add_argument("--compact", action="store_true")
    s.add_argument("--strict", action="store_true", help="small / cpu: require every keyword (no fallback to partial matches)")
    s.set_defaults(fn=cmd_query)

    s = sub.add_parser("get", help="print a page by id, platform:id or path inside the skill")
    s.add_argument("page")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--frontmatter-only", action="store_true")
    g.add_argument("--body-only", action="store_true", help="page text without the frontmatter")
    s.add_argument("--follow", action="store_true", help="also show linked / cited pages (hb: sources; small, cpu: linked pages; not for bridge)")
    s.add_argument("--include-code", action="store_true", help="hopper-blackwell only: print the verbatim code bundle")
    s.set_defaults(fn=cmd_get)

    s = sub.add_parser("grep", help="regex search in page bodies")
    s.add_argument("pattern")
    s.add_argument("--platform", default="auto", help=plat_help)
    s.add_argument("-i", "--ignore-case", action="store_true", help="(hopper-blackwell always ignores case)")
    s.add_argument("--context", type=nonneg_int, default=1)
    s.add_argument("--max-lines", type=pos_int, default=60)
    s.set_defaults(fn=cmd_grep)

    s = sub.add_parser("info", help="spec lookup in all three tables")
    s.add_argument("names", nargs="*")
    s.add_argument("--compact", action="store_true")
    s.add_argument("--mhz", type=pos_float, help="GPU clock for the FP32 estimate (small-nvidia rows, and datacenter rows that tabulate FP32 cores)")
    s.add_argument("--ghz", type=pos_float, help="CPU clock for the FP32 estimate")
    s.add_argument("--model-gb", type=pos_float, help="weight bytes in GB: print a decode-ceiling line per device")
    s.add_argument("--per-name", type=pos_int, default=3, help="rows shown per name (default 3)")
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("compare", help="side-by-side peaks, bandwidth and ridge points")
    s.add_argument("names", nargs="+")
    s.add_argument("--model-gb", type=pos_float)
    s.add_argument("--per-name", type=pos_int, default=1, help="rows per name (default 1: the best match; the others are listed)")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("preflight", help="read-only static audit of GPU training code and config")
    s.add_argument("project", help="project root; no project code is executed")
    s.add_argument("--entry", action="append", default=[], help="relative Python entry point; repeatable")
    s.add_argument("--config", action="append", default=[], help="relative config path; repeatable")
    s.add_argument("--json", action="store_true", help="machine-readable audit")
    s.set_defaults(fn=cmd_preflight)

    for name, fn, h in (("detect", cmd_detect, "this machine: GPUs and CPU"), ("platforms", cmd_platforms, "list platforms"),
                        ("index", cmd_index, "regenerate data/page-index.json, queries/all-pages.md, queries/target-map.md (overwrites them)"),
                        ("selftest", cmd_selftest, "routing and smoke tests")):
        s = sub.add_parser(name, help=h)
        s.set_defaults(fn=fn)
    s = sub.add_parser("validate", help="validate every platform plus bridge pages")
    s.add_argument("--quick", action="store_true", help="skip the (slow) platform validators")
    s.set_defaults(fn=cmd_validate)

    a = ap.parse_args()
    try:
        a.fn(a)
        sys.stdout.flush()
    except BrokenPipeError:                                   # `kw.py ... | head`
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except OSError:
            pass
        sys.exit(0)
    except (OSError, ValueError, KeyError) as e:
        if os.environ.get("KW_DEBUG"):
            raise
        sys.exit(f"kw.py: {type(e).__name__}: {e}  (a data file may be missing or damaged; run: kw.py validate --quick; KW_DEBUG=1 shows the traceback)")


if __name__ == "__main__":
    main()
