#!/usr/bin/env python3
"""Unified search over wiki pages: keywords + filters, alias-aware.

Examples:
  python3 scripts/query.py "microkernel" --arch zen4
  python3 scripts/query.py --tag vnni --type technique
  python3 scripts/query.py --arch "m2" --type hardware --compact   # alias m2 -> arm-neon
"""
import argparse
import re

from _wiki import canon, load_aliases, load_pages


def arch_match(term, archs, aliases):
    """True if `term` (tier id, alias, or bare isa word like avx2/amx/neon) names one of `archs`."""
    c = canon(term, aliases)
    return c in archs or f"x86-{c}" in archs or f"arm-{c}" in archs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keywords", nargs="*")
    ap.add_argument("--tag")
    ap.add_argument("--type", help="hardware | technique | pattern | troubleshooting")
    ap.add_argument("--arch", help="x86-avx2 x86-avx512 x86-amx arm-neon arm-sve arm-sme (aliases: zen4, 7950x, 14900k, m2, m4, graviton3, sapphire rapids ...)")
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--compact", action="store_true")
    a = ap.parse_args()

    aliases = load_aliases()
    pages = load_pages()
    words = [canon(w, aliases) for w in a.keywords]
    raw_words = [w.lower() for w in a.keywords]
    scored = []
    for p in pages:
        m = p["meta"]
        if a.type and m.get("type") != a.type:
            continue
        if a.tag and canon(a.tag, aliases) not in [canon(t, aliases) for t in m.get("tags", [])]:
            continue
        archs = [canon(x, aliases) for x in m.get("architecture", [])]
        if a.arch and "all" not in archs and not arch_match(a.arch, archs, aliases):
            continue
        score = 0
        hay_title = (m.get("title", "") + " " + m.get("id", "")).lower()
        hay_tags = " ".join(m.get("tags", [])).lower()
        body = p["body"].lower()
        ok = True
        for w, r in zip(words, raw_words):
            s = 0
            for term in {w, r}:
                if term in hay_title:
                    s = max(s, 5)
                if term in hay_tags:
                    s = max(s, 4)
                if re.search(re.escape(term), body):
                    s = max(s, 1 + min(3, body.count(term) // 3))
            if s == 0:
                ok = False
                break
            score += s
        if not ok:
            continue
        scored.append((score, p))
    scored.sort(key=lambda x: (-x[0], x[1]["meta"].get("id", "")))
    for score, p in scored[: a.limit]:
        m = p["meta"]
        line = f"{m.get('id','?')}  [{m.get('type','?')}; {','.join(m.get('architecture', []))}; conf={m.get('confidence','?')}]"
        print(line)
        if not a.compact:
            print(f"    {m.get('title','')}")
            print(f"    {p['rel']}")
    if not scored:
        print("no matches (try fewer keywords, or `grep_wiki.py <regex>`)")


if __name__ == "__main__":
    main()
