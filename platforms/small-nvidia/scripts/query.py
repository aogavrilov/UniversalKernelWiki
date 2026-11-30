#!/usr/bin/env python3
"""Unified search over wiki pages: keywords + filters, alias-aware.

Examples:
  python3 scripts/query.py "double buffering" --arch sm75
  python3 scripts/query.py --tag cp-async --type technique
  python3 scripts/query.py --arch T4 --type hardware --compact     # alias T4 -> sm75
"""
import argparse
import re

from _wiki import canon, load_aliases, load_pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keywords", nargs="*")
    ap.add_argument("--tag")
    ap.add_argument("--type", help="hardware | technique | pattern | troubleshooting")
    ap.add_argument("--arch", help="sm60 sm61 sm70 sm75 sm80 sm86 sm89 sm120 (aliases: P100, 1080ti, V100, T4, 3090, A6000, 4090, L4, 5090 ...)")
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
        if a.arch and "all" not in archs and canon(a.arch, aliases) not in archs:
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
