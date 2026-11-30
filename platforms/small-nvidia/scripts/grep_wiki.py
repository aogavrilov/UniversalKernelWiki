#!/usr/bin/env python3
"""Regex search across wiki page bodies.  python3 scripts/grep_wiki.py "cp\\.async" [--type technique]"""
import argparse
import re

from _wiki import load_pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--type")
    ap.add_argument("-i", action="store_true", help="case-insensitive")
    ap.add_argument("--context", type=int, default=0)
    a = ap.parse_args()
    rx = re.compile(a.pattern, re.I if a.i else 0)
    hits = 0
    for p in load_pages():
        if a.type and p["meta"].get("type") != a.type:
            continue
        lines = p["body"].splitlines()
        for n, line in enumerate(lines):
            if rx.search(line):
                hits += 1
                lo, hi = max(0, n - a.context), min(len(lines), n + a.context + 1)
                for j in range(lo, hi):
                    print(f"{p['meta'].get('id')}:{j+1}: {lines[j]}")
                if a.context:
                    print("--")
    if not hits:
        print("no matches")


if __name__ == "__main__":
    main()
