#!/usr/bin/env python3
"""Print a page by id or path.  --frontmatter-only, --follow-links expands [[id]] references' titles."""
import argparse
import re
import sys

from _wiki import ROOT, load_pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("page", help="page id (e.g. hw-apple-silicon) or relative path")
    ap.add_argument("--frontmatter-only", action="store_true")
    ap.add_argument("--follow-links", action="store_true")
    a = ap.parse_args()

    pages = load_pages()
    by_id = {p["meta"].get("id"): p for p in pages}
    p = by_id.get(a.page) or next((q for q in pages if q["rel"] == a.page), None)
    if not p:
        print(f"page not found: {a.page}", file=sys.stderr)
        sys.exit(1)
    if a.frontmatter_only:
        for k, v in p["meta"].items():
            print(f"{k}: {v}")
        return
    print(p["path"].read_text(encoding="utf-8"))
    if a.follow_links:
        ids = sorted(set(re.findall(r"\[\[([a-z0-9\-]+)\]\]", p["body"])))
        print("\n--- linked pages ---")
        for i in ids:
            q = by_id.get(i)
            print(f"{i}: {q['meta'].get('title') if q else 'MISSING'}")


if __name__ == "__main__":
    main()
