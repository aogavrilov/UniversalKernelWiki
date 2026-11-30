#!/usr/bin/env python3
"""Validate frontmatter, vocabulary, link integrity. Exit code 1 on errors."""
import re
import sys

from _wiki import ROOT, load_aliases, load_pages, load_vocab

REQUIRED = ["id", "type", "title", "architecture", "tags", "confidence", "evidence_basis"]
TYPES = {"hardware", "technique", "pattern", "troubleshooting"}
CONF = {"verified", "high", "medium", "low"}
ARCH = {"x86-avx2", "x86-avx512", "x86-amx", "arm-neon", "arm-sve", "arm-sme", "all"}
EVIDENCE = {"official-doc", "official-doc+knowledge", "knowledge", "web-checked"}


def main():
    pages = load_pages()
    tags = load_vocab("tags.txt")
    aliases = load_aliases()
    errors, warns = [], []
    ids = {}
    for p in pages:
        m, rel = p["meta"], p["rel"]
        for f in REQUIRED:
            if f not in m or m[f] in ("", []):
                errors.append(f"{rel}: missing field '{f}'")
        pid = m.get("id")
        if pid:
            if pid in ids:
                errors.append(f"{rel}: duplicate id {pid} (also {ids[pid]})")
            ids[pid] = rel
            if p["path"].stem != pid:
                errors.append(f"{rel}: id '{pid}' != file stem '{p['path'].stem}'")
        if m.get("type") and m["type"] not in TYPES:
            errors.append(f"{rel}: bad type {m['type']}")
        if m.get("confidence") and m["confidence"] not in CONF:
            errors.append(f"{rel}: bad confidence {m['confidence']}")
        if m.get("evidence_basis") and m["evidence_basis"] not in EVIDENCE:
            errors.append(f"{rel}: bad evidence_basis {m['evidence_basis']}")
        for a in m.get("architecture", []):
            if a not in ARCH:
                errors.append(f"{rel}: bad architecture '{a}'")
        for t in m.get("tags", []):
            if t not in tags:
                errors.append(f"{rel}: tag '{t}' not in data/tags.txt")
        if m.get("type") in ("technique", "pattern") and "```" not in p["body"]:
            warns.append(f"{rel}: technique/pattern page has no code block")
    for p in pages:
        for ref in re.findall(r"\[\[([a-z0-9\-]+)\]\]", p["body"]):
            if ref not in ids:
                errors.append(f"{p['rel']}: broken link [[{ref}]]")
        for ref in p["meta"].get("see_also", []):
            if ref not in ids:
                errors.append(f"{p['rel']}: broken see_also '{ref}'")
    for w in warns:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print(f"{len(pages)} pages, {len(errors)} errors, {len(warns)} warnings")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
