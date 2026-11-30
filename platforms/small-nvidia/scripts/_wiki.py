"""Shared helpers for SmallGPUKernelWiki scripts. Pure stdlib, no PyYAML needed."""
import os
import re
import sys
from pathlib import Path

# Windows consoles default to cp1251/cp1252; keep output readable.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def wiki_root() -> Path:
    env = os.environ.get("SMALLGPU_WIKI_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parent.parent


ROOT = wiki_root()
PAGE_DIRS = ["wiki"]
LIST_FIELDS = {"tags", "architecture", "aliases", "see_also", "sources"}


def parse_frontmatter(text: str):
    """Return (meta dict, body str). Supports `key: value` and `key: [a, b]`."""
    if not text.startswith("---"):
        return {}, text
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#") or ":" not in line:
            continue
        key, _, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if val.startswith("[") and val.endswith("]"):
            items = [v.strip().strip("'\"") for v in val[1:-1].split(",")]
            meta[key] = [i for i in items if i]
        elif key in LIST_FIELDS:
            meta[key] = [val.strip("'\"")] if val else []
        else:
            meta[key] = val.strip("'\"")
    return meta, m.group(2)


def load_pages():
    pages = []
    for d in PAGE_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.md")):
            text = p.read_text(encoding="utf-8")
            meta, body = parse_frontmatter(text)
            pages.append({"path": p, "rel": p.relative_to(ROOT).as_posix(),
                          "meta": meta, "body": body})
    return pages


def load_aliases():
    """data/aliases.txt lines: `canonical: syn1, syn2` -> {synonym_lower: canonical}"""
    out = {}
    f = ROOT / "data" / "aliases.txt"
    if not f.exists():
        return out
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#") or ":" not in line:
            continue
        canon, _, syns = line.partition(":")
        canon = canon.strip().lower()
        out[canon] = canon
        for s in syns.split(","):
            s = s.strip().strip("\"'").lower()
            if s:
                out[s] = canon
    return out


def load_vocab(name):
    f = ROOT / "data" / name
    if not f.exists():
        return set()
    return {l.strip() for l in f.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")}


def canon(term: str, aliases: dict) -> str:
    t = term.strip().lower()
    return aliases.get(t, t)
