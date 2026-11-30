#!/usr/bin/env python3
"""Offline, best-effort static training launch preflight (never imports project code)."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_CONFIG_DEPTH = 64
MAX_CONFIG_NODES = 10000
MAX_FILES = 2000
MAX_DISCOVERY_BYTES = 64 * 1024 * 1024
MAX_DISCOVERY_ENTRIES = 10000
CODE_EXTENSIONS = {".py"}
CONFIG_EXTENSIONS = {".json", ".yaml", ".yml", ".toml"}
SKIP_PARTS = {".git", ".venv", "venv", "__pycache__", ".cache", "cache", "checkpoints", "checkpoint", "artifacts", "outputs", "output", "data", "datasets"}
SETTING_KEYS = {
    "batch_size", "train_batch_size", "per_device_train_batch_size", "per_gpu_train_batch_size",
    "gradient_accumulation_steps", "gradient_accumulation", "grad_accumulation_steps", "grad_accum_steps",
    "fp32", "use_fp32", "tf32", "allow_tf32", "enabled",
}
SAFE_PRECISIONS = {"fp32", "fp16", "bf16", "float32", "float16", "bfloat16"}
VENDORED_YAML_INIT = Path(__file__).resolve().parents[1] / "platforms" / "hopper-blackwell" / "scripts" / "_vendor" / "yaml" / "__init__.py"
_VENDORED_YAML = None
SYNC_METHODS = {"item", "cpu", "numpy"}


def rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def safe_path(root: Path, supplied: str) -> Path:
    candidate = (root / supplied).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError("selected path escapes PROJECT_ROOT")
    if not candidate.is_file() or candidate.is_symlink():
        raise ValueError("selected path is not a regular file")
    return candidate


def default_files(root: Path, extensions: set[str]) -> Tuple[List[Path], List[str]]:
    found: List[Path] = []
    notices: List[str] = []
    total_bytes = 0
    entries_seen = 0
    def walk_error(error: OSError) -> None:
        notices.append("directory traversal error")
    for base, dirs, names in os.walk(root, followlinks=False, onerror=walk_error):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP_PARTS]
        entries_seen += len(dirs)
        if entries_seen > MAX_DISCOVERY_ENTRIES:
            notices.append("default scan limit reached; coverage is partial")
            return sorted(found), notices
        for name in names:
            entries_seen += 1
            if entries_seen > MAX_DISCOVERY_ENTRIES:
                notices.append("default scan limit reached; coverage is partial")
                return sorted(found), notices
            path = Path(base, name)
            try:
                eligible = path.suffix.lower() in extensions and not path.is_symlink() and path.is_file()
                size = path.stat().st_size if eligible else 0
            except OSError:
                notices.append("unreadable candidate skipped")
                continue
            if not eligible:
                continue
            if len(found) >= MAX_FILES or total_bytes + size > MAX_DISCOVERY_BYTES:
                notices.append("default scan limit reached; coverage is partial")
                return sorted(found), notices
            found.append(path)
            total_bytes += size
    return sorted(found), notices


def context(stack: List[str]) -> str:
    text = " ".join(stack).lower()
    if "teacher" in text:
        return "teacher"
    if "eval" in text or "valid" in text or "test" in text:
        return "eval"
    if "train" in text or "step" in text or "loop" in text:
        return "training"
    return "unknown"


def call_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        left = call_name(node.value)
        return (left + "." if left else "") + node.attr
    return None


class CodeAudit(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: List[str] = []
        self.findings: List[Dict[str, Any]] = []
        self.config_literal_candidates: List[Dict[str, Any]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.stack.append(node.name); self.generic_visit(node); self.stack.pop()
    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node.name); self.generic_visit(node); self.stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        name = call_name(node.func) or ""
        kind = None
        if isinstance(node.func, ast.Attribute) and node.func.attr in SYNC_METHODS:
            kind = "." + node.func.attr + "()"
        elif name in {"float", "int"} and node.args:
            kind = name + "(tensor?)"
        elif name.endswith("torch.isfinite") and node.args:
            kind = "torch.isfinite(tensor?)"
        if kind:
            self.findings.append({"line": node.lineno, "kind": kind, "context": context(self.stack),
                                  "message": "static candidate GPU synchronization; device and runtime behavior are unknown"})
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values):
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                continue
            if key.value not in {"training.compile.enabled", "runtime.compile.enabled", "compile.enabled", "torch_compile"}:
                continue
            if isinstance(value, ast.Constant) and value.value is False:
                self.config_literal_candidates.append({
                    "line": key.lineno, "path": key.value,
                    "message": "literal compile override is false",
                    "status": "explicit static candidate only, execution unknown",
                })
        self.generic_visit(node)


def read_text(path: Path) -> Optional[str]:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def parse_config(path: Path) -> Tuple[Any, Optional[str]]:
    text = read_text(path)
    if text is None or not text.strip():
        return None, "unreadable, oversized, or empty config"
    try:
        if path.suffix.lower() == ".json":
            return json.loads(text), None
        if path.suffix.lower() == ".toml":
            try:
                import tomllib  # Python 3.11+
            except ImportError:
                return None, "TOML parser unavailable; config remains unknown"
            return tomllib.loads(text), None
        yaml = vendored_yaml()
        if yaml is None:
            return None, "vendored YAML parser unavailable; config remains unknown"
        return yaml.safe_load(text), None
    except Exception:
        return None, "malformed or unsupported config"


def vendored_yaml() -> Any:
    """Load only the skill's vendored PyYAML; never resolve project-local yaml.py."""
    global _VENDORED_YAML
    if _VENDORED_YAML is not None:
        return _VENDORED_YAML
    alias = "_training_preflight_vendored_yaml"
    if not VENDORED_YAML_INIT.is_file():
        return None
    spec = importlib.util.spec_from_file_location(
        alias, VENDORED_YAML_INIT,
        submodule_search_locations=[str(VENDORED_YAML_INIT.parent)],
    )
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(alias, None)
        return None
    _VENDORED_YAML = module
    return module


def phase_for(parts: List[str]) -> str:
    lowered = [part.lower() for part in parts]
    if any("teacher" in part for part in lowered): return "teacher"
    if any(part in {"eval", "evaluation", "validation", "valid", "test"} for part in lowered): return "eval"
    if "training" in lowered or "train" in lowered: return "training"
    if "runtime" in lowered or "compile" in lowered: return "runtime"
    return "unknown"


def whitelisted_settings(value: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    result: List[Dict[str, Any]] = []
    errors: List[str] = []
    stack = [(value, [], frozenset(), 0)]
    nodes = 0
    while stack:
        item, parts, ancestors, depth = stack.pop()
        nodes += 1
        if nodes > MAX_CONFIG_NODES:
            return result, errors + ["config traversal node limit exceeded"]
        if depth > MAX_CONFIG_DEPTH:
            return result, errors + ["config traversal depth limit exceeded"]
        if isinstance(item, dict):
            item_id = id(item)
            if item_id in ancestors:
                return result, errors + ["cyclic config structure"]
            next_ancestors = ancestors | {item_id}
            for key, child in item.items():
                if not isinstance(key, str):
                    continue
                child_parts = parts + [key]
                lowered = key.lower()
                phase = phase_for(child_parts)
                numeric = isinstance(child, (int, float)) and not isinstance(child, bool)
                safe_scalar = isinstance(child, bool) or (numeric and math.isfinite(float(child)))
                safe_precision = lowered in {"precision", "dtype"} and isinstance(child, str) and child.lower() in SAFE_PRECISIONS
                compile_enabled = lowered == "enabled" and len(parts) > 0 and parts[-1].lower() == "compile"
                scoped = phase in {"training", "runtime", "eval", "teacher"}
                allowed_key = lowered in SETTING_KEYS and (lowered != "enabled" or compile_enabled)
                if scoped and allowed_key and numeric and not math.isfinite(float(child)):
                    errors.append("non-finite numeric setting at " + ".".join(child_parts))
                if scoped and ((allowed_key and safe_scalar) or safe_precision or (compile_enabled and isinstance(child, bool))):
                    result.append({"path": ".".join(child_parts), "phase": phase, "setting": lowered, "value": child})
                stack.append((child, child_parts, next_ancestors, depth + 1))
        elif isinstance(item, list):
            item_id = id(item)
            if item_id in ancestors:
                return result, errors + ["cyclic config structure"]
            next_ancestors = ancestors | {item_id}
            for child in item:
                stack.append((child, parts, next_ancestors, depth + 1))
    return result, errors


def setting_candidates(settings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    batch_keys = {"batch_size", "train_batch_size", "per_device_train_batch_size", "per_gpu_train_batch_size"}
    accum_keys = {"gradient_accumulation_steps", "gradient_accumulation", "grad_accumulation_steps", "grad_accum_steps"}
    for item in settings:
        key, value, phase = item["setting"], item["value"], item["phase"]
        if key in batch_keys and value == 1:
            findings.append({"path": item["path"], "phase": phase, "message": "configured physical batch size is 1"})
        elif key in accum_keys and isinstance(value, (int, float)) and not isinstance(value, bool) and value > 1:
            findings.append({"path": item["path"], "phase": phase, "message": "gradient accumulation is configured"})
        elif key in {"fp32", "use_fp32", "tf32", "allow_tf32", "enabled"} and value is False:
            findings.append({"path": item["path"], "phase": phase, "message": "setting is explicitly disabled"})
        elif key in {"precision", "dtype"} and value == "fp32":
            findings.append({"path": item["path"], "phase": phase, "message": "precision is explicitly fp32"})
    return findings


def missing_relevant_settings(settings: List[Dict[str, Any]]) -> List[str]:
    found = {item["setting"] for item in settings if item["phase"] in {"training", "runtime"}}
    required = {
        "batch": {"batch_size", "train_batch_size", "per_device_train_batch_size", "per_gpu_train_batch_size"},
        "accumulation": {"gradient_accumulation_steps", "gradient_accumulation", "grad_accumulation_steps", "grad_accum_steps"},
        "precision": {"fp32", "use_fp32", "precision", "dtype"},
        "tf32": {"tf32", "allow_tf32"},
        "compile": {"enabled"},
    }
    return [name for name, keys in required.items() if not (found & keys)]


def audit(root: Path, entries: List[str], configs: List[str]) -> Dict[str, Any]:
    explicit = bool(entries or configs)
    code_notices: List[str] = []
    config_notices: List[str] = []
    if entries:
        code = [safe_path(root, p) for p in entries]
    elif explicit:
        code = []
    else:
        code, code_notices = default_files(root, CODE_EXTENSIONS)
    if configs:
        conf = [safe_path(root, p) for p in configs]
    elif explicit:
        conf = []
    else:
        conf, config_notices = default_files(root, CONFIG_EXTENSIONS)
    result: Dict[str, Any] = {"status": "static-only", "coverage": {"mode": "explicit" if explicit else "bounded-default", "code_files": [], "config_files": []}, "warnings": [], "unknown": [], "sync_candidates": [], "config_candidates": [], "literal_config_candidates": [], "settings": {}}
    for notice in code_notices:
        result["unknown"].append({"scope": "code", "reason": notice})
    for notice in config_notices:
        result["unknown"].append({"scope": "config", "reason": notice})
    for path in code:
        rp = rel(path, root); result["coverage"]["code_files"].append(rp)
        text = read_text(path)
        if text is None:
            result["unknown"].append({"file": rp, "reason": "unreadable or over size limit"}); continue
        try:
            visitor = CodeAudit(); visitor.visit(ast.parse(text, filename=rp))
        except SyntaxError:
            result["unknown"].append({"file": rp, "reason": "malformed Python; AST unavailable"}); continue
        for item in visitor.findings:
            item["file"] = rp; result["sync_candidates"].append(item)
        for item in visitor.config_literal_candidates:
            item["file"] = rp; result["literal_config_candidates"].append(item)
    for path in conf:
        rp = rel(path, root); result["coverage"]["config_files"].append(rp)
        parsed, error = parse_config(path)
        if error:
            result["unknown"].append({"file": rp, "reason": error}); continue
        if not isinstance(parsed, dict):
            result["unknown"].append({"file": rp, "reason": "unsupported root config; expected mapping"})
            continue
        settings, traversal_errors = whitelisted_settings(parsed)
        result["settings"][rp] = settings
        for item in setting_candidates(settings):
            item["file"] = rp
            result["config_candidates"].append(item)
        for missing in missing_relevant_settings(settings):
            result["unknown"].append({"file": rp, "setting": missing, "reason": "relevant runtime/training setting not found"})
        for traversal_error in traversal_errors:
            result["unknown"].append({"file": rp, "reason": traversal_error})
    if not code:
        result["unknown"].append({"scope": "code", "reason": "no selected Python files"})
        if explicit:
            result["warnings"].append("Partial explicit scan: no Python entry was selected.")
    if not conf:
        result["unknown"].append({"scope": "config", "reason": "no selected config files"})
        if explicit:
            result["warnings"].append("Partial explicit scan: no config was selected.")
    result["warnings"].append("Static audit only: selected files are not proven executed; candidates are not facts of device synchronization.")
    result["warnings"].append("No code was imported or run, no runtime GPU measurement was made, and this does not establish GPU safety, BF16 suitability, or whether compile is beneficial.")
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root")
    parser.add_argument("--entry", action="append", default=[], metavar="RELATIVE_PY")
    parser.add_argument("--config", action="append", default=[], metavar="RELATIVE_CONFIG")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.project_root).resolve()
    if not root.is_dir():
        parser.error("PROJECT_ROOT must be an existing directory")
    try:
        result = audit(root, args.entry, args.config)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("training preflight: static/offline")
        print("static-only; actual execution/device/performance unknown")
        print("synchronization candidates are not proof of device synchronization")
        print("code files:", len(result["coverage"]["code_files"]), "config files:", len(result["coverage"]["config_files"]))
        print("sync candidates:", len(result["sync_candidates"]), "config candidates:", len(result["config_candidates"]), "literal config candidates:", len(result["literal_config_candidates"]), "unknown:", len(result["unknown"]))
        for item in result["sync_candidates"]:
            print(f"  {item['file']}:{item['line']} {item['kind']} [{item['context']}]")
        for item in result["config_candidates"]:
            print(f"  {item['file']} {item['path']} [{item['phase']}]: {item['message']}")
        for path, settings in result["settings"].items():
            for item in settings:
                print(f"  setting: {path} {item['path']} [{item['phase']}] = {item['value']}")
        for item in result["literal_config_candidates"]:
            print(f"  {item['file']}:{item['line']} {item['path']}: {item['message']} ({item['status']})")
        for item in result["unknown"]:
            print("  unknown:", item.get("file", item.get("scope")), "-", item["reason"])
        for warning in result["warnings"]:
            print("  warning:", warning)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
