import json
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).parents[1] / "training_preflight.py"
KW = Path(__file__).parents[1] / "kw.py"


def tool_module():
    spec = importlib.util.spec_from_file_location("training_preflight_test_module", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrainingPreflightTests(unittest.TestCase):
    def run_tool(self, root, *args, isolated=False):
        flags = ["-I", "-S", "-B"] if isolated else ["-B"]
        return subprocess.run([sys.executable, *flags, str(SCRIPT), str(root), *args, "--json"], text=True, capture_output=True)

    def test_training_loop_settings_and_candidates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "train.py").write_text("def train_loop(x):\n  loss=x.item()\n  return float(x)\n")
            (root / "config.json").write_text(json.dumps({
                "training": {"batch_size": 1, "gradient_accumulation": 32},
                "runtime": {"precision": "fp32", "allow_tf32": False, "compile": {"enabled": False}},
                "evaluation": {"batch_size": 64, "mauve": {"enabled": True}}, "teacher": {"batch_size": 8}, "token": "never-show"}))
            run = self.run_tool(root, "--entry", "train.py", "--config", "config.json")
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(run.stdout)
            settings = report["settings"]["config.json"]
            self.assertIn({"path": "training.batch_size", "phase": "training", "setting": "batch_size", "value": 1}, settings)
            self.assertIn({"path": "evaluation.batch_size", "phase": "eval", "setting": "batch_size", "value": 64}, settings)
            self.assertIn({"path": "teacher.batch_size", "phase": "teacher", "setting": "batch_size", "value": 8}, settings)
            self.assertNotIn("evaluation.mauve.enabled", {x["path"] for x in settings})
            self.assertNotIn("never-show", run.stdout)
            self.assertEqual({x["context"] for x in report["sync_candidates"]}, {"training"})
            self.assertEqual({x["path"] for x in report["config_candidates"]}, {"training.batch_size", "training.gradient_accumulation", "runtime.precision", "runtime.allow_tf32", "runtime.compile.enabled"})
            self.assertEqual(report["status"], "static-only")
            human = subprocess.run([sys.executable, "-B", str(SCRIPT), str(root), "--entry", "train.py", "--config", "config.json"], text=True, capture_output=True)
            self.assertIn("training.gradient_accumulation [training] = 32", human.stdout)
            self.assertIn("runtime.precision [runtime] = fp32", human.stdout)
            self.assertIn("static-only; actual execution/device/performance unknown", human.stdout)
            self.assertIn("synchronization candidates are not proof of device synchronization", human.stdout)

    def test_eval_teacher_and_unknown_contexts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "x.py").write_text("def evaluate(x): return x.cpu()\ndef teacher_step(x): return x.numpy()\ndef f(x): return torch.isfinite(x)\n")
            report = json.loads(self.run_tool(root, "--entry", "x.py").stdout)
            self.assertEqual({x["context"] for x in report["sync_candidates"]}, {"eval", "teacher", "unknown"})

    def test_unknown_malformed_and_no_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "ran"
            (root / "bad.py").write_text(f"open({str(marker)!r}, 'w')\nif :\n")
            (root / "bad.json").write_text("{")
            run = self.run_tool(root, "--entry", "bad.py", "--config", "bad.json")
            self.assertEqual(run.returncode, 0)
            self.assertFalse(marker.exists())
            reasons = " ".join(x["reason"] for x in json.loads(run.stdout)["unknown"])
            self.assertIn("malformed", reasons)

    def test_missing_and_unsupported_config_are_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "partial.json").write_text('{"training": {"batch_size": 2}}')
            report = json.loads(self.run_tool(root, "--config", "partial.json").stdout)
            missing = {item.get("setting") for item in report["unknown"]}
            self.assertTrue({"accumulation", "precision", "tf32", "compile"} <= missing)
            (root / "list.json").write_text("[]")
            report = json.loads(self.run_tool(root, "--config", "list.json").stdout)
            self.assertIn("unsupported root config", report["unknown"][0]["reason"])

    def test_literal_compile_override_is_static_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "run.py").write_text('for set_in in [lambda x: x]:\n  set_in({"training.compile.enabled": False})\n')
            report = json.loads(self.run_tool(root, "--entry", "run.py").stdout)
            item = report["literal_config_candidates"][0]
            self.assertEqual(item["path"], "training.compile.enabled")
            self.assertEqual(item["line"], 2)
            self.assertEqual(item["status"], "explicit static candidate only, execution unknown")

    def test_vendored_yaml_works_isolated_without_project_yaml_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "project_yaml_imported"
            (root / "yaml.py").write_text("from pathlib import Path\nPath('project_yaml_imported').write_text('bad')\n")
            (root / "config.yaml").write_text("training:\n  batch_size: 1\n  gradient_accumulation: 32\nruntime:\n  precision: fp32\n  allow_tf32: false\n  compile:\n    enabled: false\n")
            run = self.run_tool(root, "--config", "config.yaml", isolated=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertFalse(marker.exists())
            report = json.loads(run.stdout)
            self.assertIn("training.gradient_accumulation", {x["path"] for x in report["config_candidates"]})

    def test_kw_preflight_forwards_selectors_and_keeps_yaml_isolated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "shadow_yaml_executed"
            (root / "yaml.py").write_text("from pathlib import Path\nPath(%r).write_text('bad')\n" % str(marker))
            (root / "loop.py").write_text("def train_loop(x): return x.item()\n")
            (root / "config.yaml").write_text("training:\n  batch_size: 1\n  gradient_accumulation: 32\nruntime:\n  precision: fp32\n  allow_tf32: false\n  compile:\n    enabled: false\n")
            run = subprocess.run([sys.executable, "-B", str(KW), "preflight", str(root), "--entry", "loop.py", "--config", "config.yaml", "--json"], text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertFalse(marker.exists())
            report = json.loads(run.stdout)
            self.assertEqual(report["coverage"]["mode"], "explicit")
            self.assertEqual(report["coverage"]["code_files"], ["loop.py"])
            self.assertEqual(report["coverage"]["config_files"], ["config.yaml"])
            self.assertIn("training.gradient_accumulation", {x["path"] for x in report["config_candidates"]})

    def test_cyclic_yaml_is_unknown_and_shared_alias_still_audits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "cycle.yaml").write_text("training: &a\n  loop: *a\n")
            cycle = self.run_tool(root, "--config", "cycle.yaml", isolated=True)
            self.assertEqual(cycle.returncode, 0, cycle.stderr)
            report = json.loads(cycle.stdout)
            self.assertIn("cyclic config structure", {x["reason"] for x in report["unknown"]})
            via_kw = subprocess.run([sys.executable, "-B", str(KW), "preflight", str(root), "--config", "cycle.yaml", "--json"], text=True, capture_output=True)
            self.assertEqual(via_kw.returncode, 0, via_kw.stderr)
            self.assertIn("cyclic config structure", {x["reason"] for x in json.loads(via_kw.stdout)["unknown"]})
            (root / "shared.yaml").write_text("defaults: &defaults\n  batch_size: 1\n  gradient_accumulation: 32\ntraining: *defaults\nruntime:\n  precision: fp32\n  allow_tf32: false\n  compile:\n    enabled: false\n")
            shared = json.loads(self.run_tool(root, "--config", "shared.yaml", isolated=True).stdout)
            self.assertIn("training.gradient_accumulation", {x["path"] for x in shared["config_candidates"]})

    def test_excessive_config_depth_is_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            value = {"batch_size": 1}
            for _ in range(70):
                value = {"nested": value}
            (root / "deep.json").write_text(json.dumps(value))
            report = json.loads(self.run_tool(root, "--config", "deep.json").stdout)
            self.assertIn("config traversal depth limit exceeded", {x["reason"] for x in report["unknown"]})

    def test_nonfinite_config_value_is_unknown_and_json_stays_standard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "nonfinite.json").write_text('{"training": {"batch_size": NaN}}')
            run = self.run_tool(root, "--config", "nonfinite.json")
            self.assertEqual(run.returncode, 0)
            self.assertNotIn("NaN", run.stdout)
            report = json.loads(run.stdout, parse_constant=lambda value: self.fail("non-standard JSON constant: " + value))
            self.assertIn("non-finite numeric setting at training.batch_size", {x["reason"] for x in report["unknown"]})

    def test_unavailable_file_and_default_scan_limit_are_unknown(self):
        module = tool_module()
        with mock.patch.object(module.Path, "stat", side_effect=OSError("denied")):
            self.assertIsNone(module.read_text(Path("unavailable.json")))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "one.py").write_text("x = 1\n")
            (root / "two.py").write_text("x = 2\n")
            old_limit = module.MAX_FILES
            old_entry_limit = module.MAX_DISCOVERY_ENTRIES
            try:
                module.MAX_FILES = 1
                report = module.audit(root, [], [])
            finally:
                module.MAX_FILES = old_limit
            self.assertIn("default scan limit reached; coverage is partial", {x["reason"] for x in report["unknown"]})
            (root / "three.txt").write_text("ignored\n")
            try:
                module.MAX_DISCOVERY_ENTRIES = 1
                report = module.audit(root, [], [])
            finally:
                module.MAX_DISCOVERY_ENTRIES = old_entry_limit
            self.assertIn("default scan limit reached; coverage is partial", {x["reason"] for x in report["unknown"]})

    def test_symlink_escape_is_invalid_invocation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp, "root"); root.mkdir()
            outside = Path(temp, "outside.py"); outside.write_text("x=1")
            link = root / "escape.py"
            try: link.symlink_to(outside)
            except OSError: self.skipTest("symlinks unavailable")
            run = self.run_tool(root, "--entry", "escape.py")
            self.assertNotEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
