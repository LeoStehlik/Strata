"""Profile and weight validation without model downloads."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer
import glimmer_weights as weights


class WeightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.entry = {"bytes": 4, "sha256": hashlib.sha256(b"test").hexdigest()}
        self.spec = {"repo": "a/b", "revision": "123", "files": {"a": self.entry}}

    def test_target_control(self):
        import glimmer_check as checks
        runs = [dict(label=f"{name}_t{temp}_plain", reused=0, offered=0, tokens=32,
                     sha256="output", prompt_sha256=name)
                for name in checks.PROMPTS for temp in (0, 0.8)]
        control = dict(info="INFO drafter=none", binary_sha256="same", date_in_template="same",
                       passed=True, runs=runs)
        actual = dict(control, info="INFO drafter=dflash2", passed=False)
        self.assertEqual(checks.compare_target(control, actual), 192)
        for key in ("sha256", "prompt_sha256", "offered", "reused", "tokens"):
            rows = [dict(runs[0], **{key: 1}), *runs[1:]]
            with self.assertRaises(RuntimeError):
                checks.compare_target(control, dict(actual, runs=rows))
        for bad in (dict(control, passed=False), dict(control, info="INFO drafter=dflash2"),
                    dict(control, runs=runs[1:]), dict(control, runs=runs + [runs[0]]),
                    dict(control, binary_sha256="other")):
            with self.assertRaises(RuntimeError):
                checks.compare_target(bad, actual)

    def test_http_prompt_counts(self):
        from glimmer_http_check import prompt_counts
        self.assertEqual(prompt_counts({"prompt_tokens": 701, "prompt_tokens_details": {"cached_tokens": 680}}),
                         (701, 680))
        self.assertEqual(prompt_counts({"input_tokens": 1, "cache_read_input_tokens": 680,
                                        "cache_creation_input_tokens": 20}), (701, 680))
        self.assertEqual(prompt_counts({"input_tokens": 172}), (172, 0))

    def test_hash_manifest(self):
        manifest = json.loads(weights.MANIFEST.read_text())
        self.assertEqual(set(manifest), {"INT4", "INT4-assistant"})
        self.assertEqual(sum(f["bytes"] for spec in manifest.values() for f in spec["files"].values()),
                         17_799_247_934)
        for spec in manifest.values():
            self.assertRegex(spec["revision"], r"^[a-f0-9]{40}$")
            for f in spec["files"].values():
                self.assertRegex(f["sha256"], r"^[a-f0-9]{64}$")

    def test_existing_corrupt_file_never_overwritten(self):
        path = self.folder / "a"
        path.write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "retained"):
            weights.materialize(self.folder, self.spec, True)
        self.assertEqual(path.read_bytes(), b"oops")

    def test_resume_complete(self):
        tmp = self.folder / "a.part"
        tmp.write_bytes(b"test")
        with patch.object(weights.subprocess, "run") as run:
            self.assertEqual(weights.materialize(self.folder, self.spec, True), 4)
            self.assertEqual(weights.materialize(self.folder, self.spec, False), 4)
            run.assert_not_called()
        self.assertFalse(tmp.exists())

    def test_verify_only_offline(self):
        with patch.object(weights.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "missing"):
                weights.materialize(self.folder, self.spec, False)
            run.assert_not_called()

    def test_bad_path(self):
        self.spec["files"] = {"../out": self.entry}
        with self.assertRaisesRegex(ValueError, "filename"):
            weights.materialize(self.folder, self.spec, True)

    def test_plan_and_auth(self):
        (self.folder / "config.json").write_text("{}")
        params = ["--model", str(self.folder), "--exe", sys.executable]
        out = io.StringIO()
        with patch.dict(os.environ, STRATA_API_KEY="secret-test"), contextlib.redirect_stdout(out):
            self.assertEqual(glimmer.main(params + ["--plan", "--draft", str(self.folder), "--vision"]), 0)
        cfg = json.loads(out.getvalue())
        self.assertNotIn("secret-test", out.getvalue())
        self.assertEqual(cfg["arch"], "muse_glimmer")
        self.assertEqual(cfg["parallel"], 1)
        self.assertEqual(cfg["muse_reasoning_effort"], "xhigh")
        self.assertEqual(cfg["env"]["STRATA_CONV_CACHE_GDSF"], "1")
        self.assertIn("--vision", cfg["args"])
        self.assertNotIn("--prompt-lookup", cfg["args"])
        requested = io.StringIO()
        with contextlib.redirect_stdout(requested):
            self.assertEqual(glimmer.main(params + ["--plan", "--prompt-lookup"]), 0)
        self.assertIn("--prompt-lookup", json.loads(requested.getvalue())["args"])
        self.assertIn("--dflash-model", cfg["args"])
        with contextlib.redirect_stderr(io.StringIO()):
            with patch.dict(os.environ, STRATA_API_KEY="none"), self.assertRaises(SystemExit):
                glimmer.main(params)
            with self.assertRaises(SystemExit):
                glimmer.main(params + ["--context", "900000", "--plan"])
