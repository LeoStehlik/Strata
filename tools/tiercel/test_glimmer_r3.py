"""Check R3 worker selection and reject mismatched release data without a GPU."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer
import glimmer_r3_report as r3
from glimmer_report import read, verify


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.control = {
            "prefill": "gfx1151-r3-mixed", "default_precision": "mixed", "mixed_worker": r3.WORKER,
            "native_worker": r3.WORKER + "-native", "experimental_a4": "all", "status": "experimental",
            "model_source": "ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf", "mixed_chunk": 2048,
            "mixed_text_only": True, "checkpoints": "tools/tiercel/glimmer_weights.json",
            "source": "a" * 40, "binary_sha256": r3.MIXED, "native_binary_sha256": r3.NATIVE,
        }

    def test_artifact_and_receipts(self):
        output = "\n".join(verify())
        for marker in ("973.53", "1013.08", "844.50", "31.272", "4,839", "21/24", "761.34"):
            self.assertIn(marker, output)

    def test_isolated_python(self):
        run = subprocess.run([sys.executable, "-ISB", Path(glimmer.__file__).with_name("glimmer_report.py")],
                             cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Glimmer R3 mixed", run.stdout)
        self.assertIn("Checked the recorded data only.", run.stdout)

    def test_declared_worker_choice(self):
        normal = self.root / "build-glimmer" / glimmer.WORKER
        self.assertEqual(glimmer.worker_paths(self.root), (normal, normal, normal.with_name(normal.name + "-a4-lab")))
        (self.root / "BUILD.json").write_text(json.dumps(self.control))
        fast, native = self.root / r3.WORKER, self.root / (r3.WORKER + "-native")
        self.assertEqual(glimmer.worker_paths(self.root), (native, native, fast))
        fast.parent.mkdir()
        (self.root / "config.json").touch()
        for exe in (fast, native):
            exe.touch(mode=0o700)

        def plan(*options):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                glimmer.main(["--plan", "--model", str(self.root), *options])
            return json.loads(out.getvalue())

        default, regular, lab = glimmer.worker_paths(self.root)
        with patch.multiple(glimmer, DEFAULT_EXE=default, NATIVE_EXE=regular, MIXED_EXE=lab):
            self.assertEqual(plan()["exe"], str(native))
            self.assertEqual(plan(), plan("--precision", "native"))
            self.assertEqual(plan("--precision", "mixed")["exe"], str(fast))
            profile = plan("--vision", "--chunk", "256", "--context", "1024")
            self.assertEqual(profile["exe"], str(native))
            self.assertIn("--vision", profile["args"])
            for args in (["--vision"], ["--context", "1024"], ["--chunk", "256"], ["--exe", str(native)]):
                with self.subTest(args=args), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    plan("--precision", "mixed", *args)
            native.unlink()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
                plan()
            self.assertIn("missing executable", err.getvalue())

    def test_wrong_executable_or_metadata(self):
        main = self.root / r3.WORKER
        with patch.object(r3, "sha", side_effect=lambda path: r3.MIXED if path == main else r3.NATIVE):
            r3.check_package(self.root, self.control)
            for key, value in (("default_precision", "native"), ("native_worker", r3.WORKER),
                               ("binary_sha256", r3.NATIVE), ("native_binary_sha256", r3.MIXED),
                               ("mixed_chunk", 512), ("mixed_text_only", False)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    r3.check_package(self.root, dict(self.control, **{key: value}))
        with patch.object(r3, "sha", side_effect=[r3.MIXED, r3.MIXED]):
            with self.assertRaisesRegex(ValueError, "measured native"):
                r3.check_package(self.root, self.control)

    def alter(self, name, mutate):
        path = self.root / name
        data = read(r3.REPORT / name)
        mutate(data)
        path.write_text(json.dumps(data))

    def test_wrong_precision_or_grade(self):
        shutil.copytree(r3.REPORT / "precision", self.root / "precision")
        shutil.copytree(r3.REPORT / "tasks", self.root / "tasks")
        self.alter("precision/all-direct.json", lambda d: d["runs"][0].update(success=False))
        with self.assertRaisesRegex(ValueError, "score changed"):
            r3.precision(self.root)

    def test_wrong_sample_seed(self):
        direct = r3.precision(r3.REPORT)
        shutil.copytree(r3.REPORT / "precision/repeat", self.root / "precision/repeat")
        self.alter("precision/repeat/native-1.json", lambda d: d["runs"][2].update(options="temperature=0"))
        with self.assertRaisesRegex(ValueError, "sampling"):
            r3.repeats(self.root / "precision/repeat", direct)

    def test_changed_review_accounting(self):
        shutil.copytree(r3.REPORT / "review", self.root / "review")
        self.alter("review/comparison.json", lambda d: d["mixed"]["review"].update(generated=1))
        preview = read(self.root / "review/comparison.json")["preview"]["binary_sha256"]
        with self.assertRaisesRegex(ValueError, "totals"):
            r3.review(self.root / "review", preview)


if __name__ == "__main__":
    unittest.main()
