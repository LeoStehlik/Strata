"""The offline release checks must reject mismatched data and a swapped executable."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_report as report


class PublishedGlimmerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("solo", "native", "plain-only", "http"):
            shutil.copyfile(report.REPORT / f"{name}.json", self.root / f"{name}.json")

    def change(self, file, label, **values):
        path = self.root / f"{file}.json"
        data = report.read(path)
        row = next(r for r in data.get("runs", data.get("requests")) if r["label"] == label)
        row.update(values)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_recorded_numbers(self):
        text = "\n".join(report.verify(self.root))
        for value in ("531.39", "40.13", "69.73", "22.58", "384 IDs", "2,004 IDs", "43.111"):
            self.assertIn(value, text)

    def test_r2_rates_and_identity(self):
        text = "\n".join(report.verify(self.root))
        for value in ("708.53", "717.63", "15.492", "30.999", "357,827,008", "4,031"):
            self.assertIn(value, text)

    def test_invalid_r2_evidence(self):
        edits = [
            ("cold-r2-1", lambda d: d["runs"][1].update(reused=1), "fresh and cached"),
            ("start-r2-2", lambda d: d["runs"][0].update(prompt_ms=1), "prefill_tps"),
            ("code-32k-r2", lambda d: d.update(source="a" * 40), "wrong source"),
            ("code-64k-r2", lambda d: d.update(binary_sha256="b" * 64), "wrong worker"),
            ("cold-preview-1", lambda d: d["runs"].pop(), "unexpected run order"),
            ("suffix-r2", lambda d: d["runs"][8].update(sha256="b" * 64), "mismatched sha256"),
            ("target-only", lambda d: d.update(passed=False), "generation control"),
            ("provider", lambda d: d["requests"].pop(), "missing provider"),
        ]
        for name, edit, error in edits:
            with self.subTest(name=name):
                folder = self.root / name
                shutil.copytree(report.PREFILL, folder)
                path = folder / (name + ".json")
                data = report.read(path)
                edit(data)
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    report.verify(self.root, prefill=folder)

    def test_cache_difference(self):
        folder = self.root / "cache"
        shutil.copytree(report.PREFILL, folder)
        path = folder / "r2.tsv"
        path.write_text(path.read_text().rstrip()[:-1] + "z\n")
        with self.assertRaisesRegex(ValueError, "cache digest mismatch"):
            report.verify(self.root, prefill=folder)

    def test_different_input(self):
        self.change("solo", "maths_draft", prompt_sha256="b" * 64)
        with self.assertRaisesRegex(ValueError, "mismatched prompt"):
            report.verify(self.root)

    def test_different_target_output(self):
        self.change("plain-only", "prose_t0.8_plain", sha256="d" * 64)
        with self.assertRaisesRegex(ValueError, "mismatched sha256"):
            report.verify(self.root)

    def test_misreported_rate(self):
        self.change("solo", "cold", prompt_ms=1200)
        with self.assertRaisesRegex(ValueError, "inconsistent prefill_tps"):
            report.verify(self.root)

    def test_wrong_cached_count(self):
        self.change("http", "long_A_followup", cached_tokens=0)
        with self.assertRaisesRegex(ValueError, "invalid HTTP return"):
            report.verify(self.root)

    def test_unrelated_executable(self):
        (self.root / "bin").mkdir()
        (self.root / "bin/strata-muse-glimmer").write_bytes(b"test")
        recorded = report.read(self.root / "solo.json")["binary_sha256"]
        (self.root / "BUILD.json").write_text(json.dumps({"binary_sha256": recorded}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "packaged worker differs"):
            report.verify(self.root, self.root)


if __name__ == "__main__":
    unittest.main()
