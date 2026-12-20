"""Offline regression checks for the split activation experiment."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_a4_report as report


class SplitResults(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(report.REPORT, self.root, dirs_exist_ok=True)

    def change(self, name, mutate):
        path = self.root / name
        obj = report.read(path)
        mutate(obj)
        path.write_text(json.dumps(obj))

    def test_receipts(self):
        result = report.verify(self.root)
        self.assertEqual(result["resumed"], 8)
        self.assertEqual(result["tail_exact_tokens"], 4031)
        self.assertEqual(result["prefill"]["8192-loaded"]["split"]["n"], 3)
        self.assertTrue(result["prefill"]["8137"]["matching_tokens"])
        self.assertFalse(result["prefill"]["8192"]["matching_tokens"])
        self.assertEqual(result["scores"]["prose"]["positions"], 8192)
        self.assertEqual(result["tasks"]["native"]["different_grades"], 5)
        self.assertEqual(result["tasks"]["direct"]["identical_outputs"], 21)

        self.assertEqual(result["screen"]["512_changed_initial"], 64)
        self.assertEqual(result["screen"]["512_changed_split"], 21)
        self.assertEqual(result["screen"]["native_split_identical_positions"], 1280)

    def test_wrong_native_reference(self):
        path = self.root / "scores/screen.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["reference_sha256"] = "9" * 64
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "screen reference changed"):
            report.verify(self.root)

    def test_changed_native_split(self):
        path = self.root / "scores/native-split.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]["candidate_sha256"] = "8" * 64
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "native split changed scores"):
            report.verify(self.root)

    def test_calibration(self):
        path = report.ROOT / "engine/src/muse_glimmer/a4/calibration.hpp"
        code = path.read_text().split("calibration = {", 1)[1].split("}", 1)[0]
        ids = list(map(int, re.findall(r"\d+", code)))
        expected = report.read(self.root / "scores/inputs.json")[0]
        self.assertEqual(expected["name"], "calibration")
        self.assertEqual(hashlib.sha256(struct.pack("<512I", *ids)).hexdigest(), expected["sha256"])

    def test_bad_rate(self):
        self.change("speed/split-a.json", lambda j: j["runs"][0].update(prefill_tps=1300))
        with self.assertRaisesRegex(ValueError, "inconsistent prefill_tps"):
            report.verify(self.root)

    def test_wrong_executable(self):
        self.change("speed/r2-loaded.json", lambda j: j.update(binary_sha256=report.DIGESTS["tail"]))
        with self.assertRaisesRegex(ValueError, "wrong executable"):
            report.verify(self.root)

    def test_spill(self):
        self.change("isa/split.json", lambda j: j["kernels"][0].update(scratch_ops=1))
        with self.assertRaisesRegex(ValueError, "spill"):
            report.verify(self.root)

    def test_replay_drift(self):
        self.change("speed/replay.json", lambda j: j["runs"][2].update(sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "mismatched sha256"):
            report.verify(self.root)

    def test_prompt_substitution(self):
        self.change("tasks/split-native-0.json", lambda j: j["runs"][0].update(prompt_sha256="a" * 64))
        with self.assertRaisesRegex(ValueError, "mismatched prompt_sha256"):
            report.verify(self.root)

    def test_score_subset(self):
        path = self.root / "scores/prose.jsonl"
        path.write_text(path.read_text().split("\n", 1)[1])
        with self.assertRaisesRegex(ValueError, "wrong fixture count"):
            report.verify(self.root)

    def test_warm_reported_as_cold(self):
        self.change("speed/split-b.json", lambda j: j["runs"][0].update(fresh=0, reused=8192))
        with self.assertRaisesRegex(ValueError, "incorrect cold"):
            report.verify(self.root)


if __name__ == "__main__":
    unittest.main()
