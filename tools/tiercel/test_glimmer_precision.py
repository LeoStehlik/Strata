"""Verify the paired decision evidence and reject broken controls."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_precision as precision


class DecisionTests(unittest.TestCase):
    def test_paired_results(self):
        lines = precision.verify_precision()
        self.assertIn("native 60/72, mixed 53/72, native only 9, mixed only 2, both wrong 10", lines[1])
        self.assertIn("native 72/72, mixed 72/72", lines[2])

    def test_bad_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for p in precision.RECORDS.glob("*.json"):
                (root / p.name).write_bytes(p.read_bytes())
            path = root / "direct-mixed.json"
            original = path.read_text()
            for edit in (
                lambda d: d.update(binary=precision.NATIVE),
                lambda d: d.update(score=72),
                lambda d: d["runs"].pop(),
                lambda d: d["runs"][0].update(prompt=2000),
                lambda d: d["runs"][0].update(tokens=13),
                lambda d: d["runs"][0].update(answer="another wrong answer"),
                lambda d: d["runs"][0].update(finish="length"),
                lambda d: d["runs"][0].update(sha256="0" * 64),
                lambda d: d["runs"][0].update(answer="changed", expected="changed"),
            ):
                data = json.loads(original)
                edit(data)
                path.write_text(json.dumps(data))
                with self.subTest(edit=edit), self.assertRaises(ValueError):
                    precision.verify_precision(root)
