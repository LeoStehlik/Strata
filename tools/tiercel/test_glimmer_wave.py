"""Offline checks for the attention measurements and the tool harness."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_a4_report as report
from glimmer_a4_check import native_events
from glimmer_tool_check import CASES, tool_sample


class ByteTokenizer:
    """Encode short ordinary strings as UTF-8 bytes between real control IDs."""

    @staticmethod
    def decode(ids):
        return bytes(ids).decode()


class CompletionTests(unittest.TestCase):
    @staticmethod
    def parse(finish, terminal=200008, value="000725"):
        ids = [
            200022,
            *b"assistant to=read_file",
            200023,
            *(
                '<atem:function_calls>\n<atem:invoke name="read_file">\n'
                f'<atem:parameter name="key">{value}</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ).encode(),
        ]
        if terminal is not None:
            ids.append(terminal)
        tools = [
            {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
            }
        ]
        return native_events(ByteTokenizer(), ids, finish, tools)

    def test_native_end_keeps_the_call_and_leading_zeroes(self):
        for terminal in (200001, 200008):
            events, missed = self.parse("eos", terminal)
            self.assertEqual(missed, 0)
            self.assertEqual(
                [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                [("read_file", {"key": "000725"})],
            )

    def test_truncation_or_interruption_cannot_complete_a_call(self):
        for finish, terminal in (
            ("eos", None),
            ("length", None),
            ("stop", None),
            ("length", 200008),
            ("cancel", 200001),
        ):
            events, missed = self.parse(finish, terminal)
            self.assertEqual(missed, 1)
            self.assertFalse(any(e.kind == "tool_call" for e in events))

    def test_inventory(self):
        for count, index, code in CASES:
            text, expected = tool_sample(count, index)
            self.assertNotIn(code, text)
            line = [x for x in text.splitlines() if x.startswith(f"A{index:04} | ")]
            self.assertEqual(len(line), 1)
            _, category, key = line[0].split(" | ")
            self.assertRegex(key, r"^0[0-9]{5}$")
            self.assertEqual(expected, {"name": "read_" + category, "arguments": {"key": key}})


class WaveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(report.REPORT, self.root, dirs_exist_ok=True)

    def mutate(self, name, index, changes):
        path = self.root / "wave" / name
        obj = report.read(path)
        obj["runs"][index].update(changes)
        path.write_text(json.dumps(obj))

    def test_native_and_mixed_comparisons(self):
        wave = report.verify(self.root)["wave"]
        self.assertEqual(wave["full"]["requests"], 58)
        self.assertEqual(wave["full"]["identical_tokens"], 1727)
        self.assertEqual(wave["full"]["resumed"], 8)
        self.assertEqual(wave["full"]["timings"]["65536"]["n"], 2)
        self.assertEqual(wave["tool_trials"]["r2"]["score"], 8)
        self.assertEqual(wave["tool_trials"]["split"]["score"], 8)
        self.assertEqual(wave["attention"]["63488/0"]["wins"], 10)

    def test_mixed_unrelated_answer(self):
        self.mutate("speed.json", 0, {"sha256": "7" * 64})
        with self.assertRaisesRegex(ValueError, "mismatched sha256"):
            report.verify(self.root)

    def test_unpaired_timing(self):
        p = self.root / "wave" / "attention.tsv"
        rows = p.read_text().splitlines()
        rows[0], rows[1] = rows[1], rows[0]
        p.write_text("\n".join(rows))
        with self.assertRaisesRegex(ValueError, "pairing"):
            report.verify(self.root)

    def test_correct_label_but_wrong_key(self):
        self.mutate(
            "tools-split.json",
            0,
            {"calls": [{"name": "read_file", "arguments": {"key": 66591}}]},
        )
        with self.assertRaisesRegex(ValueError, "wrong tool call"):
            report.verify(self.root)

    def test_replay_content_changed(self):
        self.mutate("tools-r2.json", 3, {"content_hash": "0" * 64})
        with self.assertRaisesRegex(ValueError, "returned code"):
            report.verify(self.root)

    def test_interrupted_tool_result(self):
        self.mutate("tools-r2.json", 3, {"finish": "stop"})
        with self.assertRaisesRegex(ValueError, "incomplete tool"):
            report.verify(self.root)

    def test_partial_tool_prefix(self):
        trial = report.read(self.root / "wave/tools-split.json")["runs"][1]
        self.mutate(
            "tools-split.json",
            1,
            {
                "fresh": trial["prompt"],
                "reused": 0,
                "prefill_tps": round(1000 * trial["prompt"] / trial["prompt_ms"], 2),
            },
        )
        with self.assertRaisesRegex(ValueError, "wrong tool prompt reuse"):
            report.verify(self.root)

    def test_failed_replay_marked_as_match(self):
        self.mutate("replay.json", 2, {"cold_match": False})
        with self.assertRaisesRegex(ValueError, "incorrect replay"):
            report.verify(self.root)

    def test_metadata_from_a_different_process(self):
        path = self.root / "wave/warmed.json"
        obj = report.read(path)
        obj["load_s"] += 1
        path.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError, "inconsistent wave worker"):
            report.verify(self.root)

    def test_unexpected_mixed_profile_in_reference(self):
        path = self.root / "wave/tools-r2.json"
        obj = report.read(path)
        obj["info"] += " experimental_a4=hybrid"
        path.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError, "unexpected profile"):
            report.verify(self.root)

    def test_tail_choices_are_scored_on_the_same_positions(self):
        sweeps = report.verify(self.root)["sweep"]
        self.assertEqual(len(sweeps["sensitivity"]), 22)
        self.assertEqual(sweeps["sensitivity"]["0"]["matched"], 1903)
        tails = sweeps["tails"]
        self.assertEqual(len(tails), 7)
        self.assertEqual(tails["0-256"]["matched"], 1955)
        self.assertEqual(tails["0-2048"]["matched"], 1956)
        self.assertEqual(tails["0-256"]["confident_matched"], 1253)
        self.assertEqual(tails["0-2048"]["confident_matched"], 1252)

    def test_other_precision_reference_rejected(self):
        path = self.root / "sweep/tails.tsv"
        lines = path.read_text().splitlines()
        variant, ms, row = lines[1].split(maxsplit=2)
        data = json.loads(row)
        data["reference_sha256"] = "0" * 64
        lines[1] = f"{variant} {ms} {json.dumps(data)}"
        path.write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError, "precision control changed"):
            report.verify(self.root)

    def test_unpaired_layer_variant_rejected(self):
        path = self.root / "sweep/sensitivity.tsv"
        lines = path.read_text().splitlines()
        lines[4] = lines[5]
        path.write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError, "mismatched precision"):
            report.verify(self.root)


if __name__ == "__main__":
    unittest.main()
