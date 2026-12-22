"""Offline checks for the cross-build Glimmer replay."""
import contextlib
import copy
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_replay_check as replay
from glimmer_check import Worker


class ReplayTests(unittest.TestCase):
    def setUp(self):
        row = dict(label="cold", request={"cap": 64, "stop": None}, prompt=8192,
                   prompt_sha256="input", fresh=8192, reused=0, finish="eos",
                   tokens=20, sha256="output")
        self.base = dict(passed=True, suite="source", date_in_template="date", source="fixture",
                         profile="all", context=131072, runs=[row], binary_sha256="A")

    def test_six_station_records(self):
        size = 260656
        encode = lambda x: list(x.encode("ascii"))
        prompt = replay.retrieval_prompt(size, encode, encode, [32] * size)
        self.assertEqual(len(prompt), size)
        text = bytes(prompt).decode()
        for depth, (name, code) in zip(replay.DEPTHS, replay.STATIONS):
            self.assertTrue(text[size * depth // 100:].startswith(
                f"\n// OBSERVATORY RECORD. Station {name} has code {code}."))
            self.assertEqual(text.count(code), 1)
        with self.assertRaises(RuntimeError):
            replay.retrieval_prompt(size, encode, encode, [32] * (size // 2))
        good = "172633 834127 259844 481926 614573 935712"
        self.assertEqual(replay.retrieval_score(good), 6)
        self.assertEqual(replay.retrieval_score(good.replace("259844", "000000")), 5)
        self.assertEqual(replay.retrieval_score(good + " 123456"), 0)
        self.assertEqual(replay.retrieval_score(" ".join(reversed(good.split()))), 0)

    def test_comparison(self):
        trial = dict(self.base, binary_sha256="B")
        self.assertEqual(replay.compare(self.base, trial), 20)
        for key in ("context", "profile", "date_in_template", "suite", "source", "runs"):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                replay.compare(self.base, dict(trial, **{key: []}))
        for key in self.base["runs"][0]:
            edited = copy.deepcopy(trial)
            edited["runs"][0][key] = -1
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                replay.compare(self.base, edited)
        with self.assertRaises(RuntimeError):
            replay.compare(dict(self.base, passed=False), trial)

    def test_cancelled_batch_is_not_a_scored_answer(self):
        row = self.base["runs"][0]
        row.update(finish="stop", request={"cap": 512, "stop": 17})
        trial = copy.deepcopy(self.base)
        trial["runs"][0].update(tokens=23, sha256="other")
        self.assertEqual(replay.compare(self.base, trial), 0)
        trial["runs"][0].update(finish="length")
        with self.assertRaises(RuntimeError):
            replay.compare(self.base, trial)

    def test_pressure_can_change_reuse_but_must_preserve_outputs(self):
        self.base["suite"] = "pressure"
        trial = copy.deepcopy(self.base)
        trial["runs"][0].update(fresh=0, reused=8192)
        self.assertEqual(replay.compare(self.base, trial), 20)
        trial["runs"][0]["sha256"] = "other"
        with self.assertRaises(RuntimeError):
            replay.compare(self.base, trial)

    def test_budget_override_is_specific_to_pressure(self):
        for suite, budget in (("source", "640"), ("pressure", "0"), ("pressure", "-1")):
            args = ["replay", "--model", ".", "--exe", ".", "--suite", suite,
                    "--pressure-mib", budget, "--out", "never-written.json"]
            error = io.StringIO()
            with (self.subTest(suite=suite, budget=budget), patch.object(sys, "argv", args),
                  contextlib.redirect_stderr(error), self.assertRaises(SystemExit)):
                replay.main()
            self.assertIn("--pressure-mib needs", error.getvalue())

    def test_request_counters(self):
        w = Worker([], {"runs": []})
        emitted = []
        w.send = emitted.append
        seq = iter(["T 1", "T 2", "T 3",
                    "DONE 3 2 3.5 1.5 stop 2 4 2 0 0 0 0 0 0 0 chunk=2048 lookup_offered=3 lookup_accepted=1"])
        w.line = lambda: next(seq)
        tokens, n = w.run("cancel", [77, 42], 100, stop_after=2)
        self.assertEqual((tokens, n), ([1, 2, 3], 2))
        self.assertEqual(emitted[1:], ["STOP"])
        row = w.report["runs"][0]
        self.assertEqual((row["lookup_offered"], row["lookup_accepted"]), (3, 1))

    def test_cache_events_have_one_record_per_turn(self):
        log = "unrelated\nmuse: cache entries=1 bytes=345 evictions=2\n"
        rows = [{}]
        replay.attach_sizes(rows, log)
        self.assertEqual(rows[0], {"entries": 1, "cache_bytes": 345, "evictions": 2})
        for bad in (log + log, "", log.replace("345", "-1")):
            with self.assertRaises(RuntimeError):
                replay.attach_sizes(rows, bad)


if __name__ == "__main__":
    unittest.main()
