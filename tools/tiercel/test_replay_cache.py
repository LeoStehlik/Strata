"""Offline regression checks for the Qwen4 conversation replay."""
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location("replay_cache", Path(__file__).with_name("replay_cache.py"))
REPLAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPLAY)


def events(code="73481", cached=99):
    def event(data):
        return b"data: " + json.dumps(data).encode() + b"\n"
    return [event({"choices": [{"delta": {"role": "assistant"}}]}),
            event({"choices": [{"delta": {"content": code[:2]}}]}),
            event({"choices": [{"delta": {"content": code[2:]}}]}),
            event({"timings": {"cache_n": cached, "prompt_n": 1}}),
            event({"usage": {"prompt_tokens": 100}}), b"data: [DONE]\n"]


class CacheReplay(unittest.TestCase):
    def test_follow_up_only_appends(self):
        for code, size in REPLAY.THREADS:
            history = []
            for visit in (0, 1, 2):
                req = json.loads(REPLAY.payload("qwen4", code, size, visit))
                new = req["messages"]
                self.assertEqual(len(new), 2 * visit + 1)
                self.assertEqual(new[:len(history)], history)
                self.assertEqual(new[0]["content"].count("Shipment "), size)
                self.assertEqual(new[-1]["role"], "user")
                if visit:
                    self.assertEqual(new[-2], {"role": "assistant", "content": code})
                history = new

    def test_successful_stream(self):
        result = REPLAY.measure(events(), "73481", 0)
        self.assertEqual([result["cached"], result["fresh"]], [99, 1])
        self.assertEqual(result["answer_sha256"], hashlib.sha256(b"73481").hexdigest())

    def test_reject_stale_answer_and_partial_streams(self):
        for bad in (events("52136"), events(cached=101), events()[:-1], events()[:3] + events()[-1:],
                    [b'data: {"error": "failed"}\n']):
            with self.assertRaises(RuntimeError):
                REPLAY.measure(bad, "73481", 0)


if __name__ == "__main__":
    unittest.main()
