"""Offline regression checks for the Qwen4 conversation replay."""
import contextlib
import hashlib
import io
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
    def replay(self, *, fresh=23, edited_hit=0, edited_code="70591", bad_counts=False):
        requests = []
        output = io.StringIO()

        def respond(body):
            request = json.loads(body)
            requests.append(request)
            index = len(requests) - 1
            reply = ("59318", "24193", "24220", "24247", "24274", "24301", "59318", edited_code)[index]
            cached = 37532 - fresh if index == 6 else edited_hit if index == 7 else 0
            return dict(choices=[dict(finish_reason="stop", message=dict(role="assistant", content=reply))],
                        timings=dict(cache_n=cached, prompt_n=37532-cached), usage=dict(prompt_tokens=37532+int(bad_counts)))

        with contextlib.redirect_stdout(output):
            REPLAY.burst("qwen4", respond, 64)
        return requests, [json.loads(line) for line in output.getvalue().splitlines()]

    def test_burst_replays_the_answer_and_changes_the_reference(self):
        requests, rows = self.replay()
        self.assertEqual(len(requests), 8)
        first = requests[0]["messages"]
        self.assertEqual(requests[6]["messages"][:2], first)
        self.assertEqual(requests[6]["messages"][2], dict(role="assistant", content="59318"))
        self.assertEqual(first[1]["content"].replace("59318", "70591"), requests[7]["messages"][1]["content"])
        self.assertEqual([r["spec"] for r in rows[1:6]], [f"side-{c}" for c in "MNOPQ"])
        self.assertEqual(rows[6]["fresh"], 23)
        for row in rows:
            self.assertEqual(set(row), {"spec", "prompt_tokens", "cached", "fresh", "seconds", "payload_sha256"})

    def test_burst_fails_closed(self):
        for error in (dict(fresh=65), dict(edited_hit=30000), dict(edited_code="59318"), dict(bad_counts=True)):
            with self.subTest(error=error), self.assertRaises(RuntimeError):
                self.replay(**error)

    def test_short_turns_cover_the_two_different_boundaries(self):
        for turn, index in [("last", -1), ("previous", -2)]:
            queries = list(REPLAY.short_prompts("q4", turn))
            self.assertEqual(len(queries), 18)
            self.assertEqual([i for i, (_, _, warm) in enumerate(queries) if not warm], [0, 6, 12])
            self.assertEqual(queries[8][1], "src/revised.py")
            self.assertEqual(queries[12][1], "src/moved.py")
            a, b = [json.loads(body)["messages"] for body, _, _ in queries[:2]]
            self.assertNotEqual(a.pop(index), b.pop(index))
            self.assertEqual(a, b)

    def test_short_turns_reject_wrong_paths_and_excess_reads(self):
        def replay(stale, fresh):
            expected = {data: path for data, path, _ in REPLAY.short_prompts("q4", "previous")}

            def post(body):
                path = "src/wrong" if stale else expected[body]
                tool = dict(function=dict(name="read", arguments=json.dumps({"path": path})))
                return dict(choices=[dict(finish_reason="tool_calls", message=dict(tool_calls=[tool]))],
                            timings=dict(cache_n=2000-fresh, prompt_n=fresh), usage=dict(prompt_tokens=2000))

            with contextlib.redirect_stdout(io.StringIO()):
                REPLAY.tool_branches("q4", post, "previous", 64)

        replay(False, 33)
        with self.assertRaises(RuntimeError):
            replay(True, 33)
        with self.assertRaises(RuntimeError):
            replay(False, 1500)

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
