"""#1619: a request waiting for the single request turn sends keep-alive comments (a client with a stream idle
timeout must not abort a healthy queued request), and one cancelled while queued leaves without taking the turn.
#4271, #9922: the turn goes to the request that came first, also after its wait ran out for a keep-alive.

    python -m unittest serve.test_queue_keepalive -v
"""
import http.client
import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve.fifo_lock import FifoLock
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]


class QueueKeepAlive(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        p = mock.patch.object(server, "QUEUE_BEAT_S", 0.1)
        p.start()
        self.addCleanup(p.stop)

    def test_a_queued_stream_gets_keep_alives_then_its_answer(self):
        self.svc.fifo.acquire()                           # another request holds the turn
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        self.addCleanup(c.close)
        body = {"stream": True, "messages": [{"role": "user", "content": "hi"}]}
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        seen = b""
        t0 = time.monotonic()
        while seen.count(b": keep-alive") < 2 and time.monotonic() - t0 < 5:
            seen += r.readline()  # Keep chunk decoding in HTTPResponse for both the pings and the answer.
        self.assertGreaterEqual(seen.count(b": keep-alive"), 2, seen)
        self.assertEqual(self.svc.status["queued"], 1)
        self.svc.fifo.release()
        rest = r.read()
        self.assertIn(b"[DONE]", rest)
        self.assertIn(b'"finish_reason": "stop"', rest)     # the answer ran once the turn was free
        self.assertEqual(self.svc.status["queued"], 0)

    def test_a_request_cancelled_while_queued_never_takes_the_turn(self):
        self.svc.fifo.acquire()
        self.addCleanup(self.svc.fifo.release)
        cancel = threading.Event()
        ids = self.svc.tok.encode("hi")
        run = self.svc.run(ids, False, None, 8, {}, cancel)
        first = next(run)
        self.assertEqual(first, ("ping", None))
        self.assertEqual(self.svc.status["queued"], 1)
        cancel.set()
        rest = list(run)
        self.assertEqual([k for k, _ in rest], ["done"])
        self.assertEqual(rest[0][1]["finish"], "cancel")
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertTrue(self.svc.fifo.locked())            # still the other request's: we never held it

    def test_closing_a_queued_request_is_no_longer_queued(self):
        self.svc.fifo.acquire()
        self.addCleanup(self.svc.fifo.release)
        run = self.svc.run(self.svc.tok.encode("hi"), False, None, 8, {}, threading.Event())
        next(run)
        run.close()
        self.assertEqual(self.svc.status["queued"], 0)


class ArrivalOrder(unittest.TestCase):
    def test_the_turn_goes_to_the_request_that_waited_longest(self):
        tok, served = ByteTokenizer(), []

        class Engine(MockEngine):
            def generate(self, ids, *args, **kwargs):
                served.append(tok.decode(ids))
                yield from super().generate(ids, *args, **kwargs)

        svc = Service(Engine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

        def text(name, cancel):
            list(svc.run(tok.encode(name), False, None, 8, {}, cancel))

        def picture(name, cancel):
            with svc._turn(cancel):
                served.append(name)

        asked = ["text 1", "text 2", "picture 1", "text 3", "text 4", "picture 2", "text 5", "text 6"]
        # Expire the first two attempts of each request with the engine held. Rejoin
        # in reverse order to make a reset timestamp fail without relying on sleeps.
        expired = {n: threading.Event() for n in asked}
        resume = {n: threading.Event() for n in asked}
        joined = {n: threading.Event() for n in asked}
        attempts = dict.fromkeys(asked, 0)

        class RetriedTurn(FifoLock):
            def acquire(self, blocking=True, timeout=-1, since=None):
                name = threading.current_thread().name
                if name not in attempts:
                    return super().acquire(blocking, timeout, since)
                attempts[name] += 1
                if attempts[name] <= 2:
                    return super().acquire(timeout=0, since=since)
                expired[name].set()
                if not resume[name].wait(10):
                    raise AssertionError("retry never allowed")
                with self._changed:
                    joined[name].set()  # release() can only enter after we start waiting
                    return super().acquire(timeout=10, since=since)

        svc.fifo = RetriedTurn()
        threads = []
        with svc.fifo:
            for name in asked:
                threads.append(threading.Thread(target=picture if "picture" in name else text, name=name,
                                                args=(name, threading.Event()), daemon=True))
                threads[-1].start()
                self.assertTrue(expired[name].wait(10))
            for name in reversed(asked):
                resume[name].set()
                self.assertTrue(joined[name].wait(10))
        for t in threads:
            t.join(10)
            self.assertFalse(t.is_alive())
        self.assertEqual(served, asked)

    def test_one_that_is_away_or_gone_holds_nobody_up(self):
        turn = FifoLock()
        first = time.perf_counter()
        turn.acquire()
        self.assertFalse(turn.acquire(timeout=0.01, since=first))
        turn.release()                                      # the first one is away now: sending its keep-alive, or gone
        self.assertTrue(turn.acquire(timeout=0))


if __name__ == "__main__":
    unittest.main()
