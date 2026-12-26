#!/usr/bin/env python3
"""Check the installed server and runtime using fixed replies on loopback. No model or GPU required."""
import contextlib
import http.client
import itertools
import json
from pathlib import Path
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def orders(json_mode):
    from serve import responses
    from serve.frontend import Event, ToolCall

    total = ordered = deltas = timely = 0
    for announced, finish in itertools.product((True, False), ("stop", "length")):
        for size in range(1, 7):
            for sequence in itertools.product("tc", repeat=size):
                if "c" not in sequence:
                    continue
                asm = responses.Assembler({"input": "test"}, "model", 10, {}, False, json_mode=json_mode)
                events = asm.start()
                expected = []
                called = False
                for pos, op in enumerate(sequence):
                    label = op + str(pos)
                    if op == "c":
                        tool = ToolCall("report", {}, id=label)
                        if announced:
                            events += asm.feed(Event("tool_start", call=tool))
                            events += asm.feed(Event("tool_args", text="{}", call=tool))
                        events += asm.feed(Event("tool_call", call=tool))
                        expected.append(label)
                        called = True
                    else:
                        part = asm.feed(Event("content", label))
                        if called:
                            deltas += 1
                            timely += any(e["type"] == "response.output_text.delta" and e["delta"] == label
                                          for e in part)
                        events += part
                        if expected and expected[-1].startswith("t"):
                            expected[-1] += label
                        else:
                            expected.append(label)
                events += asm.finish({"finish": finish, "completion_tokens": size})
                output = responses.collect(events)["output"]
                actual = [item["call_id"] if item["type"] == "function_call" else item["content"][0]["text"]
                          for item in output]
                total += 1
                ordered += actual == expected
    return dict(total=total, ordered=ordered, deltas=deltas, immediate=timely)


def contracts():
    from serve import frontend, server, structured

    spec = {"name": "decision", "strict": True,
            "schema": {"type": "object", "properties": {"outcome": {"type": "string", "enum": ["merge", "hold"]}},
                       "required": ["outcome"], "additionalProperties": False}}
    replies = ('{"outcome":"hold"}', '{"outcome":3}', '{}', '{"outcome":"neither"}',
               '{"outcome":"hold","note":"h"}', '{"outcome":')
    tok = server.ByteTokenizer()
    svc = server.Service(server.MockEngine(tok, "ok", max_context=16384), tok,
                         frontend.ChatTemplate(Path(frontend.__file__).parent / "chat_template.jinja"))
    httpd = server.serve(svc, host="127.0.0.1", port=0)

    def send(path, body, expected, *, status_only=False):
        conn = http.client.HTTPConnection(*httpd.server_address, timeout=15)
        try:
            conn.request("POST", "/v1/" + path, json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
            if response.status == 502 and b"structured_output_failed" not in raw:
                raise ValueError("unexpected upstream error")
            if status_only:
                return response.status
            if response.status == 200 and body.get("stream"):
                records = [line.partition(b":")[2].strip() for line in raw.splitlines() if line.startswith(b"data:")]
                events = [json.loads(data) for data in records if data != b"[DONE]"]
                if path == "responses":
                    text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
                    terminal = events[-1]["type"]
                    failed = terminal == "response.failed"
                    if terminal not in ("response.failed", "response.completed"):
                        raise ValueError(f"unexpected last event {terminal}")
                else:
                    if not records or records[-1] != b"[DONE]":
                        raise ValueError("truncated chat stream")
                    text = "".join(p["delta"].get("content") or "" for e in events for p in e.get("choices", []))
                    failed = any("error" in event for event in events)
                if failed:
                    if text or b"structured_output_failed" not in raw:
                        raise ValueError("failed stream returned text or the wrong error")
                    return "rejected"
                if text != expected:
                    raise ValueError("missing or incorrect streamed answer")
                return "delivered"
            if response.status == 200 and not body.get("stream"):
                reply = json.loads(raw)
                if path == "responses":
                    text = "".join(c["text"] for item in reply["output"] if item["type"] == "message"
                                   for c in item["content"] if c["type"] == "output_text")
                else:
                    text = reply["choices"][0]["message"]["content"]
                if text != expected:
                    raise ValueError("the returned text differs from the scripted answer")
            return response.status
        finally:
            conn.close()

    result = {}
    try:
        for route, request in (
            ("chat/completions", {"messages": [{"role": "user", "content": "Choose."}], "reasoning_effort": "none",
                                  "response_format": {"type": "json_schema", "json_schema": spec}}),
            ("responses", {"input": "Choose.", "reasoning": {"effort": "none"},
                           "text": {"format": {"type": "json_schema", **spec}}}),
        ):
            statuses = []
            for answer in replies:
                svc.engine = server.MockEngine(tok, answer, max_context=16384)
                statuses.append(send(route, request, answer))
            streamed = []
            for answer in replies[:2]:
                svc.engine = server.MockEngine(tok, answer, max_context=16384)
                streamed.append(send(route, dict(request, stream=True), answer))
            svc.engine = server.MockEngine(tok, replies[0], max_context=16384)
            with mock.patch.object(structured, "_jsonschema", False):
                missing = [send(route, dict(request, stream=stream), replies[0], status_only=True)
                           for stream in (False, True)]
            result[route] = dict(status=statuses, streamed=streamed, strict_without_validator=missing)
    finally:
        httpd.shutdown()
        httpd.server_close()
    return result


def cold_controls():
    from serve.server import StrataEngine
    result = []
    for sampling in ({}, {"cache_prompt": True}, {"cache_prompt": False},
                     {"strata_checkpoint": False}, {"strata_checkpoint": False, "cache_prompt": False}):
        keys = StrataEngine.sampling_keys(dict(sampling, _muse_images=())).split()
        result.append([k for k in keys if k.startswith(("cache_prompt=", "ckpt="))])
    return result


def measure():
    with contextlib.redirect_stdout(sys.stderr):
        return dict(json_tools=orders(True), plain_tools=orders(False), schemas=contracts(), glimmer=cold_controls())


def verify(result):
    for name in ("json_tools", "plain_tools"):
        if result[name] != {"total": 480, "ordered": 480, "deltas": 804, "immediate": 804}:
            raise ValueError(f"{name} text order or timing changed")
    for route in ("chat/completions", "responses"):
        expected = dict(status=[200] + [502] * 5, streamed=["delivered", "rejected"],
                        strict_without_validator=[400, 400])
        if result["schemas"][route] != expected:
            raise ValueError(f"{route} validation failed. Install terminal/requirements.txt in this environment.")
    if result["glimmer"] != [[], [], ["cache_prompt=0"], ["ckpt=0"], ["cache_prompt=0", "ckpt=0"]]:
        raise ValueError("incorrect Glimmer cache flags")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "terminal"))
    data = measure()
    print(json.dumps(data, indent=2))
    try:
        verify(data)
    except ValueError as exc:
        sys.exit(str(exc))
