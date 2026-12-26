#!/usr/bin/env python3
"""Exercise the Strix Halo server without loading weights. See docs/STRIX_MAINTENANCE.md."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import itertools
import json
from pathlib import Path
import re
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "terminal"
QWEN = "d71f9a5952a5189046d24ea5f4d9a9212bd3afaa38c2c4d2a670e1020f18702d"
FLASH = "6f0a25857de7fddeff3e8acf1cb9e3cc46305cdb96b4396fd3da04c110dd4c54"
FLASH_SOURCE = "d643f3e485723edc14c16d8d53af200aedc077af"
GLIMMER = "3f6789f7f641da516bd29ceb923b461996c5282ba0f403aa087c6a30a68d1c01"
NATIVE = "6bd448028c0390f40f7aa8a0514758ad1d42964c5b5d02669cad0ae947aa3791"
Q_SOURCE = "027fa4393a3d00d089a2e84ecd2ea1702274fc77"
G_SOURCE = "8be7a73e85d556ea2e3582a8a8f5421fbbf48f2a"
G52_SOURCE = "3dd34d9d1d9389c81460211bc4edb6700811d42b"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def qwen_manifest(root, name, source):
    """Reuse the original R2 profile. Only Flash-Next needs a different engine."""
    check(name in ("qwen4-q8-bf16", "flash-next-t2"), "unknown Qwen build")
    ref = root / "tools/tiercel/release" / (name + ".json")
    b = json.loads(ref.read_text(encoding="utf-8"))
    check(b["build"] == name and b["target"] == "gfx1151" and b["engine_source"] == Q_SOURCE,
          "unexpected R2 source profile")
    if name == "flash-next-t2":
        check(b["geometry"] == "flash_next" and b["launch"]["drafting"] == "dflash2"
              and b["launch"]["env"]["STRATA_LOOP_VHEAD_ORDER"] == "tiled",
              "unexpected two-pass Flash-Next profile")
        b.update(engine_source=FLASH_SOURCE, binary_sha256=FLASH)
    else:
        check(b["geometry"] == "q4_lite" and b["binary_sha256"] == QWEN, "unexpected Qwen4 profile")
    return dict(b, revision="r2.2", control_source=source)


def package(root, expected_source=None):
    """Check release identities. Check the external archive checksum before extracting it."""
    b = json.loads((root / "BUILD.json").read_text(encoding="utf-8"))
    revision, source = b["revision"], b["control_source"]
    check(re.fullmatch(r"[a-f0-9]{40}", source), "invalid Control revision")
    if expected_source is not None:
        check(source == expected_source, "unexpected Control revision")
    if revision == "r2.2":
        reference = qwen_manifest(root, b["build"], source)
        check(b == reference, "changed R2.2 profile")
        workers = [("strata", "binary_sha256", reference["binary_sha256"])]
    elif revision == "r2.1":
        check(b["build"] == "qwen4-q8-bf16" and b["geometry"] == "q4_lite"
              and b["target"] == "gfx1151" and b["engine_source"] == Q_SOURCE, "wrong Qwen4 build")
        workers = [("strata", "binary_sha256", QWEN)]
        reference = json.loads((root / "tools/tiercel/release/qwen4-q8-bf16.json").read_text(encoding="utf-8"))
        check(b == dict(reference, revision=revision, control_source=source), "changed Qwen4 R2 profile")
    elif revision in ("r5.2", "r5.3"):
        check(b["arch"] == "muse_glimmer" and b["gpu"] == "gfx1151" and b["source"] == source
              and b["engine_source"] == G52_SOURCE and b["prefill"] == "gfx1151-r5-native"
              and b["native_worker"] == "bin/strata-muse-glimmer" and b["default_precision"] == "native"
              and b["stage_global_kv"] is True and b["packed_split"] is False
              and b["prompt_lookup_default"] is False and "mixed_worker" not in b,
              "wrong native Glimmer build")
        check(set((root / "bin").glob("strata-muse-glimmer*")) == {root / b["native_worker"]},
              "This archive requires exactly one native worker")
        workers = [("strata-muse-glimmer", "binary_sha256", NATIVE)]
    elif revision == "r5.1":
        check(b["arch"] == "muse_glimmer" and b["gpu"] == "gfx1151" and b["source"] == source
              and b["engine_source"] == G_SOURCE and b["prefill"] == "gfx1151-r5-mixed"
              and b["default_precision"] == "mixed" and b["prompt_lookup_default"] is False,
              "wrong Glimmer R5 build")
        workers = [("strata-muse-glimmer", "binary_sha256", GLIMMER),
                   ("strata-muse-glimmer-native", "native_binary_sha256", NATIVE)]
    else:
        raise ValueError("unknown Strix Halo maintenance revision")
    for exe, field, sha in workers:
        check(b[field] == sha == digest(root / "bin" / exe), f"unexpected worker {exe}")
    check((root / "terminal/serve/fifo_lock.py").is_file(), "missing queue implementation")
    return {"revision": revision, "control": source, "workers": len(workers)}


XML = (
    '<service>\n  <parameter name="a">1</parameter>\n  <parameter name="b">2</parameter>\n</service>',
    '<configuration>\n  <parameter name="a">1</parameter>\n</configuration>',
    '<c><parameter>x</parameter></c>',
    '<example>\n<parameter=k>\nv\n</parameter>\n</example>',
    '<parameter name="a">1</parameter>',
    '<r>\n<parameter name="x"/>\n<parameter name="y">text</parameter>\n</r>',
    '<root><parameter name="a"><parameter name="b">1</parameter></parameter></root>',
    '<r>\n  <parameter name="α">δ</parameter>\n  <parameter name="β">ú</parameter>\n</r>',
)


def xml_cases():
    from serve.frontend import OutputParser

    props = {key: {"type": "string"} for key in ("path", "content")}
    tools = [{"name": "write", "parameters": {"type": "object", "properties": props}}]
    cases = streamed = 0
    flags = (False, True)
    for xml, reverse, recover, stream, chunk in itertools.product(XML, flags, flags, flags, (1, 7, 0)):
        args = [("content", xml), ("path", "s.xml")]
        if reverse:
            args.reverse()
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args)
        text = f"<tool_call>\n<function=write>\n{body}</function>\n</tool_call>"
        p = OutputParser(thinking=False, tools=tools, stream_tools=stream, recover=recover, declared_only=True)
        step = chunk or len(text)
        events = []
        for i in range(0, len(text), step):
            events.extend(p.feed(text[i:i + step]))
        events.extend(p.finish("stop"))
        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
        check(calls == [("write", dict(args))], f"XML case {cases} changed the file")
        if stream:
            data = "".join(e.text for e in events if e.kind == "tool_args")
            check(json.loads(data) == dict(args), f"XML stream {streamed} differs")
            streamed += 1
        cases += 1
    return {"completed": cases, "streamed_subset": streamed}


def glimmer_cases():
    from serve.muse_glimmer import OutputParser

    alternatives = [{"type": "string"}, {"type": "null"}]
    schemas = ({"type": "string"}, {"type": ["string", "null"]},
               {"oneOf": alternatives}, {"anyOf": alternatives})
    inputs = ("true", "false", "123", '{"team":"red"}', "[1,2]", "Brandys", "null")
    numeric = [("NaN", "number", "NaN"), ("1e999", "number", "1e999"),
               ("-Infinity", "number", "-Infinity"), ("[1,NaN,2]", "array", [1, "NaN", 2]),
               ('{"x":1e999,"z":12345678901234567895}', "object", {"x": "1e999", "z": 12345678901234567895}),
               ('{"y":[Infinity,0.5]}', "object", {"y": ["Infinity", 0.5]}),
               ("9007199254740993", "number", 9007199254740993)]
    cases = [(raw, schema, None if schema != schemas[0] and raw == "null" else raw)
             for raw, schema in itertools.product(inputs, schemas)]
    cases.extend((raw, {"type": kind}, expected) for raw, kind, expected in numeric)
    for raw, schema, expected in cases:
        tool = {"name": "write_note", "parameters": {"type": "object", "required": ["payload"],
                "properties": {"payload": schema}}}
        body = ('<atem:function_calls>\n<atem:invoke name="write_note">\n<atem:parameter name="payload">'
                + raw + '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        parts = [(" to=write_note", False), ("<|message|>", True), (body, False), ("<|eom|>", True)]
        for chunk, tokens in itertools.product((1, 3, 7, 4096), (False, True)):
            parser = OutputParser(tools=[tool], declared_only=True)
            events = []
            for part, special in (parts if tokens else [("".join(p for p, _ in parts), False)]):
                step = len(part) if special else chunk
                for pos in range(0, len(part), step):
                    piece = part[pos:pos + step]
                    events.extend(parser.feed_token(piece, is_special=special) if tokens else parser.feed(piece))
            events.extend(parser.finish("stop"))
            calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
            check(calls == [("write_note", {"payload": expected})]
                  and type(calls[0][1]["payload"]) is type(expected), f"changed {raw} for {schema}")
            json.dumps(calls, allow_nan=False)
    return {"text_cases": len(inputs) * len(schemas), "numeric_cases": len(numeric), "feeds_per_case": 8}


def service_checks(queue):
    from serve.frontend import ChatTemplate
    from serve.server import ByteTokenizer, MockEngine, QUEUE_BEAT_S, Service, serve

    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(CONTROL / "serve/chat_template.jinja"))
    httpd = serve(svc, host="127.0.0.1", port=0)
    streams = []
    try:
        for route, end in (("chat/completions", b"data: [DONE]\n\n"), ("messages", b"event: message_stop"),
                           ("responses", b"event: response.completed")):
            body = {"model": svc.model, "stream": True}
            if route == "responses":
                body.update(input="hi", max_output_tokens=32)
            else:
                body.update(messages=[{"role": "user", "content": "hi"}], max_tokens=32)
            conn = http.client.HTTPConnection(*httpd.server_address, timeout=15)
            try:
                conn.request("POST", "/v1/" + route, json.dumps(body), {"Content-Type": "application/json"})
                r = conn.getresponse()
                check(r.status == 200 and r.version == 11 and r.chunked, f"bad HTTP framing for {route}")
                check(r.getheader("Content-Type") == "text/event-stream; charset=utf-8", "missing UTF-8 header")
                check(end in r.read(), f"missing final event for {route}")
                streams.append(route)
            finally:
                conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    result = {"streams": streams}
    if not queue:
        return result

    # Six arrivals span the first keepalive of request 1. No GPU or existing server is used.
    check(QUEUE_BEAT_S == 10.0, "this replay assumes a ten-second queue interval")
    served, errors, pings = [], [], []

    class Engine(MockEngine):
        def generate(self, ids, *args, **kwargs):
            served.append(tok.decode(ids))
            yield from super().generate(ids, *args, **kwargs)

    svc = Service(Engine(tok, "ok"), tok, ChatTemplate(CONTROL / "serve/chat_template.jinja"))

    def run(name):
        try:
            for event, _ in svc.run(tok.encode(name), False, None, 8, {}, threading.Event()):
                if event == "ping":
                    pings.append(name)
        except Exception as exc:
            errors.append(str(exc))

    threads = []
    with svc.fifo:
        start = time.monotonic()
        for i, at in enumerate((0, 1.8, 4, 6, 9, 10.15), 1):
            time.sleep(max(0, start + at - time.monotonic()))
            threads.append(threading.Thread(target=run, args=(str(i),), daemon=True))
            threads[-1].start()
        time.sleep(0.65)
    for thread in threads:
        thread.join(10)
    check(not errors and "1" in pings and served == list("123456"), (errors, pings, served))
    result.update(queue_order=served, keepalives=pings)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true", help="check the unpacked maintenance binaries and metadata")
    parser.add_argument("--expected-source", help="full commit ID of the release tag")
    parser.add_argument("--identity-only", action="store_true", help="skip server tests, standard library only")
    parser.add_argument("--queue", action="store_true", help="also replay six staggered requests over eleven seconds")
    args = parser.parse_args()
    if args.identity_only and args.queue:
        parser.error("--queue needs the server checks")
    if (args.identity_only or args.expected_source) and not args.package:
        parser.error("use --package for archive checks")
    result = {}
    if args.package:
        result.update(package(ROOT, args.expected_source))
    if not args.identity_only:
        sys.path.insert(0, str(CONTROL))
        if result.get("revision") not in ("r5.1", "r5.2", "r5.3"):
            result["qwen4"] = xml_cases()
        if result.get("revision") not in ("r2.1", "r2.2"):
            result["glimmer"] = glimmer_cases()
        # Server logs go to the terminal, leaving one JSON document on stdout.
        with contextlib.redirect_stdout(sys.stderr):
            result["server"] = service_checks(args.queue)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
