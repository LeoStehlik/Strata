#!/usr/bin/env python3
"""Exercise the local Glimmer server over the authenticated public APIs."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import time
from urllib import error, request

from glimmer import MODEL_ID


def prompt_counts(usage):
    if "prompt_tokens" in usage:
        return usage["prompt_tokens"], usage.get("prompt_tokens_details", {}).get("cached_tokens")
    # Messages reports three disjoint buckets. Reporting input_tokens alone
    # would make an entire newly cached prompt look like one token.
    read = usage.get("cache_read_input_tokens", 0)
    return usage["input_tokens"] + usage.get("cache_creation_input_tokens", 0) + read, read


class Client:
    def __init__(self, port, key):
        self.url = f"http://127.0.0.1:{port}"
        self.key = key
        self.rows = []

    def open(self, path, body=None, auth=True):
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + self.key
        data = json.dumps(body).encode() if body is not None else None
        return request.urlopen(request.Request(self.url + path, headers=headers, data=data), timeout=300)

    def verify_endpoint(self):
        with self.open("/health", auth=False) as response:
            meta = json.load(response)
            expect(meta.get("model") == MODEL_ID and meta.get("family") == "muse_glimmer",
                   "refusing to test another model")
        try:
            self.open("/v1/models", auth=False).close()
        except error.HTTPError as ex:
            expect(ex.code in (401, 403), "unexpected unauthenticated status")
        else:
            raise RuntimeError("API did not require a key")
        with self.open("/v1/models") as response:
            expect(any(row["id"] == MODEL_ID for row in json.load(response)["data"]), "missing model")
        return meta

    def send(self, label, messages, *, path="/v1/chat/completions", **kw):
        payload = {"model": MODEL_ID, "max_tokens": 1536, "temperature": 0, "messages": messages, **kw}
        t = time.monotonic()
        text, first, final, usage, calls = [], None, None, {}, []
        with self.open(path, payload) as response:
            if path == "/v1/messages":
                res = json.load(response)
                text = [c["text"] for c in res["content"] if c.get("type") == "text"]
                final = res["stop_reason"]
                usage = res["usage"]
            elif payload.get("stream"):
                ended = False
                for raw in response:
                    if not raw.startswith(b"data:"):
                        continue
                    data = raw.split(b":", 1)[1].strip()
                    if data == b"[DONE]":
                        ended = True
                        break
                    record = json.loads(data)
                    usage = record.get("usage") or usage
                    for part in record.get("choices", []):
                        final = part.get("finish_reason") or final
                        fragment = part.get("delta", {}).get("content")
                        if fragment:
                            if first is None:
                                first = round(time.monotonic() - t, 3)
                            text.append(fragment)
                expect(ended, "truncated event stream")
            else:
                res = json.load(response)
                choice = res["choices"][0]
                msg = choice["message"]
                text = [msg.get("content") or ""]
                final, calls, usage = choice["finish_reason"], msg.get("tool_calls") or [], res["usage"]
        elapsed = round(time.monotonic() - t, 3)
        prompt, cached = prompt_counts(usage)
        row = dict(label=label, wall_s=elapsed, first_content_s=first, finish=final,
                   prompt_tokens=prompt, cached_tokens=cached,
                   generated_tokens=usage.get("completion_tokens", usage.get("output_tokens")))
        self.rows.append(row)
        print(json.dumps(row), flush=True)
        return "".join(text).strip(), calls, row


def expect(ok, message):
    if not ok:
        raise RuntimeError(message)


def user(content):
    return [{"role": "user", "content": content}]


def card(color):
    from PIL import Image, ImageDraw
    # Synthetic test input. The two images have identical dimensions and prompt IDs.
    im = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(im).rectangle((48, 48, 399, 399), fill=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return user([{"type": "image_url", "image_url": {"url": url}},
                 {"type": "text", "text": "Which colour is the square, red or blue? Answer with one word."}])


def exercise(client):
    meta = client.verify_endpoint()
    stream = {"stream": True, "stream_options": {"include_usage": True}}
    text, _, row = client.send("stream", user("What is 23 times 17? Return only the number."), **stream)
    expect(text == "391" and row["finish"] == "stop", "streamed arithmetic failed")
    tool = {"type": "function", "function": {"name": "lookup_print", "description": "Look up a print by its plate.",
            "parameters": {"type": "object", "properties": {"plate": {"type": "integer"}},
                           "required": ["plate"], "additionalProperties": False}}}
    for named in (True, False):
        name = "forced" if named else "automatic"
        first = user("Call lookup_print with plate 17. When the result comes back, reply with only its catalogue code.")
        mode = {"type": "function", "function": {"name": "lookup_print"}} if named else "auto"
        _, calls, row = client.send(name, first, tools=[tool], tool_choice=mode)
        expect(row["finish"] == "tool_calls" and len(calls) == 1, "expected exactly one tool call")
        f = calls[0]["function"]
        expect(f["name"] == "lookup_print" and json.loads(f["arguments"]) == {"plate": 17},
               "tool name or typed arguments differ")
        code = "DART-4617" if named else "ROCK-8517"
        history = first + [{"role": "assistant", "content": None, "tool_calls": calls},
                           {"role": "tool", "tool_call_id": calls[0]["id"],
                            "content": json.dumps({"catalogue_code": code})}]
        text, calls, row = client.send(name + "_result", history, tools=[tool])
        expect(text == code and not calls, "the tool result did not reach the answer")
    # The model once tried to call read.read in OpenCode. Supply two real
    # options and exercise both recipient selection and a forced ATEM opener.
    actions = [{"type": "function", "function": {"name": name, "description": desc,
                "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}},
                               "required": ["filePath"], "additionalProperties": False}}}
               for name, desc in (("read", "Read a file."), ("edit", "Edit a file."))]
    for mode in ("auto", "required"):
        _, calls, row = client.send("choose_read_" + mode,
                                    user("Use the read tool on inventory.py using exactly this relative name. Do not edit."),
                                    tools=actions, tool_choice=mode)
        expect(row["finish"] == "tool_calls" and len(calls) == 1, "expected exactly one file tool call")
        f = calls[0]["function"]
        expect(f["name"] == "read" and json.loads(f["arguments"]) == {"filePath": "inventory.py"},
               "wrong file action or arguments")
    text, _, row = client.send("messages", user("Reply with only the word HORIZON."), path="/v1/messages")
    expect(text == "HORIZON" and row["prompt_tokens"] > 1, "Anthropic Messages response differs")
    if meta["images"]:
        for color, label in (("red", "red"), ("blue", "blue"), ("red", "red_return")):
            text, _, row = client.send(label, card(color), **stream)
            expect(text.strip(".").lower() == color, "wrong image answer")
            if label == "blue":
                expect(row["cached_tokens"] == 0, "different pixels reused the same image state")
            elif label == "red_return":
                expect(row["cached_tokens"] == row["prompt_tokens"] and row["cached_tokens"],
                       "the original image state was not reused")


def long_reuse(client, followup_max_tokens=1536):
    """Two conversations with the same long tail and different facts up front."""
    stream = {"stream": True, "stream_options": {"include_usage": True}}
    filler = " Grey stone and a quiet sea." * 2700

    def document(answer):
        return user(f"The only active project is {answer}. Keep this one word until the end. "
                    "Below is a collection of unimportant notes." + filler +
                    "\nWhat is the active project? Only the single word in uppercase.")

    def ask(name, messages, expected, max_tokens=1536):
        text, calls, row = client.send(name, messages, max_tokens=max_tokens, **stream)
        row["max_tokens"] = max_tokens
        row["correct"] = text == expected and row["finish"] == "stop" and not calls
        expect(row["correct"], name + " answer differs")
        return row

    a, b = document("ORANGE"), document("PURPLE")
    cold, other = ask("long_A", a, "ORANGE"), ask("long_B", b, "PURPLE")
    warm = ask("long_A_parked", a, "ORANGE")
    extra = a + [{"role": "assistant", "content": "ORANGE"},
                 {"role": "user", "content": "Now change the project name to RUBY. Reply only with the new name in uppercase."}]
    suffix = ask("long_A_followup", extra, "RUBY", max_tokens=followup_max_tokens)
    again = ask("long_B_parked", b, "PURPLE")
    expect(cold["cached_tokens"] == other["cached_tokens"] == 0, "run on an empty cache to check both cold prompts")
    expect(warm["cached_tokens"] == cold["prompt_tokens"] and again["cached_tokens"] == other["prompt_tokens"],
           "a parked conversation missed")
    expect(suffix["cached_tokens"] >= cold["prompt_tokens"], "the follow-up missed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18261)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--long-reuse", action="store_true", help="also check two long conversations on a fresh server")
    parser.add_argument("--followup-max-tokens", type=int,
                        help="change only the rename request's output cap in --long-reuse (default 1536)")
    args = parser.parse_args()
    if args.followup_max_tokens is not None and (not args.long_reuse or args.followup_max_tokens < 1):
        parser.error("--followup-max-tokens requires --long-reuse and a positive token count")
    client = Client(args.port, os.environ["STRATA_API_KEY"])
    passed = False
    try:
        exercise(client)
        if args.long_reuse:
            long_reuse(client, args.followup_max_tokens or 1536)
        passed = True
    finally:
        if args.out:
            args.out.write_text(json.dumps({"passed": passed, "requests": client.rows}, indent=2) + "\n")
    print("Glimmer API checks passed")


if __name__ == "__main__":
    main()
