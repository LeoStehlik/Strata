#!/usr/bin/env python3
"""Check Glimmer's pinned tokenizer locally. Optionally probe an isolated loopback server."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from glimmer_check import ChatTemplate, DATE, check, g

LITERALS = ("<image>", "<video>", "<|quoted|>", "<|custom_control|>", "a <| b", "<", "<|", "<|mes")
MEDIA = ("image", "input_image", "image_url", "video", "input_video", "video_url")


def verify(model):
    tok = g.tokenizer(model)
    template = ChatTemplate(model / "chat_template.jinja")
    vocab = json.loads((model / "tokenizer.json").read_text())["added_tokens"]
    ids = {w["id"] for w in vocab if w["special"]}
    check(len(ids) == len(vocab) == 2048, "wrong Glimmer tokenizer")
    media_id = {"video": "<|video|>", "image": "<|patch|>"}

    def control_ids(text):
        return [i for i in tok.encode(text, parse_special=True) if i in ids]

    def render(msg, preserve=True):
        return g.render_native(template, msg, current_date=DATE, preserve_text=preserve)

    def user(content):
        return [{"role": "user", "content": content}]

    base = render(user("test"))
    check(base == render(user("test"), False), "non-markup prompt changed")
    controls = control_ids(base)
    check(all(control_ids(w["content"]) == [w["id"]] for w in vocab), "unrecognised marker")
    splits = 0
    # Cover every possible division, including a cut just after the opening '<'.
    for start in range(0, len(vocab), 32):
        parts, expected = [], []
        for word in vocab[start:start + 32]:
            spelling = word["content"]
            for i in range(1, len(spelling)):
                parts.extend([{"type": "text", "text": "a" + spelling[:i]},
                              {"type": "input_text", "text": spelling[i:] + "b"}])
                expected.append("a< " + spelling[1:] + "b")
                splits += 1
        text = render(user(parts))
        check("".join(expected) in text and control_ids(text) == controls, "marker became structure")

    roles = {}
    for role in ("system", "user", "assistant", "tool"):
        def history(value):
            if role == "user":
                return user(value)
            if role == "system":
                return [{"role": role, "content": value}, *user("check file")]
            return [*user("file"), {"role": role, "name": "read_file", "content": value}, *user("check file")]

        changed = 0
        for literal in LITERALS:
            msg = history("snippet " + literal)
            current = render(msg)
            check("snippet " + literal in current, f"changed {role} markup")
            check(control_ids(current) == control_ids(render(history("snippet"))), "extra marker")
            changed += int(current != render(msg, False))
        roles[role] = dict(tested=len(LITERALS), vendor_changed=changed)

    for kind in MEDIA:
        marker = media_id["image" if "image" in kind else "video"]
        text = render(user([{"type": "text", "text": "<video> <image> "},
                            {"type": kind}, {"type": "text", "text": "<|patch|>"}]))
        check("<video> <image> " + marker + "< |patch|>" in text, "misplaced media")
        check(control_ids(text).count(control_ids(marker)[0]) == 1, "extra media marker")
    check(render(user("test"), False) == base, "vendor template mutated")
    return dict(tokenizer=g.TOKENIZER_SHA256, template=g.TEMPLATE_SHA256, special=len(ids),
                splits=splits, roles=roles, media=len(MEDIA))


def loopback(port):
    """Request a file argument with literal tags. Never execute the call."""
    from glimmer_http_check import Client, user
    c = Client(port, os.environ["STRATA_API_KEY"])
    c.verify_endpoint()
    schema = {"type": "object", "properties": {"text": {"type": "string"}},
              "required": ["text"], "additionalProperties": False}
    name = "copy_literal"
    choice = {"type": "function", "function": {"name": name}}
    tool = {"type": "function", "function": {"name": name, "parameters": schema,
                                              "description": "Copy a line verbatim."}}
    lines = ('TAGS = ("<image>", "<video>", "<|custom|>")', 'value = a <| b')
    for i, line in enumerate(lines):
        question = "Call copy_literal with text exactly equal to the following source line.\n" + line
        _, calls, row = c.send(f"literal-{i}", user(question), tools=[tool], tool_choice=choice, max_tokens=256)
        func = calls[0]["function"] if len(calls) == 1 else {}
        value = json.loads(func.get("arguments", "{}")).get("text")
        row.update(correct_call=func.get("name") == name, exact=value == line,
                   matches_vendor_escaping=value == line.replace("<|", "< |").replace(
                       "<image>", "< image>").replace("<video>", "< video>"))
    return c.rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path)
    mode.add_argument("--port", type=int)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = verify(args.model) if args.model else loopback(args.port)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    else:
        print(json.dumps(result, indent=2))
