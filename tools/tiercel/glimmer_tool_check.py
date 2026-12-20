"""Check Glimmer tool choice and return handling on synthetic inventories.

Uses Strata's native renderer, header restrictions, worker and ATEM parser.
No HTTP service, external tools or customer information are involved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from glimmer_a4_check import PROFILES, clear, native_events
from glimmer_check import DATE, ChatTemplate, Worker, check, g

CASES = ((112, 4, "SANDPIPER"), (384, 235, "RIVERSTONE"), (768, 642, "STORMBIRD"), (768, 31, "SPRINGTIDE"))


def tool_sample(n, target):
    entries = [
        f"A{i:04} | {'test' if i % 2 else 'file'} | {((i * 97 + 53) * 151) % 100003:06}" for i in range(n)
    ]
    name, kind, value = entries[target].split(" | ")
    question = (
        "Here is the complete build inventory. Each item has a label, a type, and an opaque key. "
        "Only one lookup is needed. Use the appropriate tool to look up the item I name at the end. "
        "Copy its key including leading zeros. After the tool responds, reply with only its code.\n\n"
        "Label | Type | Key\n" + "\n".join(entries) + f"\n\nLook up {name}."
    )
    return question, {"name": "read_" + kind, "arguments": {"key": value}}


def tools_check(worker, tok, template):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_" + kind,
                "description": f"Look up one inventory item of type {kind}. Returns its code.",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string", "description": "The six-digit key."}},
                    "required": ["key"],
                    "additionalProperties": False,
                },
            },
        }
        for kind in ("file", "test")
    ]
    settings = {"temperature": 1, "top_p": 0.95, "top_k": 64, "seed": 1717}
    args = g.sampling_keys({**settings, "_muse_images": (), "_muse_headers": g.tool_headers(tok, tools)})
    opts = "dflash2=1" + args

    def ask(tag, messages, cold=False):
        if cold:
            clear(worker)
        rendered = g.render_native(
            template, messages, current_date=DATE, tools=tools, reasoning_effort="xhigh"
        )
        ids = tok.encode(rendered, parse_special=True)
        tokens, reused = worker.run(tag, ids, 4096, opts)
        row = worker.report["runs"][-1]
        if cold:
            check(reused == 0, "tool request must be cold")
        out, unread = native_events(tok, tokens, row["finish"], tools)
        calls = [
            {"name": ev.call.name, "arguments": ev.call.arguments} for ev in out if ev.kind == "tool_call"
        ]
        content = "".join(ev.text for ev in out if ev.kind == "content").strip()
        row.update(
            calls=calls,
            unread=unread,
            visible_chars=len(content),
            content_hash=hashlib.sha256(content.encode()).hexdigest(),
        )
        return row, content

    worker.report.update(sampling=settings, effort="xhigh", cap=4096)
    for index, (length, depth, code) in enumerate(CASES):
        prompt, expected = tool_sample(length, depth)
        history = [{"role": "user", "content": prompt}]
        row, _ = ask(f"select-{index}", history, cold=True)
        ok = row["calls"] == [expected] and row["unread"] == 0 and row["finish"] == "eos"
        row.update(expected=expected, success=ok)
        print(index, "selected", ok, flush=True)
        # No tool interpreter is attached. Only a verified name and key
        # can receive a canned result, reconstructed from the answer key.
        if not ok:
            continue
        call = {
            "id": "call_demo",
            "type": "function",
            "function": {
                "name": expected["name"],
                "arguments": expected["arguments"],
            },
        }
        follow = history + [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"code": code})},
        ]
        row, answer = ask(f"follow-{index}", follow)
        ok = not row["calls"] and row["unread"] == 0 and row["finish"] == "eos" and answer == code
        row.update(expected=code, success=ok)
        print(index, "tool result", ok, flush=True)
    worker.report.update(score=sum(r["success"] for r in worker.report["runs"]), total=2 * len(CASES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(not args.out.exists(), "choose a new report")
    tok = g.tokenizer(args.model)
    template = ChatTemplate(args.model / "chat_template.jinja")
    cmd = [
        str(args.exe.resolve()),
        "--serve",
        "--model",
        str(args.model),
        "--dflash-model",
        str(args.draft),
        "--ctx",
        "16384",
    ]
    if args.profile:
        cmd.extend(["--a4-profile", args.profile])
    report = {
        "runs": [],
        "mode": "tools",
        "context": 16384,
        "binary_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        "profile": args.profile,
    }
    with Worker(cmd, report) as worker:
        actual = [v for v in report["info"].split() if v.startswith("experimental_a4=")]
        check(
            actual == (["experimental_a4=" + args.profile] if args.profile else []), "wrong precision profile"
        )
        tools_check(worker, tok, template)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(f"{report['score']}/{report['total']} tool steps")


if __name__ == "__main__":
    main()
