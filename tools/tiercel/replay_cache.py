"""Replay synthetic conversations against a running Strata Control profile.

The default fixture needs a 181K context. The short-job burst needs a 40K context. The first pair can take several minutes.
Run on an idle server. This client never changes the profile or restarts Strata.
"""
import argparse
import hashlib
import ipaddress
import json
import random
import runpy
from pathlib import Path
import time
import urllib.request


THREADS = (("73481", 7825), ("52136", 1912))
FOLLOW_UPS = ("Repeat just the reference number, nothing else.", "Give the same five digits again. Only digits.")


def payload(model, code, size, visit):
    rows = "".join(
        "Shipment %04d | depot %02d | units %03d | status normal.\n" % (i, (i * 17) % 47, (i * 13) % 597)
        for i in range(size)
    )
    text = (f"Validation reference {code}. This is a synthetic manifest.\n{rows}"
            "Return only the five digit validation reference given at the beginning, no explanation.")
    messages = [dict(role="user", content=text)]
    for question in FOLLOW_UPS[:visit]:
        messages.extend([dict(role="assistant", content=code), dict(role="user", content=question)])
    return json.dumps(dict(model=model, temperature=0, reasoning_effort="off", chat_template_kwargs={"enable_thinking": False},
                           stream=True, stream_options={"include_usage": True}, messages=messages, max_tokens=28)).encode()


def measure(stream, code, start):
    first, timings, usage, answer = None, {}, {}, ""
    for line in stream:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        frame = json.loads(data)
        if frame.get("error"):
            raise RuntimeError("Strata returned an error during replay")
        timings = frame.get("timings") or timings
        usage = frame.get("usage") or usage
        for choice in frame.get("choices", []):
            answer += choice.get("delta", {}).get("content") or ""
            if first is None and answer.strip():
                first = time.perf_counter() - start
    else:
        raise RuntimeError("Incomplete event stream")
    if first is None or answer.strip() != code:
        raise RuntimeError("Unexpected validation reference")
    if not timings or not usage or timings["cache_n"] + timings["prompt_n"] != usage["prompt_tokens"]:
        raise RuntimeError("Incomplete or inconsistent prompt accounting")
    return dict(prompt_tokens=usage["prompt_tokens"], cached=timings["cache_n"], fresh=timings["prompt_n"],
                first_s=round(first, 4), seconds=round(time.perf_counter() - start, 4),
                answer_sha256=hashlib.sha256(answer.encode()).hexdigest())


def manifest(label, rows, code):
    rng = random.Random(384 + ord(label))
    lines = "".join(
        "Lot %04d Zone %02d ETA %02d Capacity %04d.\n" % (i, rng.randrange(90), rng.randrange(50), rng.randrange(8000))
        for i in range(rows)
    )
    return [
        {"role": "system", "content": f"You track synthetic shipment batch {label}. Answer only with its numeric code."},
        {"role": "user", "content": f"Batch {label} code {code}.\n{lines}\nReturn just the numeric batch code from the first line."},
    ]


def report(title, response, body, elapsed, **extra):
    t, usage = response["timings"], response["usage"]
    cached, read = t["cache_n"], t["prompt_n"]
    if min(cached, read) < 0 or read + cached != usage["prompt_tokens"]:
        raise RuntimeError(f"Inconsistent prompt accounting on {title}")
    row = dict(spec=title, prompt_tokens=usage["prompt_tokens"], cached=cached, fresh=read,
               seconds=round(elapsed, 5), payload_sha256=hashlib.sha256(body).hexdigest(), **extra)
    print(json.dumps(row), flush=True)
    return row


def burst(model, post, max_fresh):
    """Exceed four slots with short jobs, revisit the original, then edit its first line."""
    def send(title, messages, expected):
        body = json.dumps(dict(model=model, messages=messages, max_tokens=512, temperature=0, seed=41,
                               stream=False, reasoning_effort="high"), sort_keys=True).encode()
        begin = time.perf_counter()
        response = post(body)
        elapsed = time.perf_counter() - begin
        choice = response["choices"][0]
        message = choice["message"]
        if choice["finish_reason"] != "stop" or (message.get("content") or "").strip() != expected or message.get("tool_calls"):
            raise RuntimeError(f"Incorrect or incomplete answer on {title}")
        row = report(title, response, body, elapsed)
        if title == "return-A" and max_fresh is not None and row["fresh"] > max_fresh:
            raise RuntimeError("Return exceeded the fresh-token budget")
        if title == "edited-A" and row["cached"] >= 1024:
            raise RuntimeError("Edited reference reused a checkpoint beyond the edit")
        return message

    chat = manifest("A", 1700, "59318")
    answer = send("long-A", chat, "59318")
    for i, key in enumerate("MNOPQ"):
        code = str(24193 + i * 27)
        send(f"side-{key}", manifest(key, 110, code), code)
    follow = chat + [answer, {"role": "user", "content": "What was the same original shipment code? Only the number."}]
    send("return-A", follow, "59318")
    send("edited-A", manifest("A", 1700, "70591"), "70591")


def short_prompts(model, turn):
    # Use the same three versions and 18 expected paths as PR #10061.
    source = Path(__file__).resolve().parents[2] / "terminal/tools/check_short_prefix.py"
    queries = runpy.run_path(str(source))["queries"]
    schema = dict(type="object", properties={"path": {"type": "string"}}, required=["path"], additionalProperties=False)
    tool = dict(type="function", function=dict(name="read", description="Read a file relative to this project.", parameters=schema))
    last = None
    for messages, expected in queries():
        if turn == "previous":
            # Qwen4's existing tail-role checkpoint already covers a varying final user.
            target = messages[1]["content"].split("module ")[1].strip(".")
            messages = [
                dict(role="system", content="Use the registry in the first user message. Call the read tool exactly once with the path "
                                            "for the module selected in your previous answer. Do not select any other module."),
                dict(role="user", content="Here is the registry. Choose a module.\n" + messages[0]["content"].split("\n", 1)[1]),
                dict(role="assistant", content=f"I selected module {target}."),
                dict(role="user", content="Please read the source of the module you selected."),
            ]
        shared = messages[1 if turn == "previous" else 0]
        body = dict(model=model, messages=messages, temperature=0, seed=41, reasoning_effort="high", tools=[tool],
                    max_tokens=1024, stream=False)
        yield json.dumps(body, sort_keys=True).encode(), expected, shared == last
        last = shared


def tool_branches(model, post, turn, max_fresh):
    """Check proposed calls only. Never read a requested file."""
    for i, (body, expected, warm) in enumerate(short_prompts(model, turn)):
        begin = time.perf_counter()
        response = post(body)
        elapsed = time.perf_counter() - begin
        choice = response["choices"][0]
        calls = choice["message"].get("tool_calls") or []
        fn = calls[0]["function"] if len(calls) == 1 else {}
        if (choice["finish_reason"] != "tool_calls" or fn.get("name") != "read"
                or json.loads(fn["arguments"]) != {"path": expected}):
            raise RuntimeError(f"Incorrect proposed tool call on {turn} turn {i}")
        row = report(f"{turn}-{i}", response, body, elapsed, warm=warm)
        if warm and max_fresh is not None and row["fresh"] > max_fresh:
            raise RuntimeError("Tool follow-up exceeded the fresh-token budget")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="Trusted local Control profile.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--short-turns", choices=["last", "previous"], help="Vary the final user or previous assistant turn")
    mode.add_argument("--burst", action="store_true", help="One long thread, five short jobs, return, then edit")
    mode.add_argument("--visits", nargs="+", type=int, choices=range(3), default=[0, 1, 2],
                        help="0 starts cold with an empty engine. 1 and 2 continue the same two conversations.")
    parser.add_argument("--max-fresh-on-return", type=int, help="Fail when a follow-up reads more tokens than this")
    args = parser.parse_args()
    cfg = json.loads(args.profile.read_text(encoding="utf-8"))
    addr = ipaddress.ip_address(cfg["host"])
    host = "127.0.0.1" if addr.is_unspecified else (f"[{addr}]" if addr.version == 6 else str(addr))
    url = f"http://{host}:{int(cfg['port'])}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = "Bearer " + cfg["api_key"]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    if args.burst or args.short_turns:
        def post(body):
            request = urllib.request.Request(url, data=body, headers=headers)
            with opener.open(request, timeout=420) as response:
                return json.load(response)
        if args.burst:
            burst(cfg["model_name"], post, args.max_fresh_on_return)
        else:
            tool_branches(cfg["model_name"], post, args.short_turns, args.max_fresh_on_return)
        return
    for visit in args.visits:
        for code, size in THREADS:
            body = payload(cfg["model_name"], code, size, visit)
            request = urllib.request.Request(url, data=body, headers=headers)
            start = time.perf_counter()
            with opener.open(request, timeout=420) as response:
                row = measure(response, code, start)
            row.update(spec=f"{code}-{size}-{visit}", payload_sha256=hashlib.sha256(body).hexdigest())
            print(json.dumps(row), flush=True)
            if visit and args.max_fresh_on_return is not None and row["fresh"] > args.max_fresh_on_return:
                raise SystemExit("Follow-up exceeded the fresh-token budget")


if __name__ == "__main__":
    main()
