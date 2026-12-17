"""Alternate two synthetic conversations against a running Strata Control profile.

The large fixture needs a 181K context. The first pair can take several minutes.
Run on an idle server. This client never changes the profile or restarts Strata.
"""
import argparse
import hashlib
import ipaddress
import json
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


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="Trusted local Control profile.json")
    parser.add_argument("--visits", nargs="+", type=int, choices=range(3), default=[0, 1, 2],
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
