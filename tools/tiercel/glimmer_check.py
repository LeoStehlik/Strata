#!/usr/bin/env python3
"""Isolated correctness and speed checks for the Muse Glimmer HIP worker.

All requests use synthetic data. No running server, API key or user history is
read. The optional JSON contains hashes and timings, never generated text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "terminal"), str(ROOT / "terminal/tools")]
from glimmer import DEFAULT_EXE, mixed_worker
from serve import muse_glimmer as g
from serve.frontend import ChatTemplate

ANSWER = " to=user<|message|>"
DATE = "2026-12-19"
PROMPTS = {
    "code": "Implement a Python class for a least recently used cache with get and put. Include tests and docstrings.",
    "maths": "A train leaves at 09:40 at 84 km/h. A faster train follows at 10:10 at 112 km/h. "
             "When and where will they meet? Show the equations and check the arithmetic.",
    "prose": "Write a short story in which a lighthouse keeper finds a sealed letter on the beach.",
}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def fixtures(folder, tok, template):
    result = {}
    for kind in ("tokenizer", "chat_template", "vision"):
        data = json.loads((folder / f"{kind}.json").read_text(encoding="utf-8"))
        entries = data["grids" if kind == "vision" else "cases"]
        for index, row in enumerate(entries):
            if kind == "vision":
                actual, expected = list(g.image_grid(*row[:2])), row[2:]
            elif kind == "tokenizer":
                actual = tok.encode(row["text"], parse_special=True)
                expected = list(map(int, row["ids"].split()))
            else:
                kw = {k: v for k, v in row.items() if k not in ("name", "text")}
                actual, expected = g.render_native(template, **kw), row["text"]
            check(actual == expected, f"{kind} fixture {index} differs")
        result[kind] = len(entries)
    return result


class Worker:
    def __init__(self, command, report, *, stderr=None):
        self.command, self.report, self.stderr = command, report, stderr

    def __enter__(self):
        started = time.monotonic()
        self.process = subprocess.Popen(self.command, text=True, bufsize=1,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                                        env={**os.environ, "STRATA_CONV_CACHE_GDSF": "1"})
        try:
            self.report["info"] = self.line()
            check(self.report["info"].startswith("INFO engine=strata-muse-glimmer "), "wrong executable")
            check(self.line().startswith("READY "), "missing READY")
            self.report["load_s"] = round(time.monotonic() - started, 3)
            return self
        except BaseException:
            self.close()
            raise

    def line(self):
        line = self.process.stdout.readline()
        check(line and not line.startswith("ERR"), line.strip() or "worker closed its pipe")
        return line.rstrip("\n")

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def close(self):
        try:
            if self.process.poll() is None:
                self.send("QUIT")
                self.process.wait(timeout=20)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdin.close()
            self.process.stdout.close()

    def __exit__(self, *exc):
        self.close()

    def run(self, label, ids, count, opts="", *, cancel=False, stop_after=None):
        tokens, ttft = [], None
        start = time.monotonic()
        self.send(f"GEN {count} {opts} " + ",".join(map(str, ids)))
        cancelled = False
        while True:
            fields = self.line().split()
            if fields[0] == "T":
                if ttft is None:
                    ttft = round(time.monotonic() - start, 4)
                tokens.append(int(fields[1]))
                if stop_after is not None and len(tokens) == stop_after:
                    self.send("STOP")
                    cancelled = True
            elif fields[0] == "PP" and cancel and not cancelled:
                self.send("STOP")
                cancelled = True
            elif fields[0] == "DONE":
                break
        wall = round(time.monotonic() - start, 4)
        check(int(fields[1]) == len(tokens) and int(fields[2]) == len(ids), "wrong token accounting")
        read, decode = float(fields[3]), float(fields[4])
        fresh, reused = int(fields[14]), int(fields[8])
        if stop_after is not None:
            check(cancelled and fields[5] == "stop" and stop_after <= len(tokens) < count, "decode STOP failed")
            check(fresh + reused == len(ids), "invalid accounting on decode STOP")
        elif not cancel:
            check(fresh + reused == len(ids) and 0 < len(tokens) <= count, "invalid response length")
        else:
            check(cancelled and fields[5] == "stop" and not tokens, "early STOP failed")
        entry = dict(label=label, prompt=len(ids), prompt_sha256=digest(ids), fresh=fresh, reused=reused, tokens=len(tokens),
                     ttft_s=ttft, wall_s=wall, prompt_ms=read, decode_ms=decode, finish=fields[5],
                     accepted=int(fields[6]), offered=int(fields[7]), sha256=digest(tokens),
                     prefill_tps=round(fresh * 1000 / read, 2) if fresh and read else None,
                     decode_tps=round(len(tokens) * 1000 / decode, 2) if decode and tokens else None)
        for field in fields[16:]:
            name, sep, value = field.partition("=")
            if sep and name in ("lookup_offered", "lookup_accepted"):
                entry[name] = int(value)
        self.report["runs"].append(entry)
        print(label, f"fresh={fresh} cached={reused} tokens={len(tokens)} "
                     f"decode={entry['decode_tps']} tok/s first={ttft}s", flush=True)
        return tokens, reused


def compare_target(reference, trial):
    """For each workload, require the same IDs in a separate target-only process."""
    check(reference["passed"] and "drafter=none" in reference["info"].split(), "invalid target-only control")
    check(reference["binary_sha256"] == trial["binary_sha256"], "control used a different binary")
    check(reference["date_in_template"] == trial["date_in_template"], "control used a different template date")
    count = 0
    for name in PROMPTS:
        for temp in (0, 0.8):
            label = f"{name}_t{temp}_plain"
            def select(report):
                matches = [row for row in report["runs"] if row["label"] == label]
                check(len(matches) == 1, f"missing or duplicate {label} control")
                row = matches[0]
                check(row["tokens"] and not row["reused"] and not row["offered"], f"invalid {label} control")
                return row["prompt_sha256"], row["tokens"], row["sha256"]
            base, actual = select(reference), select(trial)
            check(base == actual, f"{label} differs when the assistant is loaded")
            count += actual[1]
    return count


def project_prompt(tok, direct, code, size):
    filler = tok.encode(" Grey stone and a quiet sea.", parse_special=False)
    marker = "FILLER"
    ids = direct(f"The only project code is {code}. Here are unrelated notes. {marker}\n"
                 "What was the project code? Answer with only that word in uppercase.")
    needle = tok.encode(" " + marker, parse_special=False)
    idx = next(i for i in range(len(ids)) if ids[i:i+len(needle)] == needle)
    count = size - len(ids) + len(needle)
    check(count > 0, "prefill length too small")
    return ids[:idx] + (filler * (count // len(filler) + 1))[:count] + ids[idx+len(needle):]


def exercise(worker, tok, template, args):
    def direct(prompt):
        # The throughput measurements use an explicit answer header to isolate
        # decode. The ordinary HTTP profile always uses the native xhigh header.
        msg = [{"role": "user", "content": prompt}]
        rendered = g.render_native(template, msg, current_date=DATE) + ANSWER
        return tok.encode(rendered, parse_special=True)

    def answer(tokens):
        return tok.decode([t for t in tokens if t not in g.STOP]).strip().upper()

    worker.run("warm_up", direct("Say hello."), 8, "cache_prompt=0")
    if args.target_only:
        check("drafter=none" in worker.report["info"].split(), "the target-only worker loaded a drafter")
        prompt = direct("What is 23 times 17? Answer with only the result in digits.")
        simple, _ = worker.run("simple", prompt, 16, "cache_prompt=0 temperature=0")
        check(answer(simple) == "391", "multiplication failed")
    for name, prompt in PROMPTS.items():
        ids = direct(prompt)
        for temp in (0, 0.8):
            pair = {}
            opts = f"cache_prompt=0 seed=42 temperature={temp} top_p=0.95 top_k=64"
            for draft in ((0,) if args.target_only else (int(temp > 0), int(temp == 0))):
                label = f"{name}_t{temp}_{'draft' if draft else 'plain'}"
                out, reused = worker.run(label, ids, args.tokens, f"{opts} dflash2={draft}")
                check(not reused, f"{label} unexpectedly warm")
                check((worker.report["runs"][-1]["offered"] > 0) == bool(draft), "draft switch ignored")
                pair[draft] = out
            if args.target_only:
                continue
            check(pair[0] == pair[1], f"{name} t={temp} first different token ID at " +
                  str(next((i for i, (a, b) in enumerate(zip(pair[0], pair[1])) if a != b),
                           min(len(pair[0]), len(pair[1])))))
    if args.target_only:
        return
    if args.control:
        reference = json.loads(args.control.read_text(encoding="utf-8"))
        worker.report["matched_target_tokens"] = compare_target(reference, worker.report)
    # Reuse a prompt substantially longer than the 2,048-token sliding window.
    def document(code):
        return project_prompt(tok, direct, code, args.prefill)

    a, b = document("ORANGE"), document("PURPLE")
    cold, n = worker.run("A_cold", a, 16)
    check(n == 0 and "ORANGE" in answer(cold), "A failed")
    other, n = worker.run("B_changed_prefix", b, 16)
    check(n == 0 and "PURPLE" in answer(other), "changed prefix reused stale state")
    restored, n = worker.run("A_return", a, 16)
    check(n == len(a) and cold == restored, "restored output differs")
    extra = tok.encode("<|start|>user<|message|>Spell that code backwards, only the word."
                       "<|eot|><|start|>assistant" + ANSWER, parse_special=True)
    full = a + cold + extra
    check(cold[-1] in g.STOP, "A did not terminate")
    worker.run("stop_prefill", document("YELLOW"), 16, cancel=True)
    suffix, n = worker.run("A_continued", full, 16)
    check(n == len(a) and "EGNARO" in answer(suffix), "suffix after STOP failed")
    control, n = worker.run("A_continued_cold", full, 16, "cache_prompt=0")
    check(n == 0 and suffix == control, "resumed suffix differs from cold")
    other2, n = worker.run("B_return", b, 16)
    check(n == len(b) and other2 == other, "second conversation did not survive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--draft", type=Path)
    choice.add_argument("--target-only", action="store_true", help="run a separate control without loading the assistant")
    parser.add_argument("--control", type=Path, help="compare against a successful --target-only JSON report")
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--prompt-lookup", action="store_true", help="enable verified text lookup")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--prefill", type=int, default=8192)
    args = parser.parse_args()
    if args.target_only and args.prompt_lookup:
        parser.error("--target-only is a baseline without speculation")
    if args.control and (args.target_only or args.out and args.control.resolve() == args.out.resolve()):
        parser.error("use --control with --draft and a separate output file")
    if not (16 <= args.tokens <= 4096 and 4096 <= args.prefill <= 130000):
        parser.error("select 16..4096 generated tokens and a 4096..130000 token prefill")
    tok = g.tokenizer(args.model)
    template = ChatTemplate(args.model / "chat_template.jinja")
    report = {"binary_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(),
              "date_in_template": DATE, "runs": [], "passed": False}
    try:
        if args.fixtures:
            report["fixtures"] = fixtures(args.fixtures, tok, template)
        command = [str(args.exe.resolve()), "--serve", "--model", str(args.model)]
        if args.prompt_lookup:
            command.append("--prompt-lookup")
        if not mixed_worker(args.exe):
            command.append("--vision")
        if args.draft:
            command.extend(["--dflash-model", str(args.draft)])
        with Worker(command, report) as worker:
            exercise(worker, tok, template, args)
        report["passed"] = True
    finally:
        if args.out:
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Glimmer native checks passed")


if __name__ == "__main__":
    main()
