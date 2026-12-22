#!/usr/bin/env python3
"""Replay fixed Glimmer prompts across source builds. No network or running service.

Run a suite once with the control binary, then add --reference CONTROL.json
on the candidate. A report contains sizes, timings and hashes, never text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

from glimmer_a4_check import encode
from glimmer_check import ChatTemplate, DATE, PROMPTS, ROOT, Worker, check, g, project_prompt
from glimmer_prefill_check import SOURCE, source_prompt, source_text


def compare(control, trial):
    check(control["passed"] and control["runs"], "incomplete control")
    for field in ("suite", "context", "date_in_template", "source", "profile"):
        check(control[field] == trial[field], f"different {field}")
    check(len(control["runs"]) == len(trial["runs"]), "request count changed")
    count = 0
    for a, b in zip(control["runs"], trial["runs"]):
        keys = ("label", "request", "prompt", "prompt_sha256", "finish")
        # Cache residency is the measured outcome under pressure.
        if control["suite"] != "pressure":
            keys += ("fresh", "reused")
        for field in keys:
            check(a[field] == b[field], f"{a['label']} differs on {field}")
        # A STOP reaches the worker between verification batches. Compare
        # subsequent replays in full, never grade a timing-dependent tail.
        if a["finish"] == "stop":
            require_stop = a["request"]["stop"]
            check(require_stop and all(require_stop <= r["tokens"] < a["request"]["cap"] for r in (a, b)),
                  "unexpected stop or invalid interrupt count")
            continue
        check(a["tokens"] == b["tokens"] > 0 and a["sha256"] == b["sha256"],
              f"{a['label']} output token IDs changed")
        count += a["tokens"]
    return count


def attach_sizes(rows, log):
    states = re.findall(r"^muse: cache entries=(\d+) bytes=(\d+) evictions=(\d+)$", log, re.M)
    check(len(rows) == len(states), "missing or extra cache record")
    for row, values in zip(rows, states):
        row["entries"], row["cache_bytes"], row["evictions"] = map(int, values)


def edit_prompt(name="calculate"):
    src = "".join(
        f'def process_item_{i:02d}(value):\n    """Convert to unit {i}."""\n'
        f'    result = value * {i + 2} + 17\n    return result\n\n'
        for i in range(22)
    )
    return (f"Only change the name process_item_08 to {name}. Return the entire following Python file with no "
            "other changes. Preserve all whitespace and comments, no markdown.\n" + src)


# One synthetic long-context probe. The labels in the question are permuted
# relative to the six records, and the query never repeats a value.
STATIONS = (("Heron", "834127"), ("Kestrel", "935712"), ("Cormorant", "481926"),
            ("Skylark", "172633"), ("Sparrow", "614573"), ("Raven", "259844"))
QUERY = (3, 0, 5, 2, 4, 1)
DEPTHS = (1, 20, 40, 60, 80, 98)


def retrieval_prompt(size, direct, raw, filler):
    marker = "MUSE_CODE_CHUNK_X372"
    template = direct("Six observatory records are interleaved with unrelated source code. Read the records.\n"
                      + marker + "\nEnd of file. Give the six station codes for "
                      + ", ".join(STATIONS[i][0] for i in QUERY)
                      + " in that exact order. Reply with the six numbers on one line separated by spaces. "
                      "Do not include names or explanations.")
    key = raw(marker)
    index = next(i for i in range(len(template)) if template[i:i+len(key)] == key)
    ids = template[:index]
    cursor = 0
    for percent, (name, value) in zip(DEPTHS, STATIONS):
        count = size * percent // 100 - len(ids)
        check(count >= 0, "records overlap the template")
        ids.extend(filler[cursor:cursor + count])
        cursor += count
        check(len(ids) == size * percent // 100, "short retrieval filler")
        ids.extend(raw(f"\n// OBSERVATORY RECORD. Station {name} has code {value}. End record.\n"))
    suffix = template[index+len(key):]
    count = size - len(ids) - len(suffix)
    check(count >= 0, "insufficient space for the question")
    ids.extend(filler[cursor:cursor + count])
    ids.extend(suffix)
    check(len(ids) == size, "unexpected size for retrieval prompt")
    return ids


def retrieval_score(answer):
    fields = answer.strip().split()
    if len(fields) != len(QUERY) or not all(re.fullmatch(r"[0-9]{6}", s) for s in fields):
        return 0
    return sum(field == STATIONS[i][1] for field, i in zip(fields, QUERY))


def exercise(args, worker, tok, template):
    def direct(prompt):
        return encode(tok, template, prompt)

    def go(name, ids, cap, opts="temperature=0", *, cached=0, draft=True, stop=None):
        config = f"cache_prompt={int(cached is not None)} dflash2={int(draft)} {opts}"
        out, n = worker.run(name, ids, cap, config, stop_after=stop)
        row = worker.report["runs"][-1]
        row["request"] = dict(cap=cap, options=config, stop=stop)
        check(n == (cached or 0), f"{name} unexpectedly reused {n} tokens")
        if args.prompt_lookup:
            check(0 <= row["lookup_accepted"] <= row["lookup_offered"] <= row["offered"],
                  "inconsistent lookup traffic")
            check(row["lookup_accepted"] <= row["accepted"], "invalid acceptance count")
            if not draft:
                check(not row["offered"], "dflash2=0 allowed speculation")
        return out

    if args.suite == "retrieval":
        def raw(text):
            return tok.encode(text, parse_special=False)

        filler = raw(source_text(ROOT, min_chars=6 * args.size, folders=("engine/src",)))
        ids = retrieval_prompt(args.size, direct, raw, filler)
        go("warm", direct("Say yes."), 4, cached=None)
        result = go("cold", ids, 96)
        grade = retrieval_score(tok.decode([i for i in result if i not in g.STOP]))
        worker.report["retrieval"] = {"correct": grade, "total": len(QUERY), "depth_percent": list(DEPTHS)}
        go("displace", direct("What is 4+2?"), 4, cached=None)
        check(go("return", ids, 96, cached=len(ids)) == result, "retrieval replay changed")
        check(grade == len(QUERY), f"retrieved {grade}/{len(QUERY)} station codes in order")
        return
    if args.suite == "pressure":
        # At 640 MiB the two representations straddle the third snapshot.
        codes = ("ORANGE", "PURPLE", "YELLOW")
        previous = {}
        for step in range(3):
            for code in codes:
                ids = project_prompt(tok, direct, code, 8192)
                out, reused = worker.run(f"{code}-{step}", ids, 16, "temperature=0 dflash2=1")
                row = worker.report["runs"][-1]
                row["request"] = dict(cap=16, options="temperature=0 dflash2=1", stop=None)
                check(reused == 0 or (step and reused == len(ids)), "partial or stale match")
                answer = tok.decode([i for i in out if i not in g.STOP]).strip()
                check(answer == code and previous.setdefault(code, out) == out, "incorrect branch under pressure")
                row["correct"] = True
        return
    edit = direct(edit_prompt())
    if args.suite == "lookup":
        for style, opts in (("greedy", "temperature=0"), ("seeded", "temperature=0.8 seed=1717 top_p=0.95")):
            go("edit-" + style, edit, 512, opts, cached=None)
            for name in ("code", "prose"):
                go(name + "-" + style, direct(PROMPTS[name]), 144, opts, cached=None)
    elif args.suite == "branch":
        sibling = direct(edit_prompt("estimate"))
        go("interrupted", edit, 512, stop=64)
        first = go("edited", sibling, 384)
        answer = go("parked", edit, 384, cached=len(edit))
        check(first != answer, "the two requested edits produced identical output")
        check(go("uncached", edit, 384, cached=None, draft=False) == answer, "STOP polluted the parked prompt")
        check(go("sibling", sibling, 384, cached=len(sibling)) == first, "return to edited prompt failed")
    else:
        def raw(text):
            return tok.encode(text, parse_special=False)

        ids = source_prompt(ROOT, args.size, direct, raw)
        go("warm", direct("Say yes."), 4, cached=None)
        if args.suite == "source-series":
            # Use a fixed short answer so a long decode cannot set the clock
            # or thermal conditions for the next measurement.
            first = go("read-0", ids, 16, cached=None)
            for i in range(1, 6):
                check(go(f"read-{i}", ids, 16, cached=None) == first, "repeated cold output changed")
            return
        cold = go("cold", ids, 128)
        check(go("repeat", ids, 128, cached=len(ids)) == cold, "replay output changed")
        go("displace", direct("What is 4+2?"), 4, cached=None)
        check(go("return", ids, 128, cached=len(ids)) == cold, "parked output changed")
    if args.prompt_lookup and args.suite != "source":
        check(any(r["lookup_accepted"] for r in worker.report["runs"]), "lookup never supplied an accepted token")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exe", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--draft", type=Path)
    cli.add_argument("--prompt-lookup", action="store_true")
    cli.add_argument("--suite", choices=["source", "source-series", "lookup", "branch", "pressure", "retrieval"], required=True)
    cli.add_argument("--size", type=int, default=65536, help="length of the source or retrieval prompt")
    cli.add_argument("--context", type=int, choices=[131072, 262144], default=131072)
    cli.add_argument("--pressure-mib", type=int, help="override the pressure suite cache budget (default 640 MiB)")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reference", type=Path, help="compare IDs against another run")
    args = cli.parse_args()
    lo, hi = (32768, args.context - 128) if args.suite == "retrieval" else (1024, 98304)
    if args.out.exists() or not lo <= args.size <= hi:
        cli.error(f"choose a new output file and a prompt length of {lo}..{hi}")
    if args.prompt_lookup and args.suite in ("retrieval", "source-series"):
        cli.error("this control runs without prompt lookup")
    if args.pressure_mib is not None and (args.suite != "pressure" or args.pressure_mib <= 0):
        cli.error("--pressure-mib needs the pressure suite and a positive budget")
    control = json.loads(args.reference.read_text()) if args.reference else None
    tok = g.tokenizer(args.model)
    template = ChatTemplate(args.model / "chat_template.jinja")
    cache = (args.pressure_mib or 640) if args.suite == "pressure" else 2048
    cmd = [str(args.exe.resolve()), "--serve", "--model", str(args.model), "--ctx", str(args.context),
           "--conversation-cache-mib", str(cache), "--min-free-mib", "32768"]
    if args.draft:
        cmd.extend(["--dflash-model", str(args.draft)])
    if args.prompt_lookup:
        cmd.append("--prompt-lookup")
    report = dict(suite=args.suite, context=args.context, date_in_template=DATE, source=SOURCE,
                  binary_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),
                  draft=bool(args.draft), prompt_lookup=args.prompt_lookup, runs=[], passed=False)
    try:
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log:
            with Worker(cmd, report, stderr=log) as worker:
                fields = dict(s.split("=", 1) for s in report["info"].split() if "=" in s)
                report["profile"] = fields.get("experimental_a4", "native")
                check(fields["conversation_cache_mib"] == str(cache), "cache budget ignored")
                check(fields["drafter"] == ("dflash2" if args.draft else "none"), "unexpected draft model")
                check(fields.get("prompt_lookup", "0") == str(int(args.prompt_lookup)), "lookup flag ignored")
                exercise(args, worker, tok, template)
            log.seek(0)
            attach_sizes(report["runs"], log.read())
        if control is not None:
            report["matched_tokens"] = compare(control, report)
            print(f"Matched {report['matched_tokens']} generated token IDs")
        report["passed"] = True
    finally:
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
