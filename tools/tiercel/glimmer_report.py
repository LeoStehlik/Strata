#!/usr/bin/env python3
"""Check the published Glimmer measurements offline. Uses only Python's standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/bench-results/2026-12-19-glimmer-gfx1151"
TASKS = ("code", "maths", "prose")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(rows):
    by_name = {r["label"]: r for r in rows}
    require(len(by_name) == len(rows), "duplicate request label")
    return by_name


def rate(row, count, elapsed, stored):
    require(row[elapsed] > 0, f"{row['label']}: invalid {elapsed}")
    value = round(1000 * row[count] / row[elapsed], 2)
    require(value == row[stored], f"{row['label']}: inconsistent {stored}")
    return value


def identical(*rows):
    for key in ("prompt_sha256", "sha256", "prompt", "tokens", "finish"):
        require(all(r[key] == rows[0][key] for r in rows), f"{rows[0]['label']}: mismatched {key}")
        if key.endswith("sha256"):
            require(re.fullmatch(r"[a-f0-9]{64}", rows[0][key]), f"invalid {key}")


def compare(plain, draft, *controls):
    identical(plain, draft, *controls)
    require(all(r["offered"] == 0 for r in (plain, *controls)) and draft["offered"] > 0,
            f"{draft['label']}: wrong draft mode")
    require(plain["tokens"] > 0, "missing output")
    for row in (plain, draft, *controls):
        require(row["fresh"] == row["prompt"] and not row["reused"], f"{row['label']}: expected cold prompt")
        rate(row, "tokens", "decode_ms", "decode_tps")
    return plain["tokens"]


def verify(folder=REPORT, package=None):
    """Recalculate the reported numbers. Only a packaged run checks an executable."""
    solo, shared, control = [read(folder / f"{n}.json") for n in ("solo", "native", "plain-only")]
    digest = solo["binary_sha256"]
    for report, mode in ((solo, "dflash2"), (shared, "dflash2"), (control, "none")):
        require(report["passed"] is True and f"drafter={mode}" in report["info"].split(), f"bad {mode} run")
        require(report["binary_sha256"] == digest, "different measured workers")
    if package is not None:
        build = read(package / "BUILD.json")
        binary = (package / "bin/strata-muse-glimmer").read_bytes()
        require(hashlib.sha256(binary).hexdigest() == build["binary_sha256"] == digest,
                "packaged worker differs from the measured worker")
        require((build["arch"], build["backend"], build["gpu"]) == ("muse_glimmer", "hip", "gfx1151"),
                "unexpected package profile")

    quiet, busy, target = [indexed(r["runs"]) for r in (solo, shared, control)]
    require(not any(row["overlap"] for row in quiet.values()), "overlap reported in idle test")
    cold, repeat = quiet["cold"], quiet["return"]
    identical(cold, repeat)
    require(cold["reused"] == repeat["fresh"] == 0 and cold["fresh"] == repeat["reused"] == cold["prompt"],
            "invalid cold/replay pair")
    prefill = rate(cold, "fresh", "prompt_ms", "prefill_tps")
    results = [f"Recorded worker SHA-256 {digest}",
               f"Cold prefill, Qwen idle     {cold['fresh']:,} tokens at {prefill:.2f} tok/s",
               f"Native first token         {cold['ttft_s']:.4f} s cold, {repeat['ttft_s']:.4f} s on exact repeat",
               "Decode, Qwen idle          draft off -> draft on"]
    short_count = long_count = 0
    for task in TASKS:
        plain, draft = quiet[task + "_plain"], quiet[task + "_draft"]
        short_count += compare(plain, draft)
        results.append(f"  {task:<24} {plain['decode_tps']:6.2f} -> {draft['decode_tps']:6.2f} tok/s")
        for temperature in ("0", "0.8"):
            stem = f"{task}_t{temperature}"
            long_count += compare(busy[stem + "_plain"], busy[stem + "_draft"], target[stem + "_plain"])
    require(long_count == shared["matched_target_tokens"], "incorrect target-only count")
    results.append(f"Matching output hashes     {short_count:,} IDs in 3 pairs, {long_count:,} IDs in 6 three-way checks")

    for start, back in (("A_cold", "A_return"), ("B_changed_prefix", "B_return"),
                        ("A_continued_cold", "A_continued")):
        a, b = busy[start], busy[back]
        identical(a, b)
        require(a["reused"] == 0 and b["reused"] == busy["A_cold"]["prompt"]
                and b["fresh"] + b["reused"] == b["prompt"], f"bad cache accounting for {back}")
    http = read(folder / "http.json")
    requests = indexed(http["requests"])
    require(http["passed"] is True, "HTTP checks failed")
    for name in ("long_A", "long_B", "long_A_parked", "long_B_parked", "long_A_followup"):
        r = requests[name]
        expected = 0 if name in ("long_A", "long_B") else requests["long_A"]["prompt_tokens"]
        require(r["correct"] is True and r["cached_tokens"] == expected, f"invalid HTTP return {name}")
    follow = requests["long_A_followup"]
    results.append(f"HTTP follow-up             {follow['cached_tokens']:,}/{follow['prompt_tokens']:,} cached, "
                   f"{follow['first_content_s']:.3f} s to visible text")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true", help="also check BUILD.json and the extracted worker")
    args = parser.parse_args()
    try:
        lines = verify(package=ROOT if args.package else None)
    except (OSError, KeyError, ValueError, TypeError) as error:
        sys.exit(f"Verification failed: {error}")
    print(*lines, sep="\n")
    print("Packaged worker matches." if args.package else "Checked the recorded data only.")


if __name__ == "__main__":
    main()
