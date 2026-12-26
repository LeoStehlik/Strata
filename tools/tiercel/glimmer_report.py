#!/usr/bin/env python3
"""Check the published Glimmer measurements offline. Uses only Python's standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/bench-results/2026-12-19-glimmer-gfx1151"
PREFILL = ROOT / "docs/bench-results/2026-12-20-glimmer-prefill-gfx1151"
SOURCE = "da0bdd2502ae83270b1314d207655244cebfbfae"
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


def aggregate(rows):
    """Treat all reads as one interval. A mean of per-request rates would weight the faster runs more."""
    return 1000 * sum(row["fresh"] for row in rows) / sum(row["prompt_ms"] for row in rows)


def paired(a, b):
    require(len(a) == len(b), "different run counts")
    for x, y in zip(a, b):
        identical(x, y)
        for key in ("label", "fresh", "reused"):
            require(x[key] == y[key], f"{x['label']}: mismatched {key}")


def verify_prefill(folder, preview, baseline):
    report = read(folder / "native.json")
    digest = report["binary_sha256"]
    require(re.fullmatch(r"[a-f0-9]{64}", digest) and digest != preview, "invalid R2 worker")
    origins = {"preview": preview, "vector": read(folder / "cold-vector-1.json")["binary_sha256"], "r2": digest}
    require(len(set(origins.values())) == 3, "expected three separate builds")
    profile = read(folder / "cold-preview-1.json")["info"]
    require({"drafter=dflash2", "chunk=2048", "kv_dtype=f16", "parallel=1"} <= set(profile.split()),
            "unexpected prefill settings")

    def records(name, build, labels, code=False):
        data = read(folder / (name + ".json"))
        require(data["binary_sha256"] == origins[build], f"{name}: wrong worker")
        require(data["info"] == profile, f"{name}: profile changed")
        if code:
            require(data["source"] == SOURCE, f"{name}: wrong source revision")
        runs = data["runs"]
        require([r["label"] for r in runs] == labels, f"{name}: unexpected run order")
        for r in runs:
            require(r["prompt"] == r["fresh"] + r["reused"] and min(r["fresh"], r["reused"]) >= 0,
                    f"{name}: invalid fresh and cached counts")
            if r["fresh"]:
                rate(r, "fresh", "prompt_ms", "prefill_tps")
        return runs

    def replay(a, b, size):
        identical(a, b)
        require(a["fresh"] == b["reused"] == size and a["reused"] == b["fresh"] == 0,
                "invalid cold or return counts")

    out = [f"Glimmer R2 worker SHA-256 {digest}", "Cold prefill, worker prompt time including save"]
    reference = None
    rates = {}
    for build in origins:
        cold = []
        for n in (1, 2):
            rows = records(f"cold-{build}-{n}", build, ["warm_up"] + ["cold", "return"] * 3)
            if reference is None:
                reference = rows
            paired(reference, rows)
            for a, b in zip(rows[1::2], rows[2::2]):
                replay(a, b, 8137)
                identical(a, rows[1])
                cold.append(a)
        rates[build] = aggregate(cold)
        out.append(f"  8,137 {build:<9} {rates[build]:7.2f} tok/s across {len(cold)} reads, "
                   f"{aggregate(cold[::3]):.2f} first large read")
    out.append(f"  R2 vs preview {100*(rates['r2']/rates['preview']-1):+.2f}%, "
               f"vs vector {100*(rates['r2']/rates['vector']-1):+.2f}%")

    def show(size, before, after):
        saving = sum(x["prompt_ms"] - y["prompt_ms"] for x, y in zip(before, after)) / (1000 * len(before))
        out.append(f"  {size:>6,} source    {aggregate(before):.2f} -> {aggregate(after):.2f} tok/s, "
                   f"{saving:.3f} s saved, n={len(before)} per build")

    starts = []
    for build in ("preview", "r2"):
        pair = []
        for n in (1, 2):
            a, b = records(f"start-{build}-{n}", build, ["first", "return"], code=True)
            replay(a, b, 8192)
            pair.append(a)
        starts.append(pair)
    identical(*starts[0], *starts[1])
    show(8192, *starts)
    for k in (32, 64):
        labels = ["warm_up", "cold", "return", "switch", "append", "branch"]
        a, b = [records(f"code-{k}k-{key}", key, labels, code=True) for key in ("preview", "r2")]
        paired(a, b)
        replay(a[1], a[2], k * 1024)
        require([(v["fresh"], v["reused"]) for v in b[3:]] == [(2965, 0), (42, k*1024), (82, k*1024)],
                "unexpected conversation switch or suffix reuse")
        show(k * 1024, [a[1]], [b[1]])

    widths = [16, 17, 31, 32, 33, 42, 63, 64, 65, 82, 127, 128, 129, 256]
    labels = ["warm_up", "cold", "return"] + [
        f"w{w}_{i}" for i in range(3) for w in (widths[::-1] if i == 1 else widths)]
    a, b = [records("suffix-" + key, key, labels) for key in ("preview", "r2")]
    paired(a, b)
    replay(b[1], b[2], 8137)
    for row in b[3:]:
        require(row["reused"] == 8137 and row["label"].startswith(f"w{row['fresh']}_"),
                "unexpected suffix reuse")
    times = [median(r["prompt_ms"] for r in rows[3:] if r["fresh"] == 42) for rows in (a, b)]
    out.append(f"42 fresh tokens on 8,137 cached, median of three   {times[0]:.2f} -> {times[1]:.2f} ms")

    replayed = read(folder / "mixed-load.json")
    total_requests = 0
    for case, name in (("start", "start-r2-1"), ("cold", "cold-r2-1"), ("suffix", "suffix-r2"),
                       ("code-32k", "code-32k-r2"), ("code-64k", "code-64k-r2")):
        rerun = replayed[case]
        require(rerun["binary_sha256"] == digest and rerun["info"] == profile, "wrong rerun profile")
        paired(read(folder / (name + ".json"))["runs"], rerun["runs"])
        total_requests += len(rerun["runs"])
        for row in rerun["runs"]:
            if row["fresh"]:
                rate(row, "fresh", "prompt_ms", "prefill_tps")
    out.append(f"Mixed-load replay   {total_requests} matching requests, excluded from the timing pairs")

    before, after = [(folder / f"{label}.tsv").read_bytes() for label in ("preview", "r2")]
    require(before == after, "logit or cache digest mismatch")
    counts = {}
    for line in after.decode("ascii").splitlines():
        width, count, scores, cache = line.split()
        require(re.fullmatch(r"[a-f0-9]{64}", scores) and re.fullmatch(r"[a-f0-9]{64}", cache),
                "invalid score or cache digest")
        n = int(width)
        require(n not in counts and int(count) == min(n, 256) * 202048, "invalid logit count")
        counts[n] = int(count)
    require(list(counts) == [16, 17, 31, 32, 33, 42, 63, 64, 65, 127, 128, 129, 256, 512, 1993, 2048],
            "missing score comparison")
    out.append(f"Matching score and cache digests   {sum(counts.values()):,} FP32 logits, {len(counts)} widths")

    control = read(folder / "target-only.json")
    for obj, drafter in ((report, "dflash2"), (control, "none")):
        require(obj["passed"] and obj["binary_sha256"] == digest and f"drafter={drafter}" in obj["info"].split(),
                "invalid R2 generation control")
        require(obj["date_in_template"] == baseline["date_in_template"], "template date changed")
    runs, plain = indexed(report["runs"]), indexed(control["runs"])
    require(set(runs) == set(indexed(baseline["runs"])), "generation cases differ")
    for row in baseline["runs"]:
        other = runs[row["label"]]
        identical(row, other)
        require(row["reused"] == other["reused"], "generation reuse differs")
    checked = 0
    for task in TASKS:
        for temp in ("0", "0.8"):
            stem = f"{task}_t{temp}"
            checked += compare(runs[stem + "_plain"], runs[stem + "_draft"], plain[stem + "_plain"])
    total = sum(row["tokens"] for row in runs.values())
    out.append(f"R2 vs preview   {total:,} matching output IDs, including {checked:,} in each draft mode")
    labels = ("stream", "forced", "forced_result", "automatic", "automatic_result",
              "choose_read_auto", "choose_read_required", "messages")
    for name, extra in (("http", ("red", "blue", "red_return")), ("provider", ())):
        check = read(folder / f"{name}.json")
        require(check["passed"] and check["binary_sha256"] == digest, f"invalid {name} check")
        require(tuple(indexed(check["requests"])) == labels + extra, f"missing {name} requests")
    return digest, out


def verify(folder=REPORT, package=None, prefill=PREFILL):
    """Recalculate the reported numbers. Only a packaged run checks an executable."""
    solo, shared, control = [read(folder / f"{n}.json") for n in ("solo", "native", "plain-only")]
    digest = solo["binary_sha256"]
    for report, mode in ((solo, "dflash2"), (shared, "dflash2"), (control, "none")):
        require(report["passed"] is True and f"drafter={mode}" in report["info"].split(), f"bad {mode} run")
        require(report["binary_sha256"] == digest, "different measured workers")
    quiet, busy, target = [indexed(r["runs"]) for r in (solo, shared, control)]
    require(not any(row["overlap"] for row in quiet.values()), "overlap reported in idle test")
    cold, repeat = quiet["cold"], quiet["return"]
    identical(cold, repeat)
    require(cold["reused"] == repeat["fresh"] == 0 and cold["fresh"] == repeat["reused"] == cold["prompt"],
            "invalid cold/replay pair")
    preview_rate = rate(cold, "fresh", "prompt_ms", "prefill_tps")
    results = [f"Recorded worker SHA-256 {digest}",
               f"Cold prefill, Qwen idle     {cold['fresh']:,} tokens at {preview_rate:.2f} tok/s",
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
    current, r2 = verify_prefill(prefill, digest, shared)
    if package is not None:
        build = read(package / "BUILD.json")
        if build.get("prefill") in ("gfx1151-r5-mixed", "gfx1151-r5-native"):
            from glimmer_r3_report import verify_release
            from glimmer_r4_report import verify_r4
            from glimmer_r5_report import verify_r5
            r2 = verify_r5(package, build) + [""] + verify_r4() + [""] + verify_release(current, digest) + [""] + r2
        elif build.get("prefill") == "gfx1151-r4-mixed":
            from glimmer_r3_report import verify_release
            from glimmer_r4_report import verify_r4
            r2 = verify_r4(package, build) + [""] + verify_release(current, digest) + [""] + r2
        elif build.get("prefill") == "gfx1151-r3-mixed":
            from glimmer_r3_report import verify_release
            r2 = verify_release(current, digest, package, build) + [""] + r2
        else:
            binary = (package / "bin/strata-muse-glimmer").read_bytes()
            require(hashlib.sha256(binary).hexdigest() == build["binary_sha256"] == current,
                    "packaged worker differs from the measured worker")
            require(build.get("prefill") == "gfx1151-r2", "unexpected Glimmer prefill build")
            require(not (package / "bin/strata-muse-glimmer-native").exists(),
                    "unexpected second worker in R2 archive")
        require((build["arch"], build["backend"], build["gpu"]) == ("muse_glimmer", "hip", "gfx1151"),
                "unexpected package profile")
    elif folder == REPORT and prefill == PREFILL:
        from glimmer_r3_report import verify_release
        from glimmer_r4_report import verify_r4
        from glimmer_r5_report import verify_r5
        r2 = verify_r5() + [""] + verify_r4() + [""] + verify_release(current, digest) + [""] + r2

    if ((package is None and folder == REPORT and prefill == PREFILL)
            or (package is not None and build.get("revision") in ("r5.2", "r5.3"))):
        from glimmer_precision import verify_precision
        r2 = verify_precision() + [""] + r2

    return r2 + ["", "Original Glimmer preview, 19 Dec 2026"] + results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true", help="also check BUILD.json and the extracted workers")
    args = parser.parse_args()
    try:
        lines = verify(package=ROOT if args.package else None)
    except (OSError, KeyError, ValueError, TypeError, IndexError) as error:
        sys.exit(f"Verification failed: {error}")
    print(*lines, sep="\n")
    print("Packaged worker matches." if args.package else "Checked the recorded data only.")


if __name__ == "__main__":
    # Isolated Python omits the script directory. Import the bundled
    # report helpers from beside this entry point, regardless of the cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
