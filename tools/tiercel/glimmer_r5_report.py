"""Recompute the paired Glimmer R4/R5 measurements with the standard library."""
from collections import defaultdict
from pathlib import Path
import hashlib
import math
import re
import struct
from statistics import median

import glimmer_r4_report as r4
from glimmer_kernel_audit import flagged
from glimmer_r3_report import WORKER, sha
from glimmer_report import SOURCE, aggregate, identical, indexed, paired, rate, read, require

ROOT = Path(__file__).resolve().parents[2] / "docs/bench-results/2026-12-22-glimmer-r5-gfx1151"
MIXED = "3f6789f7f641da516bd29ceb923b461996c5282ba0f403aa087c6a30a68d1c01"
NATIVE = "6bd448028c0390f40f7aa8a0514758ad1d42964c5b5d02669cad0ae947aa3791"
LONG_INPUT = "f0d449fe39b5eba8aeacb7336ee66efbdc8cbf4943546bbd50355fa5d7f3bc8a"
# Tokenization of the six codes in the requested order plus end of turn.
# "172633 834127 259844 481926 614573 935712" with the pinned Meta tokenizer.
ORDERED = (14755, 41978, 220, 41192, 10937, 220, 25113, 46032, 220,
           37305, 51415, 220, 40082, 39053, 220, 45132, 40408, 200008)
WORKERS = {"mixed": (r4.MIXED, MIXED), "native": (r4.NATIVE, NATIVE)}
SEPARATE = {"stage": "8060ce5f957cb220ed12cbf2c95bf5ed1c1b5e8732f7c97e61cd9319148c4481",
            "encoder": "415756c72fd0ec410eb5e3f97237cb64ea0178039a8bdd754d99195ca25fefaa"}
TESTS = {"muse." + name for name in (
    "attention_wave", "attention_stage", "split_encode", "input", "cache_decode",
    "cache_gdsf", "config", "draft_policy", "weights", "projection", "attention",
    "executor", "drafter", "vision_encoder")}
NATIVE_TESTS = TESTS - {"muse.split_encode"}


def check_package(package, build):
    expected = dict(arch="muse_glimmer", backend="hip", gpu="gfx1151",
                    status="experimental", model_source=r4.MODEL, kv_dtype=r4.KV,
                    long_segment_keys=256, prompt_lookup_default=False, stage_global_kv=True,
                    checkpoints="tools/tiercel/glimmer_weights.json")
    if build.get("prefill") == "gfx1151-r5-native":
        expected.update(default_precision="native", native_worker=WORKER, packed_split=False)
        legacy = {"mixed_worker", "mixed_chunk", "mixed_text_only", "experimental_a4", "native_binary_sha256"}
        require(legacy.isdisjoint(build), "unexpected dual-worker metadata")
        require(set((package / "bin").glob("strata-muse-glimmer*")) == {package / WORKER},
                "expected only the native worker")
        workers = [(WORKER, "binary_sha256", NATIVE)]
    else:
        expected.update(prefill="gfx1151-r5-mixed", default_precision="mixed", mixed_worker=WORKER,
                        native_worker=WORKER + "-native", mixed_chunk=2048, experimental_a4="all",
                        mixed_text_only=True, packed_split=True)
        workers = [(WORKER, "binary_sha256", MIXED), (WORKER + "-native", "native_binary_sha256", NATIVE)]
    require(re.fullmatch(r"[a-f0-9]{40}", build.get("source", "")), "invalid R5 source revision")
    for key, value in expected.items():
        require(type(build.get(key)) is type(value) and build[key] == value, f"invalid R5 metadata: {key}")
    for path, key, digest in workers:
        require(sha(package / path) == build.get(key) == digest, f"unexpected R5 binary: {path}")


def verify_run(data, binary, suite, context, budget):
    cfg = dict(field.split("=", 1) for field in data["info"].split() if "=" in field)
    profile = "native" if binary in WORKERS["native"] else "all"
    require(data["binary_sha256"] == binary and data["passed"] is True and data["source"] == SOURCE
            and data["context"] == context and data["suite"] == suite and data["prompt_lookup"] is False
            and cfg["kv_dtype"] == r4.KV and data["profile"] == cfg.get("experimental_a4", "native") == profile
            and cfg["parallel"] == "1" and cfg["drafter"] == "dflash2" and cfg["gdsf"] == "1"
            and cfg["conversation_cache_mib"] == str(budget) and cfg["chunk"] == "2048"
            and cfg["conversation_cache_slots"] == "4" and cfg["prompt_lookup"] == "0"
            and data["date_in_template"] == "2026-12-19"
            and int(cfg["state_bytes"]) == {131072: 916455424, 262144: 1461714944}[context]
            and data["draft"] is True, f"invalid {suite} control")
    for item in data["runs"]:
        require(item["fresh"] + item["reused"] == item["prompt"] and
                0 <= item["reused"] <= item["prompt"] and item["tokens"] > 0, "bad token accounting")
        require(0 <= item["cache_bytes"] <= budget * 1048576 and 0 <= item["entries"] <= 4, "over budget")
    return int(cfg["state_bytes"])


def read_control(data, binary, suite, context, size):
    state = verify_run(data, binary, suite, context, 2048)
    rr = indexed(data["runs"])
    names = ["warm", "cold", "repeat", "displace", "return"]
    if suite == "retrieval":
        names.remove("repeat")
    require(list(rr) == names, "incorrect prompt order")
    cold = rr["cold"]
    require(cold["fresh"] == cold["prompt"] == size and cold["reused"] == 0, "wrong cold read")
    require(cold["request"] == dict(cap=96 if suite == "retrieval" else 128,
                                    options="cache_prompt=1 dflash2=1 temperature=0", stop=None),
            "changed source sampling")
    for name in ("return", "repeat") if suite == "source" else ("return",):
        hit = rr[name]
        identical(cold, hit)
        require(hit["fresh"] == 0 and hit["reused"] == size and hit["request"] == cold["request"],
                "incomplete prompt reuse")
    for row in data["runs"][1:]:
        require(row["cache_bytes"] == cold["cache_bytes"] > 0 and row["entries"] == 1
                and row["evictions"] == 0, "bad snapshot size or eviction")
    require(all(math.isfinite(cold[k]) for k in ("prompt_ms", "decode_ms")), "non-finite duration")
    rate(cold, "fresh", "prompt_ms", "prefill_tps")
    rate(cold, "tokens", "decode_ms", "decode_tps")
    return state, cold["cache_bytes"]


def source_measurement(folder, name, size, *, label=None):
    old, new = WORKERS[name]
    if label in SEPARATE:
        new = SEPARATE[label]
    rows = {old: [], new: []}
    states = set()
    reference = None
    ctx = 262144 if size == 8192 else 131072
    for run, binary in zip("abcd", (old, new, new, old)):
        trial = read(folder / f"{label or name}-{size}-{run}.json")
        states.add(read_control(trial, binary, "source", ctx, size))
        if reference is None:
            reference = trial
        else:
            paired(reference["runs"], trial["runs"])
            require(reference["date_in_template"] == trial["date_in_template"]
                    and trial["matched_tokens"] == sum(x["tokens"] for x in trial["runs"]),
                    "wrong generated token count or template")
        rows[binary].append(trial["runs"][1])
    require(len(states) == 1, "cache or session allocation changed")
    if name == "mixed":
        control = read(r4.ROOT / "raw" / f"src-{size}-b-r4.json")
        paired(control["runs"], reference["runs"])
        require(control["runs"][1]["cache_bytes"] == reference["runs"][1]["cache_bytes"],
                "R4 snapshot size differs")
    before, after = [aggregate(rows[key]) for key in (old, new)]
    gain = (after / before - 1) * 100
    return (f"{label or name} {size:>7,}  {before:.2f} to {after:.2f} tok/s ({gain:+.2f}%), "
            f"{size / before:.3f} to {size / after:.3f} s, two cold reads each")


def short_series(folder):
    old, new = WORKERS["mixed"]
    baseline = read(r4.ROOT / "raw/src-8192-b-r4.json")["runs"][1]
    groups = {old: [], new: []}
    first = None
    for run, binary in zip("abcd", (new, old, old, new)):
        data = read(folder / f"series-{run}.json")
        verify_run(data, binary, "source-series", 262144, 2048)
        labels = list(indexed(data["runs"]))
        require(labels == ["warm"] + [f"read-{i}" for i in range(6)], "missing repeated read")
        if first is None:
            first = data["runs"]
        else:
            paired(first, data["runs"])
        for x in data["runs"][1:]:
            require(x["fresh"] == x["prompt"] == 8192 and x["prompt_sha256"] == baseline["prompt_sha256"]
                    and x["request"] == dict(cap=16, options="cache_prompt=0 dflash2=1 temperature=0", stop=None)
                    and x["reused"] == x["entries"] == 0 and x["tokens"] == 16,
                    "bad repeated cold read")
            identical(first[1], x)
            rate(x, "fresh", "prompt_ms", "prefill_tps")
            groups[binary].append(x)
    a, b = [aggregate(groups[k]) for k in (old, new)]
    return f"Repeated mixed 8,192        {a:.2f} to {b:.2f} tok/s, 12 uncached reads per worker"


def retrieval(folder):
    names = ("r4", "r5", "r5-repeat", "r4-repeat")
    old, new = WORKERS["mixed"]
    order = (old, new, new, old)
    states, reads = set(), {old: [], new: []}
    first = None
    expected = hashlib.sha256(struct.pack(f"<{len(ORDERED)}I", *ORDERED)).hexdigest()
    for name, binary in zip(names, order):
        data = read(folder / f"six-{name}.json")
        states.add(read_control(data, binary, "retrieval", 262144, 260656))
        cold = data["runs"][1]
        require(cold["prompt_sha256"] == LONG_INPUT and cold["sha256"] == expected
                and cold["finish"] == "eos" and cold["tokens"] == len(ORDERED)
                and cold["cache_bytes"] == 1233111488 and
                data["retrieval"] == dict(correct=6, total=6, depth_percent=[1, 20, 40, 60, 80, 98]),
                "missing or altered retrieval results")
        if first is None:
            first = data["runs"]
        else:
            paired(first, data["runs"])
            require(data["matched_tokens"] == sum(row["tokens"] for row in first),
                    "retrieval control mismatch")
        reads[binary].append(cold)
    require(len(states) == 1, "retrieval allocation changed")
    a, b = [260656 / aggregate(reads[key]) for key in (old, new)]
    return (f"Six records at 260,656 tokens  {a:.2f} to {b:.2f} s, "
            "two cold reads per worker, 6/6 in order on all four")


def paired_medians(rows, before, after, count):
    by_key = defaultdict(dict)
    for key, name, pair, ms in rows:
        require(name in (before, after) and math.isfinite(ms) and ms > 0, "invalid GPU timing")
        require((pair, name) not in by_key[key], "duplicate timing")
        by_key[key][pair, name] = ms
    expected = {(i, label) for i in range(count) for label in (before, after)}
    result = {}
    for key, times in by_key.items():
        require(times.keys() == expected, "missing or unpaired timing")
        result[key] = [median(times[i, label] for i in range(count)) for label in (before, after)]
    return result


def kernel_checks(folder):
    data = read(folder / "gpu.json")
    tests = data["tests"]
    require(len(tests) == len(TESTS) and set(tests) == TESTS and all(v == "run" for v in tests.values()),
            "incomplete device tests")
    for name in ("wave", "stage"):
        require(data[name] == "469 paired cases, 190971904 attention values matched byte for byte",
                f"missing {name} attention comparisons")
    rows = (line.split() for line in (folder / "attention.tsv").read_text().splitlines())
    timings = paired_medians((((int(p), int(w), int(n), int(q)), label, int(i), float(ms))
                              for label, p, w, n, q, i, ms in rows), "ref", "wave", 10)
    require(len(timings) == 20 and all((n - 2048, 0, 2048, 1) in timings
                                     for n in (8192, 65536, 96682, 131072, 262144)),
            "missing attention shapes")
    checks, pairs = {}, []
    for line in (folder / "split.tsv").read_text().splitlines():
        label, rows, groups, trial, value = line.split()
        if label == "matched":
            key = int(rows), int(groups), int(trial)
            require(key not in checks, "duplicate encoder case")
            checks[key] = int(value)
        else:
            pairs.append(((int(rows), int(groups)), label, int(trial), float(value)))
    shapes = {(257, 3, p) for p in range(6)}
    shapes.update((n, g, 5) for n in (128, 512, 1792, 2048) for g in (16, 26, 78))
    require(checks == {shape: 38 * shape[0] * shape[1] for shape in shapes}, "missing packed activations")
    enc = paired_medians(pairs, "r4", "r5", 12)
    require(set(enc) == {(2048, g) for g in (16, 26, 78)}, "wrong encoder shapes")
    a, b = timings[63488, 0, 2048, 1]
    c, d = enc[2048, 78]
    return [f"GPU checks                 {len(tests)} passed, 190,971,904 attention values matched R4",
            f"Attention at 65,536        {a:.3f} to {b:.3f} ms, median of ten paired calls",
            f"Activation encoding        {sum(checks.values()):,} words matched, "
            f"{c:.3f} to {d:.3f} ms at 2,048 rows by 78 groups"]


def trace_share(folder, name, size):
    trace = read(folder / f"trace-{name}-{size}.json")
    worker = {"r4": r4.MIXED, "r5": MIXED}[name]
    base = read(folder / f"mixed-{size}-a.json")["runs"][1]
    chunks = size // 2048
    require(trace["prompt"] == size and trace["prompt_sha256"] == base["prompt_sha256"]
            and trace["binary_sha256"] == worker
            and trace["batches"] == [2048] * (chunks - 1) + [1792, 256], "wrong trace input")
    kernels = trace["kernels"]
    for entry in kernels.values():
        require(all(type(entry[k]) is int and entry[k] > 0 for k in ("calls", "ns")),
                "invalid GPU call count or duration")
    # The last of 13 global layers computes only 32 queries in this
    # workload. It and the 256-row W4A8 tail use the packed fallback.
    staged = chunks * 12 if name == "r5" else 0
    expected = {"StageKvKernel": staged, "WholeKernel<false>": staged,
                "WholeKernel<true>": (chunks + 1) * 13 - staged, "HalfWindowKernel": (chunks + 1) * 39,
                "SplitChannels": 204 * chunks if name == "r4" else 0,
                "EncodeChannels": 204 * chunks if name == "r5" else 0,
                "GemmKernel4<128, true>": 51 * chunks, "GemmKernel4<128, false>": 153 * chunks,
                "EmbedKernel": chunks + 1, "CapKernel": chunks + 1}
    for key, n in expected.items():
        require(kernels.get(key, {}).get("calls", 0) == n, f"wrong call count for {key}")
    total = sum(v["ns"] for v in kernels.values())

    def share(*prefixes):
        return 100 * sum(v["ns"] for k, v in kernels.items() if k.startswith(prefixes)) / total

    return [share("GemmKernel4<"), share("SplitChannels", "EncodeChannels"),
            share("StageKvKernel", "WholeKernel<"), share("HalfWindowKernel")]


def profiles(folder):
    result = ["Kernel time after calibration, one uncached source prefill each",
              "                          W4A4 GEMM  encoding  global KV+attention  sliding attention"]
    for n in (8192, 65536):
        for name in ("r4", "r5"):
            gemm, enc, attn, sliding = trace_share(folder, name, n)
            result.append(f"{name.upper()} {n:>6,} tokens          {gemm:>6.2f}%  {enc:>7.2f}%  {attn:>18.2f}%  {sliding:>16.2f}%")
    return result


def numerical_checks(folder):
    require(read(folder / "numerics.json") == read(r4.ROOT / "raw/numerics.json")["control"]["r4"],
            "numerical control changed")
    old, new = [read(folder / f"logits-{v}.json") for v in ("r4", "r5")]
    require(len(old) == len(new) == 8 and len({x["prefix_id"] for x in new}) == 8, "missing score comparisons")
    manifest = read(r4.ROOT.parent / "2026-12-20-glimmer-split-gfx1151/sweep/manifest.json")
    inputs = {x["name"]: x["sha256"] for x in manifest}
    expected = [inputs[f"tail-{kind}{i}"] for kind in ("src", "prose") for i in range(4)]
    require([x["prefix_id"] for x in new] == expected, "wrong score inputs")
    for x, y in zip(old, new):
        require(x == y and x["tokens"] == 8192 and x["positions"] == 256, "score control mismatch")
        for key in ("prefix_id", "reference_sha256", "candidate_sha256"):
            require(re.fullmatch(r"[a-f0-9]{64}", y[key]), "bad score digest")
        # Precision modes differ. Compare each only with its R4 counterpart.
        require(x["reference_sha256"] != x["candidate_sha256"], "missing mixed-mode comparison")
    totals = [sum(x[key] for x in new) for key in ("top1", "confident", "matched_confident")]
    require(totals == [1955, 1253, 1253], "changed mixed vs native scores")
    return ("Teacher forcing           8 prompts, 2,048 positions per precision, "
            "all FP32 score hashes matched R4, mixed/native top choices agree on 1,955 of 2,048")


def branching(folder):
    before = read(r4.ROOT / "raw/check-branch-base.json")
    after = read(folder / "branch.json")
    verify_run(after, MIXED, "branch", 131072, 2048)
    rr = indexed(after["runs"])
    require(list(rr) == ["interrupted", "edited", "parked", "uncached", "sibling"], "missing branch")
    a, b = before["runs"][0], after["runs"][0]
    require(b["finish"] == "stop" and a["request"] == b["request"] and a["prompt_sha256"] == b["prompt_sha256"]
            and b["request"]["stop"] <= b["tokens"] < b["request"]["cap"], "invalid cancellation")
    paired(before["runs"][1:], after["runs"][1:])
    require(rr["edited"]["sha256"] != rr["parked"]["sha256"], "wrong branch")
    identical(rr["uncached"], rr["parked"])
    identical(rr["edited"], rr["sibling"])
    after = read(folder / "pressure.json")
    verify_run(after, MIXED, "pressure", 131072, 640)
    paired(read(r4.ROOT / "raw/pressure-r4.json")["runs"], after["runs"])
    for i, row in enumerate(after["runs"]):
        require(row["correct"] and row["evictions"] == 0 and row["reused"] == (8192 if i >= 3 else 0)
                and row["entries"] == min(i + 1, 3) and row["cache_bytes"] == row["entries"] * 181851392,
                "bad pressure run")
    return "Cache                      6/6 returns with three 8K records in 640 MiB, edited branches matched"


def validate_worker(folder, name):
    old, current = WORKERS[name]
    mixed = name == "mixed"
    audit = read(folder / f"isa-{name}.json")
    kernels = audit["kernels"]
    require(audit["binary_sha256"] == current and audit["architecture"] == "gfx1151" and audit["images"] == 7
            and len(kernels) == (55 if mixed else 50) and not any(flagged(x) for x in kernels)
            and any("StageKvKernel" in x["name"] for x in kernels)
            and any("EncodeChannels" in x["name"] for x in kernels) == mixed, "failed worker audit")
    a, b = read(r4.ROOT / "raw" / f"direct-{name}-r4.json"), read(folder / f"direct-{name}.json")
    require(a["binary_sha256"] == old and b["binary_sha256"] == current and b["mode"] == "direct"
            and a["profile"] == b["profile"] and a["options"] == b["options"] and b["total"] == 24,
            "changed direct control")
    paired(a["runs"], b["runs"])
    for before, after in zip(a["runs"], b["runs"]):
        require(all(before[k] == after[k] for k in ("success", "expected", "answer_sha256", "answered")),
                "changed direct answer")
    require(b["score"] == a["score"] == sum(x["success"] for x in b["runs"]) == 14, "bad grade")
    paired(read(r4.ROOT / "raw" / f"resume-{name}.json")["runs"],
           read(folder / f"resume-{name}.json")["runs"])
    http = read(folder / f"http-{name}.json")
    require(http["draft"] is True and http["vision"] is (not mixed) and http["chunk"] == 2048,
            "wrong HTTP worker")
    requests = indexed(http["requests"])
    require(len(requests) == (13 if mixed else 16) and
            (mixed or all(k in requests for k in ("red", "blue", "red_return"))),
            "missing HTTP requests")
    if not mixed:
        for label in ("red", "blue", "red_return"):
            image = requests[label]
            require(image["prompt_tokens"] == 425 and image["cached_tokens"] == (425 if label == "red_return" else 0)
                    and image["finish"] == "stop" and image["generated_tokens"] > 0, "wrong image cache key")
    return [f"{name.capitalize()} direct              24/24 outputs unchanged, 14 correct, {len(kernels)} kernels clean",
            r4.restore_checks(folder, name, current, prompt_lookup=False)]


def verify_r5(package=None, build=None, root=ROOT):
    if package is not None:
        check_package(package, build)
    folder = root / "raw"
    result = ["Glimmer R5 candidate on gfx1151, compared with R4"]
    for size in (8192, 65536, 96682):
        result.append(source_measurement(folder, "mixed", size))
    for size in (8192, 65536):
        result.append(source_measurement(folder, "native", size))
    result.append("Independent comparisons with matched R4 controls")
    for change in SEPARATE:
        result.append(source_measurement(folder, "mixed", 65536, label=change))
    result.extend([short_series(folder), retrieval(folder)])
    result.extend(kernel_checks(folder))
    result.extend(profiles(folder))
    result.extend([numerical_checks(folder), branching(folder)])
    for name in WORKERS:
        result.extend(validate_worker(folder, name))
    result += ["Exploratory 8K series with overlapping compiler activity",
               source_measurement(folder, "mixed", 8192, label="exploratory")]
    return result
