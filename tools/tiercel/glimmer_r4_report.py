"""Check the Glimmer R4 worker and measured controls without a GPU or weights."""
import hashlib
import re
import struct
from statistics import mean
from pathlib import Path

from glimmer_kernel_audit import flagged
from glimmer_report import SOURCE, aggregate, identical, indexed, paired, rate, read, require
from glimmer_r3_report import MIXED as OLD_MIXED, NATIVE as OLD_NATIVE, WORKER, sha

ROOT = Path(__file__).resolve().parents[2] / "docs/bench-results/2026-12-21-glimmer-r4-gfx1151"
MODEL = "e88cc56961804482520df82a85ec7bebe83a6dea"
MIXED = "9a84774275d36ba8145172774e8b5b522900d7de444fc4d29ca6f3f4cb4765b1"
NATIVE = "f276ca8d15ccf5a4ccb81d77724cbfc9cf3b9a864b1f7b873c5210cdaddc743f"
KV = "int4_global_f16_window"


def check_package(package, build):
    expected = dict(prefill="gfx1151-r4-mixed", default_precision="mixed", mixed_worker=WORKER,
                    native_worker=WORKER + "-native", mixed_chunk=2048, experimental_a4="all",
                    mixed_text_only=True, status="experimental", model_source=MODEL, kv_dtype=KV,
                    long_segment_keys=256, prompt_lookup_default=False,
                    checkpoints="tools/tiercel/glimmer_weights.json")
    require(re.fullmatch(r"[a-f0-9]{40}", build["source"]), "bad R4 source commit")
    for key, value in expected.items():
        require(type(build[key]) is type(value) and build[key] == value, f"invalid R4 metadata: {key}")
    require(sha(package / WORKER) == build["binary_sha256"] == MIXED, "unexpected R4 mixed binary")
    require(sha(package / (WORKER + "-native")) == build["native_binary_sha256"] == NATIVE,
            "unexpected R4 native binary")


def source_measurement(folder, size):
    rows = {OLD_MIXED: [], MIXED: []}
    returns = {OLD_MIXED: [], MIXED: []}
    snapshots, states = {}, {}
    baseline = None
    context = 262144 if size == 8192 else 131072
    for name, binary in (("a-r3", OLD_MIXED), ("b-r4", MIXED), ("c-r4", MIXED), ("d-r3", OLD_MIXED)):
        data = read(folder / f"src-{size}-{name}.json")
        cfg = dict(field.split("=", 1) for field in data["info"].split() if "=" in field)
        require(data["binary_sha256"] == binary and data["passed"] and data["source"] == SOURCE
                and data["context"] == context and data["suite"] == "source" and not data["prompt_lookup"]
                and cfg["kv_dtype"] == (KV if binary == MIXED else "f16")
                and cfg["parallel"] == "1" and cfg["experimental_a4"] == "all" and cfg["drafter"] == "dflash2"
                and cfg["conversation_cache_mib"] == "2048" and cfg["chunk"] == "2048" and data["draft"],
                f"wrong source control: {name}")
        r = indexed(data["runs"])
        require(list(r) == ["warm", "cold", "repeat", "displace", "return"], "unexpected request order")
        if baseline is None:
            baseline = data["runs"]
        else:
            paired(baseline, data["runs"])
        cold = r["cold"]
        require(cold["fresh"] == cold["prompt"] == size and cold["reused"] == 0 and cold["tokens"] > 0,
                "bad cold read")
        require(cold["request"] == dict(cap=128, options="cache_prompt=1 dflash2=1 temperature=0", stop=None),
                "unexpected source sampling")
        identical(cold, r["repeat"], r["return"])
        for hit in (r["repeat"], r["return"]):
            require(hit["fresh"] == 0 and hit["reused"] == size and hit["request"] == cold["request"],
                    "wrong cached return")
        for case in data["runs"][1:]:
            require(case["cache_bytes"] == cold["cache_bytes"] > 0 and case["entries"] == 1,
                    "inconsistent parked snapshot")
        rate(cold, "fresh", "prompt_ms", "prefill_tps")
        rate(cold, "tokens", "decode_ms", "decode_tps")
        states.setdefault(binary, int(cfg["state_bytes"]))
        snapshots.setdefault(binary, cold["cache_bytes"])
        require(states[binary] == int(cfg["state_bytes"]) and snapshots[binary] == cold["cache_bytes"],
                "repeat allocation changed")
        rows[binary].append(cold)
        returns[binary].append(r["return"]["ttft_s"])
    # 13 global layers. Two heads take 1,024 FP16 bytes at each position,
    # against 320 bytes of packed KV and parameters. All other terms cancel.
    saved_per_position = 13 * (1024 - 320)
    require(states[OLD_MIXED] - states[MIXED] == context * saved_per_position,
            "inconsistent session reduction")
    require(snapshots[OLD_MIXED] - snapshots[MIXED] == size * saved_per_position,
            "inconsistent snapshot reduction")

    def decode(records):
        return 1000 * sum(r["tokens"] for r in records) / sum(r["decode_ms"] for r in records)

    return (f"{size:,} source, 2 reads each   {aggregate(rows[OLD_MIXED]):,.2f} -> {aggregate(rows[MIXED]):,.2f} tok/s",
            f"Decode on cold requests    {decode(rows[OLD_MIXED]):.2f} -> {decode(rows[MIXED]):.2f} tok/s",
            f"Return, mean to token      {1000 * mean(returns[OLD_MIXED]):.2f} -> {1000 * mean(returns[MIXED]):.2f} ms",
            f"Parked prompt, bytes       {snapshots[OLD_MIXED]:,} -> {snapshots[MIXED]:,}",
            f"Session at {context:,}, bytes  {states[OLD_MIXED]:,} -> {states[MIXED]:,}")


def lookup_checks(folder):
    base = None
    edits = {False: [], True: []}
    for name in ("off1", "on1", "on2", "off2"):
        enabled = name.startswith("on")
        data = read(folder / f"edit-{name}.json")
        require(data["passed"] and data["binary_sha256"] == MIXED and data["draft"]
                and data["suite"] == "lookup" and data["prompt_lookup"] == enabled
                and f"prompt_lookup={int(enabled)}" in data["info"].split(), "wrong lookup control")
        rows = data["runs"]
        require(list(indexed(rows)) == [f"{k}-{s}" for s in ("greedy", "seeded") for k in ("edit", "code", "prose")],
                "unexpected lookup cases")
        require(sum(x["tokens"] for x in rows) == 1600, "incomplete lookup run")
        if base is None:
            base = rows
        paired(rows, base)
        for r, ref in zip(rows, base):
            if not enabled:
                require(r.get("lookup_accepted", 0) == r.get("lookup_offered", 0) == 0,
                        "lookup active in off control")
            require(r["request"] == ref["request"] and r["fresh"] == r["prompt"] and not r["reused"],
                    "lookup trial changed prompt or settings")
            rate(r, "tokens", "decode_ms", "decode_tps")
            if r["label"].startswith("edit-"):
                edits[enabled].append(r)
                if enabled:
                    require(0 < r["lookup_accepted"] <= r["lookup_offered"] <= r["offered"], "no lookup match")

    for k in ("lookup_accepted", "lookup_offered"):
        require(sum(r[k] for r in edits[True]) == 1440, "edit copy count changed")

    def tps(cases):
        return 1000 * sum(r["tokens"] for r in cases) / sum(r["decode_ms"] for r in cases)

    return f"Edit decode, 4 reads each  {tps(edits[False]):.2f} -> {tps(edits[True]):.2f} tok/s"


def numerical_checks(folder):
    data = read(folder / "numerics.json")
    for key, length in (("decode", 64), ("prefill", 256)):
        tokens = list(map(int, (folder.parent / "inputs" / f"{key}.ids").read_text().split()))
        require(len(tokens) == length and all(0 <= i < 202048 for i in tokens), "wrong input token IDs")
        digest = hashlib.sha256(struct.pack(f"<{length}I", *tokens)).hexdigest()
        require(data[key + "_input"] == dict(tokens=length, sha256=digest), "input digest mismatch")
    old, new = data["control"]["r3"], data["control"]["r4"]
    require(old["logits"] == new["logits"] and old["compare"] == new["compare"], "score reference drift")
    for name in ("cpu", "native"):
        item = new["logits"][name]
        require(item["count"] == 64 * 202048 and re.fullmatch(r"[a-f0-9]{64}", item["sha256"]),
                "bad decode output")
    expected = [(w, a) for w in (1, 2, 5, 13, 16) for a in (0, 1)]
    for run in (old, new):
        rows = run["verification"]
        require([(v["width"], v["assistant"]) for v in rows] == expected
                and all(v["rows"] == 64 and v["changed"] == 0 for v in rows), "verification widths disagree")
        require(run["tails"] == [127, 128, 129, 1993, 2048], "tail tests missing")

    def scores(run):
        return [(r["width"], r["count"], r["sha256"]) for r in run["prefill"]]

    widths = scores(new)
    sizes = [16, 17, 31, 32, 33, 42, 63, 64, 65, 127, 128, 129, 256, 512, 1993, 2048]
    require(widths == scores(old) and [w for w, _, _ in widths] == sizes, "native prefill scores differ")
    for w, n, digest in widths:
        require(n == min(w, 256) * 202048 and re.fullmatch(r"[a-f0-9]{64}", digest), "wrong prefill dimensions")
    return f"Native prefill             {sum(x[1] for x in widths):,} matching scores across 16 widths"


def rotation(folder):
    mib = 1024 * 1024
    reference = read(folder / "pressure-r3.json")["runs"]

    def trial(data, binary, budget, snapshot):
        fields = {f"conversation_cache_mib={budget}", "conversation_cache_slots=4", "gdsf=1",
                  "parallel=1", "drafter=dflash2", "experimental_a4=all"}
        require(data["binary_sha256"] == binary and data["passed"] and data["suite"] == "pressure"
                and data["draft"] and not data["prompt_lookup"] and data["context"] == 131072
                and fields <= set(data["info"].split()), "different cache pressure")
        rows = data["runs"]
        require(list(indexed(rows)) == [f"{c}-{n}" for n in range(3) for c in ("ORANGE", "PURPLE", "YELLOW")],
                "different rotation")
        require(len({x["prompt_sha256"] for x in rows[:3]}) == 3, "repeated pressure inputs")
        capacity = min(3, (budget * mib) // snapshot)
        require(capacity in (2, 3), "wrong working set")
        for i, (row, old) in enumerate(zip(rows, reference)):
            identical(row, old, rows[i % 3])
            require(row["entries"] == min(capacity, i + 1)
                    and row["cache_bytes"] == row["entries"] * snapshot
                    and row["evictions"] == (max(0, i - 1) if capacity == 2 else 0),
                    "wrong resident count, snapshot size or evictions")
            require(row["correct"] and row["tokens"] == 3 and row["request"] == old["request"]
                    and row["prompt"] == row["fresh"] + row["reused"] == 8192
                    and row["reused"] == (8192 if capacity == 3 and i >= 3 else 0),
                    "bad rotation return")
            require(0 < row["ttft_s"] <= row["wall_s"], "invalid rotation timing")
        return sum(r["reused"] > 0 for r in rows), sum(r["ttft_s"] for r in rows[3:])

    hits, delays, cutoffs = [], [], []
    for name, binary in (("r3", OLD_MIXED), ("r4", MIXED)):
        data = read(folder / f"pressure-{name}.json")
        snapshot = data["runs"][0]["cache_bytes"]
        require(snapshot > 0, "missing snapshot size")
        count, delay = trial(data, binary, 640, snapshot)
        hits.append(count)
        delays.append(delay)
        threshold = (3 * snapshot + mib - 1) // mib
        cutoffs.append(threshold)
        for budget, expected in ((threshold - 1, 0), (threshold, 6)):
            edge = read(folder / f"pressure-{name}-{budget}.json")
            require(trial(edge, binary, budget, snapshot)[0] == expected, "capacity control failed")
    require(hits == [0, 6] and cutoffs == [735, 521], "unexpected rotation thresholds")
    return (f"640 MiB, 3 x 8192 tokens   {hits[0]}/6 -> {hits[1]}/6 parked returns"
            f", {delays[0]:.4f} -> {delays[1]:.4f} s combined first-token time\n"
            f"Three snapshots fit at    {cutoffs[0]} -> {cutoffs[1]} MiB, tested both sides of each cutoff")


def kernel_timings(folder):
    record = read(folder / "numerics.json")["wave_test"]
    require(record["result"] == "455 paired cases, 108126208 attention values matched byte for byte"
            and record["negative_control"] == "nearly constant KV group lost magnitude",
            "wave or near-constant control missing")
    rows = read(folder / "wave.json")["pairs"]
    require(len(rows) == 15, "missing attention timings")
    for row in rows:
        for key in ("ref_ms", "wave_ms"):
            require(len(row[key]) == 10 and all(0 < ms < 1000 for ms in row[key]), "bad HIP timing")

    def times(n):
        candidates = [r for r in rows if r["packed"] and r["first_position"] == 96682 and r["rows"] == n]
        require(len(candidates) == 1, "missing packed attention timing")
        return [1000 * sum(candidates[0][key]) / 10 for key in ("ref_ms", "wave_ms")]

    a, b = times(1)
    c, d = times(16)
    return f"Attention at 96,682       {a:.1f} -> {b:.1f} us (1 row), {c:.1f} -> {d:.1f} us (16 rows)"


def restore_checks(folder, name, current, *, prompt_lookup=True):
    data = read(folder / f"resume-{name}.json")
    require(data["mode"] == "resume" and data["binary_sha256"] == current and len(data["runs"]) == 32,
            "wrong resume control")
    for i in range(0, 32, 4):
        base, switch, replay, cold = data["runs"][i:i + 4]
        require([switch["label"], replay["label"], cold["label"]] == ["unrelated", "restored", "from_start"]
                and cold["fresh"] == cold["prompt"] and cold["reused"] == 0
                and replay["fresh"] + replay["reused"] == replay["prompt"] > base["prompt"]
                and 0 <= base["prompt"] - replay["reused"] <= (511 if name == "mixed" else 0),
                "bad prefix reuse")
        identical(replay, cold)
    control, spec = [read(folder / f"{name}-{suffix}.json") for suffix in ("plain", "plus")]
    for item in (control, spec):
        require(item["binary_sha256"] == current and item["passed"], "wrong target-only comparison")
    targets, results = [indexed(r["runs"]) for r in (control, spec)]
    require("drafter=none" in control["info"].split() and {"drafter=dflash2", f"prompt_lookup={int(prompt_lookup)}"}
            <= set(spec["info"].split()), "missing speculative control")
    count = 0
    for task in ("code", "maths", "prose"):
        for t in ("0", "0.8"):
            k = f"{task}_t{t}"
            a, b, d = targets[k + "_plain"], results[k + "_plain"], results[k + "_draft"]
            identical(a, b, d)
            require(a["offered"] == b["offered"] == 0 < d["offered"], "wrong speculation settings")
            count += d["tokens"]
    require(spec["matched_target_tokens"] == count == 576, "incorrect target-only token count")
    identical(results["A_continued"], results["A_continued_cold"])
    require(results["stop_prefill"]["finish"] == "stop" and results["stop_prefill"]["tokens"] == 0
            and results["A_continued"]["reused"] == 8192, "cancellation or restore failed")
    http = read(folder / f"http-{name}.json")
    requests = indexed(http["requests"])
    require(http["passed"] and http["binary_sha256"] == current and http["prompt_lookup"] is prompt_lookup
            and http["effort"] == "xhigh" and http["context"] == 262144
            and {"stream", "forced", "forced_result", "automatic", "automatic_result",
                 "choose_read_auto", "choose_read_required", "messages"} <= requests.keys(), "HTTP control missing")
    for key in ("long_A", "long_B"):
        r = requests[key]
        require(r["correct"] and r["cached_tokens"] == 0 and r["prompt_tokens"] == 19090, "wrong cold start")
    follow = requests["long_A_followup"]
    require(follow["correct"] and follow["cached_tokens"] == 19090 and follow["prompt_tokens"] == 19120,
            "wrong HTTP continuation")
    for key in ("long_A_parked", "long_B_parked"):
        r = requests[key]
        require(r["correct"] and r["cached_tokens"] == r["prompt_tokens"] == 19090, "HTTP restore failed")
    return f"{name.capitalize()} replays             8 suffix checks, {count} target-only IDs, {len(requests)} HTTP requests"


def branch_checks(folder):
    control = None
    for name in ("base", "on", "solo"):
        data = read(folder / f"check-branch-{name}.json")
        require(data["passed"] and data["suite"] == "branch" and data["binary_sha256"] == MIXED
                and data["draft"] == (name != "solo") and data["prompt_lookup"] == (name != "base"),
                "unexpected lookup cancellation setup")
        rows = data["runs"]
        require(list(indexed(rows)) == ["interrupted", "edited", "parked", "uncached", "sibling"],
                "incomplete branch check")
        stop, other, parked, fresh, sibling = rows
        require(stop["finish"] == "stop" and stop["request"]["stop"] == 64 <= stop["tokens"] < stop["request"]["cap"]
                and fresh["offered"] == fresh["reused"] == 0 and other["sha256"] != fresh["sha256"],
                "branch or STOP control failed")
        for cold, warm in ((other, sibling), (fresh, parked)):
            identical(cold, warm)
            require(cold["reused"] == warm["fresh"] == 0 and warm["reused"] == cold["prompt"],
                    "incorrect branch cache hit")
        if control is None:
            control = rows[1:]
        else:
            require(data["matched_tokens"] == sum(x["tokens"] for x in rows[1:]) == 1536
                    and parked["lookup_accepted"] > 0, "missing lookup activity after STOP")
            paired(rows[1:], control)


def opencode_checks(root):
    """Match the isolated client's recorded inputs and outputs to the file fixtures."""
    def digest(blob):
        return hashlib.sha256(blob).hexdigest()

    prompt = (root / "opencode/prompt.txt").read_bytes().rstrip(b"\n")
    expected = {"temperature": 0, "top_p": 0.95, "top_k": 20, "min_p": 0, "presence_penalty": 0,
                "repeat_penalty": 1, "chat_template_kwargs": {"enable_thinking": True}}
    client = None
    outputs = []
    for case, order in (("short", ["oc1-off", "oc1-on", "oc2-on", "oc2-off"]),
                        ("long", ["longlines-on", "longlines-off"])):
        source = (root / f"opencode/{case}.txt").read_bytes()
        target = source.replace(b"process_item_08", b"calculate")
        require(source.count(b"process_item_08") == 1, "wrong OpenCode fixture")
        times = {True: [], False: []}
        for label in order:
            data = read(root / f"raw/{label}.json")
            enabled = label.endswith("-on")
            if client is None:
                client = (data["client_sha256"], data["image"])
            require(client == (data["client_sha256"], data["image"]) and data["worker_sha256"] == MIXED
                    and data["body"] == expected and data["effort"] == "xhigh" and data["lookup"] == enabled
                    and {"drafter=dflash2", "experimental_a4=all", f"prompt_lookup={int(enabled)}"}
                    <= set(data["profile"].split()), "OpenCode controls changed")
            require(data["rc"] == 0 and data["tools"] == [["read", "completed"], ["write", "completed"]]
                    and data["exact"] and data["original_ok"] and data["no_extra_files"],
                    "OpenCode task incomplete")
            require(data["prompt_sha256"] == digest(prompt) and data["source_sha256"] == digest(source)
                    and data["source_bytes"] == len(source)
                    and data["actual_sha256"] == data["expected_sha256"] == digest(target)
                    and data["actual_bytes"] == data["expected_bytes"] == len(target), "OpenCode file mismatch")
            require(data["elapsed_s"] > 0 and data["runs"], "missing OpenCode timings")
            times[enabled].append(data["elapsed_s"])
            for row in data["runs"]:
                if enabled:
                    require(0 <= row["lookup_accepted"] <= row["lookup_offered"] <= row["offered"]
                            and row["lookup_accepted"] <= row["accepted"], "invalid OpenCode proposal count")
            if not label.startswith("oc1-"):
                shape = data["read_shape"]
                require(shape["numbered_rows"] == shape["rows_in_file"] == len(source.splitlines())
                        and 0 < shape["max_exact_read_to_write"] < shape["max_exact_source_to_write"],
                        "missing numbered file comparison")
        off, on = [sum(times[k]) / len(times[k]) for k in (False, True)]
        outputs.append(f"OpenCode, {case} lines       {off:.3f} -> {on:.3f} s with lookup, {len(target)} bytes correct")
    return outputs


def segment_control(folder):
    record = read(folder / "gufo-64k.json")
    default = read(folder / "src-65536-b-r4.json")
    configs = read(folder / "configurations.json")
    current, alternate = configs["candidate"], configs["long-segments"]
    require(current["mixed"] == MIXED and current["native"] == NATIVE
            and not current["flags"]["STRATA_MUSE_LONG_SEGMENTS"] and len(current["passed_seconds"]) == 12
            and {**current["flags"], "STRATA_MUSE_LONG_SEGMENTS": True} == alternate["flags"]
            and current["passed_seconds"].keys() == alternate["passed_seconds"].keys(),
            "candidate or long-segment build flags changed")
    require(record["passed"] and record["binary_sha256"] == alternate["mixed"] != MIXED
            and all(record[k] == default[k] for k in ("source", "date_in_template", "suite", "profile",
                                                     "context", "draft", "prompt_lookup")),
            "different long attention control")
    r, base = [indexed(d["runs"]) for d in (record, default)]
    identical(r["cold"], r["repeat"], r["return"])
    require(all(r["cold"][k] == base["cold"][k] for k in ("request", "fresh", "reused", "prompt", "prompt_sha256"))
            and r["cold"]["sha256"] != base["cold"]["sha256"], "expected alternate reductions to change the answer")
    return "1,024-key experiment       different greedy output at 65,536 tokens, excluded from the package"


def verify_r4(package=None, build=None, root=ROOT):
    if package is not None:
        check_package(package, build)
    folder = root / "raw"
    result = ["Glimmer R4 candidate on gfx1151, compared with R3"]
    for n in (8192, 65536, 96682):
        result.extend(source_measurement(folder, n))
    result.extend([rotation(folder), numerical_checks(folder), kernel_timings(folder), lookup_checks(folder)])
    result.append(segment_control(folder))
    branch_checks(folder)
    result.extend(opencode_checks(root))
    workers = read(folder / "workers.json")
    for name, old, current, kernels in (("mixed", OLD_MIXED, MIXED, 53), ("native", OLD_NATIVE, NATIVE, 48)):
        require(workers[name] == dict(r3=old, r4=current), "wrong control digest")
        audit = read(folder / f"isa-{name}.json")
        require(audit["binary_sha256"] == current and audit["architecture"] == "gfx1151" and audit["images"] == 7
                and len(audit["kernels"]) == kernels and not any(flagged(x) for x in audit["kernels"]),
                "incomplete or failed kernel audit")
        a, b = [read(folder / f"direct-{name}-{v}.json") for v in ("r3", "r4")]
        require(a["binary_sha256"] == old and b["binary_sha256"] == current and a["mode"] == b["mode"] == "direct"
                and a["options"] == b["options"] and len(indexed(a["runs"])) == len(b["runs"]) == 24,
                "changed direct-answer controls")
        paired(a["runs"], b["runs"])
        for trial in (a, b):
            require(trial["score"] == sum(x["success"] for x in trial["runs"]) == 14
                    and trial["total"] == 24, "direct grade changed")
        for before, after in zip(a["runs"], b["runs"]):
            require(all(before[k] == after[k] for k in ("success", "expected", "answer_sha256", "answered")),
                    "direct answers differ")
        result.append(restore_checks(folder, name, current))
        result.append(f"{name.capitalize()} direct answers     24 matching sequences, {kernels} kernels checked")
    return result
