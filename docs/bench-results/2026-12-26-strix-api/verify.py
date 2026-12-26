"""Recalculate the 26 December results with Python 3.10+ and the standard library."""
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools/tiercel"))
import api_check
from maintenance_check import FLASH, FLASH_SOURCE, NATIVE, QWEN


def read(name):
    return json.loads((HERE / "raw" / (name + ".json")).read_text(encoding="utf-8"))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def contracts():
    old, new, missing = [read(k) for k in ("before", "after", "unavailable")]
    api_check.verify(new)
    require(old["plain_tools"] == new["plain_tools"], "plain Responses changed")
    require(old["json_tools"] == dict(total=480, ordered=224, deltas=804, immediate=0), "old stream control")
    for route in ["chat/completions", "responses"]:
        require(old["schemas"][route] == dict(status=[200] * 5 + [502], streamed=["delivered"] * 2,
                                               strict_without_validator=[200] * 2), "old schema control")
        require(missing["schemas"][route] == dict(status=[400] * 6, streamed=[400] * 2,
                                                   strict_without_validator=[400] * 2), "missing validator")
    print("JSON tools, in order   224/480 -> 480/480")
    print("On-time text deltas     0/804 -> 804/804")
    print("Strict schema          4/4 invalid objects accepted -> 0/4 on each endpoint")


def workers():
    for model, expected in (("flash", FLASH), ("qwen4", QWEN), ("glimmer", NATIVE)):
        sample = read(model)
        require(sample["binary_sha256"] == expected, model + " executable")
        rows = sample["requests"]
        require(sample["video_status"] == 400, "video")
        require(rows[-2]["answer"] == "391" and rows[-2]["first_content_s"] is not None, "stream")
        require(rows[-1]["answer"] == {"outcome": "hold"}, "strict response")
        require(all(r["finish"] == "stop" for r in rows), "stop")
    a, b = read("glimmer-before"), read("glimmer")
    for run, counts in ((a, [0, 2010, 2010, 2010, 2010, 2010]), (b, [0, 2010, 0, 2010, 0, 2010])):
        require(run["binary_sha256"] == NATIVE, "native control")
        rows = run["requests"][:6]
        require([r["cached_tokens"] for r in rows] == counts, "cache_prompt")
        require(all(r["prompt_tokens"] == 2010 and r["answer"] == "ORANGE" and r["generated_tokens"] == 170
                    for r in rows), "identical Glimmer workload")
    f = read("flash-ring")
    require(f["pin"] == FLASH_SOURCE and f["same_sdk_rebuilds"] == [FLASH] * 2, "Flash builds")
    require(f["draft_projection"].startswith("PASS: 96 of 96"), "drafter")
    for mode, n in [(0, 1), (1, 3)]:
        control = f[f"tokens_only_log_{mode}"]
        new = f[f"with_images_log_{mode}"]
        require([x.rsplit(" ", 1)[0] for x in new] == [x.rsplit(" ", 1)[0] for x in control], "control labels")
        require(sum(x.endswith(" FAIL") for x in control) == n and all(x.endswith(" ok") for x in new),
                "image ring test")
    f = read("flash")
    require(f["colors"] == ["red", "blue", "red", "blue", "red"], "image swaps")
    require([r["cached_tokens"] for r in f["requests"][:5]] == [0, 42, 42, 42, 42], "image prefix")
    print("All three workers      stream, strict answer and video checks passed")
    print("Flash-Next             5/5 colours, both draft history modes passed")
    print("Glimmer                0 cached on both forced reads, 2,010 on all three returns")


def flash_text():
    data = read("flash-text")
    previous = "bd978cd973f1829beaee11bb023973a2272dcf16e9c84e29dfd621d2ee2934a5"
    require(data["workers"] == {"previous": previous, "candidate": FLASH}, "Flash executables")
    require((data["loop_passes"], data["spec"], data["context"]) == (2, 8, 8192), "Flash parameters")
    for sha, ids in data["outputs"].items():
        require(hashlib.sha256(struct.pack("<32I", *ids)).hexdigest() == sha, "Flash output IDs")
    expected = [("default", "previous"), ("default", "candidate"), ("default", "previous"),
                ("fixed", "candidate"), ("fixed", "previous"), ("no-drafter", "previous"),
                ("traced", "candidate"), ("traced", "previous")]
    comparisons = data["experiments"]
    require([(e["policy"], e["order"][0]) for e in comparisons] == expected, "Flash controls")
    observed = {}
    for i, exp in enumerate(comparisons):
        require(exp["prompts"] == ("shorter" if i else "longer"), "Flash prompt group")
        prompts = data["prompts"][exp["prompts"]]
        require([p["case"] for p in prompts] ==
                ["first", "repeat", "tail", "other", "return", "replaced", "flag-replay"], "Flash order")
        require(prompts[-1]["cache_prompt"] == 0 and prompts[0]["sha256"] == prompts[-1]["sha256"],
                "raw flag control")
        draft = exp["policy"] != "no-drafter"
        require(exp["drafter"] == ("dflash2" if draft else "none"), "Flash drafting mode")
        require(sorted(exp["order"]) == ["candidate", "previous"], "Flash launch order")
        for who in exp["order"]:
            rows = exp[who]["runs"]
            reused = [0, 43, 0, 0, 43, 0, 43] if i else [0, 302, 0, 0, 302, 0, 302]
            constrained = i == 0 and who == "candidate"
            if constrained:
                reused[4] = reused[6] = 0
            require([r["reused"] for r in rows] == reused, "Flash reuse")
            require(exp[who]["parking_declined_by_cgroup"] == (5 if constrained else 0), "parking")
            observed[i, who] = [data["outputs"][r["output_sha256"]] for r in rows]
            for row in rows:
                require(row["finish"] == "length" and 0 <= row["accepted"] <= row["proposed"],
                        "Flash counters")
                require((row["proposed"] > 0) == draft, "Flash proposals")
                if exp["policy"] != "default":
                    require(sum(w - 1 for w, _, _ in row["rounds"]) == row["proposed"] and
                            sum(a for _, a, _ in row["rounds"]) == row["accepted"], "Flash trace")
        diff = {}
        for j, (a, b) in enumerate(zip(observed[i, "previous"], observed[i, "candidate"])):
            if a != b:
                diff[j] = next(k for k in range(32) if a[k] != b[k])
        require(diff == ({3: 29, 4: 4, 5: 9, 6: 4} if i == 1 else {}), "Flash first differences")
        if exp["policy"] != "default":
            same = all(a["rounds"] == b["rounds"]
                       for a, b in zip(exp["previous"]["runs"], exp["candidate"]["runs"]))
            require(same == (i != 6), "Flash window comparison")
        print(f"Flash {exp['prompts']} {exp['policy']} {exp['order'][0]} first, "
              f"{7-len(diff)}/7 equal sequences, first differing indices {diff}")
    require(observed[1, "candidate"] != observed[2, "candidate"] == observed[1, "previous"],
            "same binary produced both short results")
    require(observed[3, "candidate"] == observed[4, "candidate"], "fixed cost repeat")


def native():
    reads = read("native-reads")
    for tokens in (8192, 65536):
        data = read(f"native-{tokens}")
        ref = HERE.parent / "2026-12-22-glimmer-r5-gfx1151" / "raw" / f"trace-r5-{tokens}.json"
        require(json.loads(ref.read_bytes())["prompt_sha256"] == data["prompt_sha256"], "prompt")
        require(data["binary_sha256"] == NATIVE and data["precision"] == "native", "wrong worker")
        done = reads[str(tokens)].split()
        require(done[:3] == ["DONE", "0", str(tokens)] and done[5] == "prefill", "read")
        require(data["batches"] == [2048] * (tokens // 2048), "prefill batches")
        kernels = data["kernels"]
        total = sum(v["ns"] for v in kernels.values())
        require(total + data["gap_ns"] == data["span_ns"] and data["gap_ns"] >= 0, "span")
        require(not any(k.startswith("GemmKernel4") for k in kernels), "mixed path")
        projection = sum(v["ns"] for k, v in kernels.items() if k.startswith("GemmKernel<128,"))
        global_ns = sum(v["ns"] for k, v in kernels.items() if k.startswith(("WholeKernel", "StageKv")))
        read_s = float(done[3]) / 1000
        print(f"Native {tokens:>6,} tokens   {read_s:.3f} s ({tokens / read_s:.1f} tok/s under profiling), "
              f"128-token GEMMs {projection / 1e9:.3f} s ({100 * projection / total:.2f}% of GPU time), "
              f"global + staging {global_ns / 1e9:.3f} s")


def router():
    bench = read("router")
    tests = {d["name"]: d for d in bench["tests"]}
    base = tests["profile-pinned"]
    require(base["binary_sha256"] == QWEN and len(base["runs"]) == 7, "reference")
    for d in tests.values():
        require(d["context"] == 8192 and d["mtp_width"] == 3, "profile")
        require(len(d["runs"]) == (2 if d["mode"] == "trace" else 7), "request count")
        for a, b in zip(base["runs"], d["runs"]):
            require(all(a[k] == b[k] for k in ("id", "fresh", "generated", "prompt_sha256", "output_sha256", "accepted")),
                    d["name"] + " replay")
            require(b["reused"] == 0 and b["finish"] == "length" and b["generated"] == (48 if not b["id"] else 128), "cap")
    require(sum(len(d["runs"]) for d in tests.values()) == 144, "protocol record count")
    print("Qwen4 protocol         144/144 uncached requests ended at their cap")
    audit = bench["audit"]
    require(set(audit) == set("12345"), "audit widths")
    for width, v in audit.items():
        require(v["calls"] == v["plans"] == v["gates"] > 0, "audit count")
        require(all(v[k] == 0 for k in ("counter_errors", "logit_bit_changes", "aux_bit_changes", "id_changes",
                                        "weight_bit_changes", "plan_errors", "boundary_changes", "pointer_changes",
                                        "membership_errors")), "router changed work")
        require(bool(v["positional_changes"]) == (width == "5"), "batch order")
    rows = sum(int(k) * v["calls"] for k, v in audit.items())
    print(f"Router audit           {rows * 256:,} logits, {rows * 8:,} expert IDs and weights, "
          f"{audit['5']['positional_changes']:,} positions reordered at width 5")
    trace = read("router-trace")
    for name in ("baseline", "fused"):
        ms = sum(v[name + "_ns"] for v in trace.values()) / 1e6
        print(f"Router {name:<10}    {sum(v['calls'] for v in trace.values()):,} calls in {ms:.3f} GPU ms")

    def score(name):
        return tests[name]["runs"][1:]

    for name in ("profile-pinned", "profile-fused"):
        runs = score(name)
        print(f"{name:<22} {statistics.mean(r['router_ms_per_window'] for r in runs):.3f} ms/window, "
              f"{sum(r['accepted'] for r in runs)} accepted of {sum(r['proposed'] for r in runs)} proposed")
    modes = sorted(k for k in tests if k.startswith("steady-"))
    require([tests[k]["kind"] for k in modes] == "off on on off on off off on".split(), "order")
    modes += ["repeat-1-off", "repeat-2-on"]
    require(len({tests[k]["binary_sha256"] for k in modes}) == 1, "toggle must use a single binary")
    quiet = [k for k in modes if not tests[k]["period"]["glimmer_progress_lines"]]
    require(quiet == modes[:6] + modes[-2:], "wrong overlap control")
    require([tests[k]["kind"] for k in quiet] == "off on on off on off off on".split(), "order")
    for mode in ("off", "on"):
        group = [score(k) for k in quiet if tests[k]["kind"] == mode]
        elapsed = [sum(r["wall_s"] for r in rr) for rr in group]
        decode = [sum(r["decode_ms"] for r in rr) / 1000 for rr in group]
        print(f"Fusion {mode:<3} (quiet)     four runs of 768 IDs each, mean decode {statistics.mean(decode):.5f} s, "
              f"mean wall {statistics.mean(elapsed):.5f} s (range {min(elapsed):.4f} to {max(elapsed):.4f})")
        other, = [score(k) for k in modes if k not in quiet and tests[k]["kind"] == mode]
        print(f"Fusion {mode:<3} (overlap)   {sum(r['decode_ms'] for r in other) / 1000:.4f} s decode, "
              f"{sum(r['wall_s'] for r in other):.4f} s wall")


if __name__ == "__main__":
    contracts()
    workers()
    flash_text()
    native()
    router()
