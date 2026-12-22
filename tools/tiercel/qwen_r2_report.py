"""Recompute the Skeptikal Qwen R2 evidence offline. No models or GPU needed."""
import argparse
import hashlib
import json
import math
import re
import tarfile
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "docs" / "bench-results" / "2026-12-22-qwen-r2-gfx1151"
MODELS = {"q4": "qwen4-q8-bf16", "flash": "flash-next-t2"}
SHAPES = (1024, 4089, 4096)
CONTEXTS = (4096, 65536, 131072, 260096)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def check_contents(archive, rec, meta):
    """Match both manifests and hash the actual worker. Never extract the archive to disk."""
    base = archive.name.removesuffix(".tar.gz") + "/"
    manifest, hashed = {}, {}
    with tarfile.open(archive, "r|gz") as pkg:
        for entry in pkg:
            if entry.isdir():
                continue
            require(entry.isfile() and entry.name.startswith(base), "unexpected archive entry")
            name = entry.name[len(base):]
            require(name not in hashed and ".." not in name.split("/"), "duplicate or invalid entry")
            with pkg.extractfile(entry) as stream:
                if name == "SHA256SUMS":
                    require(not manifest, "duplicate manifest")
                    for line in stream.read().decode("utf-8").splitlines():
                        value, member = line.split("  ./", 1)
                        require(member not in manifest, "duplicate checksum")
                        manifest[member] = value
                elif name == "BUILD.json":
                    raw = stream.read()
                    require(json.loads(raw) == meta, "packaged recipe")
                    hashed[name] = hashlib.sha256(raw).hexdigest()
                else:
                    hashed[name] = digest(stream)
    require(manifest == hashed and len(hashed) == rec["files"], "internal checksums")
    require("BUILD.json" in hashed and "start.py" in hashed and hashed.get("bin/strata") == rec["binary"],
            "missing launcher or worker mismatch")


def check_builds(builds, directory=None):
    require(set(builds) == set(MODELS.values()), "both profiles required")
    for profile, rec in builds.items():
        meta = read(HERE / "release" / (profile + ".json"))
        require((rec["binary"], rec["engine"], rec["control"]) ==
                (meta["binary_sha256"], meta["engine_source"], meta["control_source"]), profile + " pins")
        require(re.fullmatch("[0-9a-f]{64}", rec["archive"]), profile + " digest")
        if directory is not None:
            prefix = f"skeptikal-strata-{meta['upstream']}-{meta['target']}-{meta['revision']}-"
            archive = directory / (prefix + profile + ".tar.gz")
            with archive.open("rb") as stream:
                require(digest(stream) == rec["archive"], archive.name)
            check_contents(archive, rec, meta)


def check_adapter(records):
    require(set(records) == {"stock", "asis", "default", "tiled"}, "adapter controls")
    require(records["stock"] == records["asis"], "legacy factors")
    require(records["default"] == records["tiled"], "corrected default")
    require(records["stock"]["fingerprint"] != records["tiled"]["fingerprint"], "session isolation")
    for key, row in records.items():
        changed = 0 if key in ("stock", "asis") else 90
        require((row["pairs"], row["changed"], row["unchanged"], row["floats"]) ==
                (210, changed, 210 - changed, 17918976), key + " adapter")


def compare(samples, count):
    require(len(samples) == 2, "expected control and candidate")
    for series in samples:
        require(len(series) == count and all(type(x) in (float, int) and math.isfinite(x) and x > 0
                                              for x in series), "invalid or incomplete timings")
    old, new = map(median, samples)
    return old, new, 100 * (1 - new / old)


def check_projection(shapes):
    require(set(shapes) == {str(t) for t in SHAPES}, "projection shapes")
    total = 0
    for t in SHAPES:
        row = shapes[str(t)]
        require(row["seed"] == 4913 + t, "synthetic input seed")
        sizes = {"down": t * 256, "inject": t * 4}
        require(row["values_per_pair"] == sizes, "output sizes")
        for path, size in sizes.items():
            require(row["bit_mismatches"][path] == [0] * 80, f"{path} bit parity at {t} rows")
            total += size * 80
        times = row["ms_per_call"]
        old, new, saved = compare([times["library"], times["candidate"]], 80)
        print(f"HC pair, {t} rows    {old:.4f} to {new:.4f} ms    {saved:+.2f}% time saved")
    return total


def check_decode(models):
    require(set(models) == set(MODELS), "decode profiles")
    for model, report in models.items():
        for label, queries, widths, n in (
            ("attention_us", (1, 2, 4, 8), (600, 2051), 20),
            ("selection_us", (1, 4, 8), (32768, 65536, 131072, 196608, 262144), 10),
        ):
            rows = report[label]
            require(set(rows) == {f"{q}/{w}" for q in queries for w in widths}, model + " " + label)
            for key, series in rows.items():
                old, new, saved = compare(series, n)
                if key in ("4/2051", "4/131072", "8/65536", "8/131072"):
                    print(f"{model} {label} {key}    {old:.3f} to {new:.3f} us    {saved:+.2f}% time saved")


def reference_layer(rows):
    # Independent first recurrent block, three 12-row inputs, the same base weights on each side.
    require([row["seed"] for row in rows] == [0, 17, 1214], "reference seeds")
    for row in rows:
        for weights in ("exact", "gguf"):
            require(0 <= row[weights + "_fixed_matched"] < 1e-12 < row[weights + "_old_matched"],
                    "head order reference")
    before = median(row["gguf_old_matched"] for row in rows)
    after = median(row["gguf_fixed_matched"] for row in rows)
    print(f"Layer 16, fixed quantisation, relative L2    {before:.4%} to {after:.3g}")


def indexed(run):
    rows = {r["name"]: r for r in run["requests"]}
    require(len(rows) == len(run["requests"]), "duplicate request")
    require(re.fullmatch("[a-f0-9]{64}", run["worker"]), "worker digest")
    for row in rows.values():
        require(0 < row["gen"] <= row["cap"] and 0 <= row["reused"] < row["prompt_n"], "request counts")
        if row["name"] != "think":
            ids = row["token_ids"]
            require(len(ids) == row["gen"] and all(type(v) is int and v >= 0 for v in ids), "token count")
            require(hashlib.sha256(str(ids).encode()).hexdigest() == row["output_sha"], "token sequence digest")
        for field in ("prompt_sha", "output_sha"):
            require(re.fullmatch("[a-f0-9]{64}", row[field]), field)
    return rows


def number_ids(first, count):
    """The two pinned tokenizers encode digits as 15..24, space as 220 and im_end as 248046."""
    text = " ".join(str(n) for n in range(first, first + count))
    return [220 if c == " " else 15 + int(c) for c in text] + [248046]


def check_replays(report):
    adapter = report["adapter"]
    by_order = {k: indexed(v) for k, v in adapter.items()}
    require(set(by_order) == {"stock", "asis", "tiled", "reloaded"}, "adapter modes")
    require(adapter["asis"]["flags"]["LOOP_VHEAD_ORDER"] == "asis", "legacy layout")
    for mode in ("tiled", "reloaded"):
        require(adapter[mode]["flags"].get("LOOP_VHEAD_ORDER", "tiled") == "tiled", "effective tiled layout")
        require(set(by_order[mode]) == {"bypass", "double", "checkpoint", "append", "think"}, "probe set")
    require(adapter["tiled"]["fingerprint_rejection"], "legacy session accepted")
    require(by_order["reloaded"]["append"]["reused"] == 61, "corrected session restore")
    require(len({v["bypass"]["output_sha"] for v in by_order.values()}) == 1, "one-pass control")
    require(by_order["tiled"]["double"]["output_sha"] != by_order["asis"]["double"]["output_sha"],
            "missing two-pass contrast")
    require(adapter["asis"]["restore"] == [["stock", "RESTORED"]], "legacy control")
    require(adapter["tiled"]["restore"] == [["stock", "SERR"], ["correct", "RESTORED"]], "session boundary")
    require(adapter["reloaded"]["restore"] == [["correct", "RESTORED"]], "cross-process restore")
    require(by_order["tiled"]["checkpoint"]["reused"] == 0 and
            by_order["reloaded"]["checkpoint"]["reused"] == 46, "original and restored controls")
    # The second worker starts from a saved session. Compare content, not the number of reused tokens.
    require({k: (r["prompt_sha"], r["output_sha"]) for k, r in by_order["tiled"].items()} ==
            {k: (r["prompt_sha"], r["output_sha"]) for k, r in by_order["reloaded"].items()}, "corrected replay")
    for family in MODELS:
        records = report[family]
        seeds = indexed(report["seeds"][family])
        require(list(seeds) == [f"context-{n}" for n in CONTEXTS], family + " seed set")
        previous = 0
        for n in CONTEXTS:
            seed = seeds[f"context-{n}"]
            require(seed["prompt_n"] == n and seed["reused"] >= previous, "seed prefix")
            previous = n
        names = {f"{kind}-{n}" for n in CONTEXTS
                 for kind in (("saved", "edit") if family == "q4" else ("saved",))}
        reference = indexed(records["control"])
        require(set(reference) == names, family + " incomplete context grid")
        for variant, bits in (("control", "00"), ("selection", "10"), ("attention", "01"), ("both", "11")):
            flags = records[variant]["flags"]
            require(flags["SELECT_LONG"] + flags["ATTN_V3"] == bits, family + " policy mismatch")
            require(flags["SELECT_LONG_AT"] == ("65536" if family == "q4" else "131072"), "threshold")
        require(len({records[k]["worker"] for k in ("control", "selection", "attention", "both")}) == 1,
                "worker changed during " + family + " test")
        if family == "flash":
            require(all(r["flags"]["LOOP_VHEAD_ORDER"] == "tiled" for r in records.values()), "layout drift")
        else:
            require(records["both"]["flags"]["HALO_Q4_DOWN_EXACT"] == "1", "down projection disabled")
        for run in records.values():
            require(indexed(run) == reference, family + " replay mismatch")
        for key, row in reference.items():
            require(row["reused"] >= int(key.split("-")[1]), key + " did not reuse context")
            if key.startswith("edit-"):
                expected = [47, 3848, 220] + number_ids(813, 1)  # PINE 813
            else:
                expected = ([220] if family == "flash" else []) + number_ids(619, 8)
            require(row["token_ids"] == expected, family + " unexpected answer on " + key)
        print(f"{family}    {len(reference)} revisits per policy    {sum(r['gen'] for r in reference.values())} IDs")
    cold = report["flash_cold"]
    require(indexed(cold["control"]) == indexed(cold["both"]), "Flash cold input or output drift")
    flashed = indexed(cold["both"])
    require(flashed["first0"]["prompt_n"] == 131072 and flashed["first0"]["reused"] == 0, "Flash cold length")
    require(flashed["first0"]["token_ids"] == number_ids(618, 1) and
            flashed["return0"]["token_ids"] == number_ids(619, 8), "Flash cold answers")
    normal, fault = report["normal"], report["fault"]
    require(indexed(normal) == indexed(fault), "fallback changed output")
    checks = normal["projection_checks"]
    total = 0
    for t, calls in ((1024, 80), (4089, 160), (4096, 80)):
        row = checks[str(t)]
        require(row == dict(mode=2, mismatches=0, calls=calls, elements=t * calls * 256), "verification")
        total += row["elements"]
    require(normal["disabled"] == 0 and fault["disabled"] == 1, "projection fallback")
    require(fault["projection_checks"] == {"4089": dict(mode=1, mismatches=1, calls=1, elements=4089 * 256)},
            "injected mismatch was not isolated")
    injection = report["inject_fault"]
    require(indexed(normal) == indexed(injection), "injection fallback output")
    require(injection["disabled"] == 1 and injection["projection_checks"] ==
            {"4089": dict(mode=1, mismatches=1, calls=1, elements=4089 * 4)}, "injection error isolation")
    for run in (fault, injection):
        keep = run["unaffected"]
        require(set(keep) >= {"1024", "4089", "4096"} and
                all(x["mismatches"] == 0 and x["calls"] > 0 for x in keep.values()), "unrelated projection")
    print(f"{total:,} model activations checked. Both single-bit fallbacks matched the control.")


def check_cold(runs, worker):
    require(set(runs) == {"A1", "B1", "B2", "A2"}, "incomplete ABBA sequence")
    rows = {}
    counts = {1031: 1, 4096: 6, 8192: 2, 65536: 2, 131072: 1}
    for arm, run in runs.items():
        require([r["name"] for r in run["requests"]] ==
                [f"{k}-{i:02}" for i in range(12)
                 for k in (("source", "return") if i in (4, 6, 8) else ("source",))], "whole-prompt order")
        enabled = "1" if arm.startswith("B") else "0"
        require(run["worker"] == worker, "whole-prompt worker")
        require(all(run["flags"][f] == enabled for f in ("ATTN_V3", "SELECT_LONG", "HALO_Q4_DOWN_EXACT")),
                "whole-prompt flags")
        require(run["flags"]["HALO_Q4_INJECT_EXACT"] == "1" and
                run["flags"]["SELECT_LONG_AT"] == "65536", "whole-prompt fixed options")
        for name, width in (("inject", 4), ("down", 256)):
            checks = run[name]["projection_checks"]
            require(run[name]["disabled"] == 0, "automatic fallback in timed run")
            shapes = {str(n) for n in SHAPES} if name == "inject" or enabled == "1" else set()
            require(set(checks) == shapes, "projection not exercised as intended")
            for shape, item in checks.items():
                calls = item["calls"]
                require(calls >= 1 and (name == "inject" or calls == 1) and
                        item == dict(calls=calls, elements=int(shape)*width*calls, mode=1, mismatches=0),
                        "timed projection check")
        rows[arm] = indexed(run)
        for n, wanted in counts.items():
            require(sum(r["prompt_n"] == n for r in rows[arm].values()) == wanted, "missing cold samples")
        for key, r in rows[arm].items():
            require(all(math.isfinite(r[k]) and r[k] > 0 for k in ("wall_s", "decode_ms", "prefill_ms", "first_token_s")),
                    "invalid timing")
            count = 1 if key.startswith("source-") else 16
            target = 732 + int(key[-2:])
            require(r["correct"] is True and r["token_ids"] == number_ids(target, count),
                    "unexpected answer on " + key)
            if key.startswith("source-"):
                require(r["reused"] == 0, "source prompt was warm")
            else:
                require(key.startswith("return-") and r["reused"] >= 65536, "follow-up was cold")
        require(rows[arm]["source-00"]["prompt_n"] == 1031, "cold start length")
    controls = rows["A1"]
    for arm in rows.values():
        require(set(controls) == set(arm), "unpaired requests")
        for key, ref in controls.items():
            require(all(arm[key][k] == ref[k] for k in ("prompt_sha", "prompt_n", "cap")), "prompt mismatch")
    for n, wanted in counts.items():
        times = [[r["prefill_ms"] for key, run in rows.items() if key.startswith(side)
                  for r in run.values() if r["prompt_n"] == n] for side in "AB"]
        a, b, delta = compare(times, 2 * wanted)
        print(f"Qwen4 source {n}    {a / 1000:.3f} to {b / 1000:.3f} s    {delta:+.2f}% time saved")
    for arm, records in rows.items():
        require(sum(x["gen"] for x in records.values()) == 240, "generated token count")
        require(sum(x["prompt_n"] for name, x in records.items() if name.startswith("source-")) == 304135,
                "cold token count")
    for field in ("prefill_ms", "wall_s"):
        sums = {}
        for arm, records in rows.items():
            sums[arm] = sum(x[field] for name, x in records.items()
                            if field == "wall_s" or name.startswith("source-"))
        a, b = [sum(v for k, v in sums.items() if k.startswith(side)) / 2 for side in "AB"]
        if field == "prefill_ms":
            print(f"Qwen4 cold prefill, 304,135 tokens    {a/1000:.3f} to {b/1000:.3f} s")
        else:
            print(f"Qwen4 wall, 15 requests    {a:.3f} to {b:.3f} s    {100*(1-b/a):+.2f}% time saved")
    same = [key for key in controls if len({r[key]["output_sha"] for r in rows.values()}) == 1]
    print(f"{len(same)}/{len(controls)} token sequences identical across all four workers")
    for name in ("A1", "B1", "B2", "A2"):
        answers = sum(r["correct"] for r in rows[name].values())
        print(f"{name}    {answers}/{len(controls)} expected answers")
    require(len(same) == len(controls), "source prompt output change")


def check_launchers(direct, packaged, worker):
    """Distinguish the lab's memory hint from the package's own controls."""
    print("Direct worker with lab page-cache hint")
    check_cold(direct, worker)
    print("Packaged launcher, no page-cache hint")
    check_cold(packaged, worker)
    for arm, lab in direct.items():
        ship = packaged[arm]
        flags = lab["flags"].copy()
        require(flags.pop("EVICT_VRAM_PAGE_CACHE", None) == "1", "lab memory hint")
        require(ship["flags"] == flags, "launcher settings")
        keys = ("prompt_sha", "cap", "output_sha", "reused")
        for a, b in zip(lab["requests"], ship["requests"], strict=True):
            require(all(a[k] == b[k] for k in keys), "cross-launcher request")


def check_trace(result, gpu, replays):
    for family, build in MODELS.items():
        trace = result[family]
        require(trace["worker"] == gpu["builds"][build]["binary"], "profiler worker")
        rows = indexed(trace)
        require(rows["saved-131072"] == indexed(replays[family]["control"])["saved-131072"], "trace replay")
        for kernel in ("attn_chunk_q8_v3_kernel", "block_topk_multi_hist_kernel",
                       "block_topk_multi_count_kernel", "block_topk_multi_emit_kernel"):
            require(trace["kernels"].get(kernel, 0) > 0, "missing " + kernel)
        for kernel, launches in trace["kernels"].items():
            require(sum(trace["grids"][kernel].values()) == launches, "kernel grid counts")
        if family == "q4":
            for kernel in ("halo_inject_gsu3", "halo_down_tile"):
                require(trace["kernels"].get(kernel, 0) > 0, "missing " + kernel)
        print(f"{family}    packaged worker traced at 131K")
    for family, arm in (("q4", "launcher"), ("flash", "groups16")):
        record = replays[family][arm]
        require(record["worker"] == gpu["builds"][MODELS[family]]["binary"], "packaged replay")
        require(record["flags"]["ATTN_V3"] == record["flags"]["SELECT_LONG"] == "1", "release options")
    flash = result["flash16"]
    require(flash["flags"]["TOPK_MULTI_N"] == replays["flash"]["groups16"]["flags"]["TOPK_MULTI_N"] == "16",
            "Flash workgroups")
    require(flash["worker"] == result["flash"]["worker"] and indexed(flash) == indexed(result["flash"]),
            "Flash workgroup check")
    for record, groups in ((result["flash"], 32), (flash, 16), (result["q4"], 32)):
        shapes = record["grids"]["block_topk_multi_emit_kernel"]
        require(bool(shapes) and all(int(shape.split(",")[0]) == 256 * groups for shape in shapes),
                "selector grid size")
    require(flash["kernels"].get("attn_chunk_q8_v3_kernel", 0) > 0, "Flash attention")
    cross = result["q4_api"]
    require(cross["capture"] == "hip-api" and result["q4"]["capture"] == "rocprofv3", "trace methods")
    require(result["flash"]["capture"] == "hip-api", "Flash launch method")
    require(cross["worker"] == result["q4"]["worker"] and indexed(cross) == indexed(result["q4"]),
            "cross-check request mismatch")
    require(cross["grids"] == result["q4"]["grids"], "host and device trace grids disagree")
    for n in SHAPES:
        _, _, delta = compare(result["hc_ms"][str(n)], 80)
        print(f"HC pair independent repeat, {n} rows    {delta:+.2f}% time saved")

    probes = result["probes"]
    cases = {r["name"]: r["expected"] for r in probes["cases"]}
    require(len(cases) == len(probes["cases"]) == 12, "short probes")
    prompts = {}
    original = probes["trials"]["asis"]
    corrected = probes["trials"]["tiled"]
    require(indexed(original) == indexed(corrected), "short probe output change")
    require({k: v for k, v in original["flags"].items() if k != "LOOP_VHEAD_ORDER"} ==
            {k: v for k, v in corrected["flags"].items() if k != "LOOP_VHEAD_ORDER"}, "short probe controls")
    for layout in ("asis", "tiled"):
        run = probes["trials"][layout]
        require(run["worker"] == gpu["builds"]["flash-next-t2"]["binary"], "probe worker")
        require(run["flags"]["LOOP_VHEAD_ORDER"] == layout, "probe layout")
        rows = indexed(run)
        require(set(rows) == set(cases), "incomplete probe")
        for key, row in rows.items():
            reply = re.sub(r"[\s`]+", "", row["reply"].lower())
            require((reply == cases[key]) == row["exact"], "probe grading")
            pair = (row["prompt_sha"], row["cap"])
            require(prompts.setdefault(key, pair) == pair, "probe input")
        score = sum(r["exact"] for r in rows.values())
        print(f"{layout}    {score}/{len(cases)} short exact answers")


def check_windows(models, traces):
    # Reweight medians by the query widths observed in the full worker. Counts are
    # specific to this workload. They are not per-operation timings from the trace.
    require(set(models) == set(MODELS), "window profiles")
    for model, report in models.items():
        for label, kernel, axis in (("selection", "block_topk_multi_emit_kernel", 1),
                                    ("attention", "attn_chunk_q8_v3_kernel", 2)):
            row = report[label]
            freq = {}
            for shape, count in traces[model]["grids"][kernel].items():
                q = shape.split(",")[axis]
                freq[q] = freq.get(q, 0) + count
            require(row["freq"] == freq and all(v > 0 for v in freq.values()), "observed widths")
            selector = label == "selection"
            sizes = ("65536", "131072", "262144") if selector else ("600", "2051")
            require(set(row["table"]) == set(sizes), "window grid")
            for n in sizes:
                table = row["table"][n]
                arms = (0, 12, 16, 18, 20, 24, 32) if selector else (0, 1)
                require(set(table) == set(map(str, arms)), "workgroup alternatives")
                weighted = {}
                for arm in arms:
                    raw = table[str(arm)]
                    require(set(raw) == set(map(str, range(1, 11))), "measured widths")
                    for values in raw.values():
                        count = 120 if (selector and arm == 0) else 20
                        require(len(values) == count and all(math.isfinite(x) and x > 0 for x in values),
                                "window samples")
                    weighted[arm] = sum(median(raw[q]) * k for q, k in freq.items()) / sum(freq.values())
                if n in ("131072", "2051"):
                    variants = (0, 32, 16) if selector else (0, 1)
                    labels = ["control" if a == 0 else str(a) for a in variants]
                    times = ", ".join(f"{key} {weighted[a]:.2f}" for key, a in zip(labels, variants))
                    print(f"{model} {label} {n}, width-weighted estimate (us)    {times}")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--archives", type=Path, help="also verify both tarballs in this directory")
    options = args.parse_args()
    gpu = read(DATA / "gpu.json")
    check_builds(gpu["builds"], options.archives)
    check_adapter(gpu["adapter"])
    reference_layer(gpu["reference_layer"])
    print("Default workgroup count")
    check_decode(gpu["decode"])
    print("16 workgroups per query, comparison")
    check_decode(gpu["groups16"])
    print(f"{check_projection(gpu['projection']):,} projection values checked")
    check_replays(read(DATA / "replay.json"))
    check_launchers(read(DATA / "cold.json"), read(DATA / "launcher.json"),
                    gpu["builds"]["qwen4-q8-bf16"]["binary"])
    checks = read(DATA / "checks.json")
    check_trace(checks, gpu, read(DATA / "replay.json"))
    check_windows(read(DATA / "windows.json"), checks)
    print("Qwen R2 evidence verified.")


if __name__ == "__main__":
    main()
