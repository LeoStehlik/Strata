"""Offline checks for the two Glimmer R3 executables and their recorded runs."""

import hashlib
import re
from collections import defaultdict

from glimmer_a4_report import (DIGESTS, DIRECT_OPTS, NATIVE_OPTS, REPORT, load,
                               same_input, verify as verify_experiments)
from glimmer_report import PREFILL, identical, indexed, paired, read, require

MIXED = DIGESTS["wave-split"]
NATIVE = DIGESTS["wave-regular"]
WORKER = "bin/strata-muse-glimmer"
PROFILES = {"native": "wave-regular", "mixed": "wave-split"}
CASES = ("sum-1", "tool-name-1")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_package(package, build):
    expected = {
        "prefill": "gfx1151-r3-mixed", "default_precision": "mixed", "mixed_worker": WORKER,
        "native_worker": WORKER + "-native", "experimental_a4": "all", "status": "experimental",
        "model_source": "ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf", "mixed_chunk": 2048,
        "mixed_text_only": True, "checkpoints": "tools/tiercel/glimmer_weights.json",
    }
    require(re.fullmatch(r"[a-f0-9]{40}", build["source"]), "bad source commit")
    for key, value in expected.items():
        require(build[key] == value, f"invalid R3 metadata: {key}")
    require(sha(package / WORKER) == build["binary_sha256"] == MIXED,
            "packaged worker differs from the measured mixed worker")
    require(sha(package / (WORKER + "-native")) == build["native_binary_sha256"] == NATIVE,
            "packaged worker differs from the measured native worker")


def precision(root):
    folder = root / "precision"
    expected = [
        (read(PREFILL / "native.json"), "wave-native-20", 20, 4031),
        (load(folder, "stock-speed", "r2"), "wave-speed", 21, 729),
        (load(root, "tasks/r2-direct", "r2"), "wave-direct", 24, 79),
    ]
    prompts = set()
    for control, name, count, tokens in expected:
        # The cancelled prefill has an intentionally incomplete prompt.
        native = read(folder / (name + ".json"))
        require(native["binary_sha256"] == NATIVE, f"{name}: wrong native worker")
        rows = native["runs"]
        paired(control["runs"], rows)
        require(len(rows) == count and sum(r["tokens"] for r in rows) == tokens, "native totals changed")
        prompts.update(r["prompt_sha256"] for r in rows)
    require(len(prompts) == 41, "unexpected prompt count")

    direct = {}
    for mode, stem in (("native", "wave"), ("mixed", "all")):
        data = load(folder, stem + "-direct", PROFILES[mode])
        require(data["options"] == DIRECT_OPTS and data["cap"] == 48, "wrong short-answer protocol")
        rows = direct[mode] = indexed(data["runs"])
        require(len(rows) == 24 and sum(r["success"] for r in rows.values()) == data["score"] == 14,
                "short-answer score changed")
        long = load(folder, stem + "-budget", PROFILES[mode])
        require(long["effort"] == "xhigh" and long["cap"] == 8192 and long["options"] == NATIVE_OPTS,
                "wrong reasoning protocol")
        require(tuple(r["label"] for r in long["runs"]) == CASES, "unexpected xhigh cases")
        for r in long["runs"]:
            require(r["success"] and r["expected"] == rows[r["label"]]["expected"]
                    and r["answer_sha256"] == hashlib.sha256(r["expected"].encode()).hexdigest(),
                    "wrong xhigh answer")
    paired(read(root / "tasks/split-direct.json")["runs"], list(direct["mixed"].values()))
    changed, flips = set(), {}
    for name, a in direct["native"].items():
        b = direct["mixed"][name]
        same_input((a, b))
        require(a["expected"] == b["expected"] and a["reused"] == b["reused"] == 0, "unequal task")
        if a["sha256"] != b["sha256"]:
            changed.add(name)
        if a["success"] != b["success"]:
            flips[name] = b["success"]
    require(changed == {*CASES, "boundary-3"} and flips == {"sum-1": False, "tool-name-1": True},
            "different short-answer outcomes")
    return direct


def repeats(folder, direct):
    summary = []
    for mode, worker in PROFILES.items():
        groups = defaultdict(list)
        for i in range(1, 11):
            data = load(folder, f"{mode}-{i}", worker)
            require(data["trial"] == i and data["precision"] == mode and data["cap"] == 48,
                    "bad trial metadata")
            require([(r["mode"], r["label"]) for r in data["runs"]] ==
                    [(kind, name) for kind in ("greedy", "sampled") for name in CASES],
                    "trial count or order changed")
            for r in data["runs"]:
                ref = direct[mode][r["label"]]
                same_input((r, ref))
                kind = r["mode"]
                opts = DIRECT_OPTS if kind == "greedy" else NATIVE_OPTS.replace("1717", str(1716 + i))
                require(r["trial"] == i and r["options"] == opts and r["reused"] == 0,
                        "unexpected sampling or cache settings")
                answer = r["answer"].strip().strip("`").strip().casefold()
                require(r["expected"] == ref["expected"] and r["success"] == (answer == r["expected"]),
                        "incorrect trial grade")
                if kind == "greedy":
                    identical(r, ref)
                    require(hashlib.sha256(r["answer"].encode()).hexdigest() == ref["answer_sha256"],
                            "greedy answer text changed")
                groups[kind, r["label"]].append(r)
        for (kind, name), rows in groups.items():
            n = sum(r["success"] for r in rows)
            distinct = len({r["sha256"] for r in rows})
            noun = "sequence" if distinct == 1 else "sequences"
            summary.append(f"  {mode} {kind} {name}: {n}/10 correct, {distinct} distinct token {noun}")
    return summary


def review(folder, preview):
    comp = read(folder / "comparison.json")
    live = read(folder / "review-start.json")
    require(live["profile"]["engine"]["experimental_a4"] == "all" and live["binary_sha256"] == MIXED,
            "review profile mismatch")
    old, new = comp["preview"], comp["mixed"]
    require(old["binary_sha256"] == preview and new["binary_sha256"] == MIXED, "wrong review builds")
    require(new["verdict_sha256"] == sha(folder / "verdict.md"), "changed review text")
    raw = read(folder / "measurements.json")
    require(new["run"] == raw["run"] and new["scored_stats"] == raw["stats"], "review counters differ")
    for key in ("head", "prompt_sha256", "opencode_sha256", "helper_sha256", "context"):
        require(old["run"][key] == new["run"][key], f"review mismatch: {key}")
    require(new["run"]["prompt_sha256"] == sha(folder / "prompt.txt"), "review prompt changed")
    for result in (old, new):
        counters, stats = result["review"], result["scored_stats"]
        for key in ("fresh", "cached", "generated"):
            require(stats["uncached" if key == "fresh" else key] == counters[key], "bad review totals")
        require(counters["prompt"] == counters["fresh"] + counters["cached"], "bad prompt total")
        for phase, tokens in (("prefill", "fresh"), ("decode", "generated")):
            require(round(counters[tokens] / counters[phase + "_s"], 2) == counters[phase + "_tps"],
                    f"bad review {phase} rate")
    a, b = old["run"]["elapsed_s"], new["run"]["elapsed_s"]
    require(round(a - b, 2) == comp["delta"]["elapsed_s_saved"], "review wall time mismatch")
    return f"Review, preview vs mixed   {a:.2f} -> {b:.2f} s, different generated sequences"


def verify_release(current, preview, package=None, build=None, root=REPORT):
    require(current == DIGESTS["r2"], "wrong R2 baseline")
    if package is not None:
        check_package(package, build)
    exp = verify_experiments(root)
    deployment = read(root / "precision/service.json")
    require(deployment["engine"]["sha256"] == MIXED and deployment["profile"]["experimental_a4"] == "all",
            "different deployed worker")
    lines = [f"Glimmer R3 mixed  SHA-256 {MIXED}", f"Glimmer R3 native SHA-256 {NATIVE}",
             "Uncached source prefill, R2 -> R3 mixed"]
    for key in ("8192", "8192-loaded", "32768", "65536"):
        a = exp["prefill"][key]["r2"]
        b = exp["wave"]["full"]["timings"][key]
        lines.append(f"  {key:>11} {a['tps']:.2f} -> {b['tps']:.2f} tok/s, "
                     f"{b['saved_s']:.3f} s saved, n={a['n']}/{b['n']}")
    direct = precision(root)
    lines += ["Native matched R2 on 4,839 output token IDs across 65 requests.",
              "Mixed matched 21/24 immediate answer sequences. Both scored 14/24.",
              "Two selected prompts, repeated with and without sampling"]
    lines += repeats(root / "precision/repeat", direct)
    lines.append(review(root / "review", preview))
    return lines
