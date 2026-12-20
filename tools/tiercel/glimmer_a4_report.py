"""Recompute the gfx1151 split-activation results from the local receipts.

Only the Python standard library is needed. This checks internal consistency,
including model, executable, prompt and answer identities. It cannot establish
the truth of timings or certify an unmeasured workload.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from glimmer_report import PREFILL, ROOT, identical, rate, read, require

REPORT = ROOT / "docs/bench-results/2026-12-20-glimmer-split-gfx1151"
DIGESTS = {
    "r2": "d26a64c974983523ff6b5f08aefe4436cc825e70c48c5458c71d26eeacb7e282",
    "tail": "94da21264d9635fcf07ce0f824f9aa58d150d1849c30745fbfff4733e4b4515b",
    "split": "91e01b8e4ca3ba68c2393dcdce9f4ef46de80131a0d5a3a30b32656d054b6d28",
}
NATIVE_OPTS = "cache_prompt=0 dflash2=1 temperature=1 top_k=64 top_p=0.95 seed=1717"
DIRECT_OPTS = "cache_prompt=0 dflash2=1 temperature=0"


def valid_digest(value):
    return bool(re.fullmatch(r"[a-f0-9]{64}", value))


def load(root, name, build):
    result = read(root / (name + ".json"))
    require(result["binary_sha256"] == DIGESTS[build], f"{name}: wrong executable")
    fields = result["info"].split()
    require(
        {"backend=hip", "chunk=2048", "kv_dtype=f16", "drafter=dflash2", "parallel=1"} <= set(fields),
        f"{name}: unexpected worker",
    )
    require(("experimental_a4=all" in fields) == (build == "split"), f"{name}: unexpected profile")
    for row in result["runs"]:
        require(valid_digest(row["sha256"]) and valid_digest(row["prompt_sha256"]), f"{name}: invalid hash")
        if name == "exact/answers" and row["label"] == "stop_prefill":
            require(
                row["finish"] == "stop"
                and row["tokens"] == row["reused"] == 0
                and 0 < row["fresh"] < row["prompt"],
                "expected interrupted read",
            )
        else:
            require(
                0 <= row["fresh"] <= row["prompt"] and row["fresh"] + row["reused"] == row["prompt"],
                f"{name}: token accounting",
            )
        if row["fresh"]:
            rate(row, "fresh", "prompt_ms", "prefill_tps")
    return result


def same_input(rows):
    for key in ("label", "prompt", "prompt_sha256"):
        require(len({row[key] for row in rows}) == 1, f"mismatched {key}")


def speeds(root, build):
    d = defaultdict(list)
    for rep in ("a", "b"):
        data = load(root, f"speed/{build}-{rep}", build)
        rows = data["runs"]
        require(data["mode"] == "prefill" and len(rows) == 21, "incomplete prefill pass")
        cold = [i for i, row in enumerate(rows) if row["label"] in ("cold", "first")]
        require(
            [rows[i]["prompt"] for i in cold] == [8192, 8137, 8137, 8137, 32768, 65536],
            "missing cold read or wrong length",
        )
        for i in cold:
            row, cached = rows[i : i + 2]
            require(
                not row["reused"] and cached["label"] == "return" and not cached["fresh"],
                "incorrect cold or parked read",
            )
            identical(row, cached)
            d[str(row["prompt"])].append(row)
        for label, amount in (("append", 42), ("branch", 82)):
            extra = [row for row in rows if row["label"] == label]
            require(
                [(row["fresh"], row["reused"]) for row in extra] == [(amount, 32768), (amount, 65536)],
                "wrong appended or branched cache hit",
            )
    loaded = load(root, f"speed/{build}-loaded", build)["runs"]
    require([r["fresh"] for r in loaded] == [8192, 8192, 8192, 32768, 65536], "missing loaded-worker read")
    for row in loaded:
        require(not row["reused"], "warm worker must have cold cache")
        identical(row, d[str(row["prompt"])][0])
    d["8192-loaded"] = loaded[:3]
    for group in d.values():
        identical(*group)
    return d


def replay(root):
    rows = load(root, "speed/replay", "split")["runs"]
    require(len(rows) == 32, "wrong replay count")
    for group, reuse in enumerate((0, 512, 256, 2048, 1792, 3712, 4224, 7296)):
        _, switch, warm, cold = rows[group * 4 : group * 4 + 4]
        require(
            switch["label"] == "unrelated" and warm["label"] == "restored" and cold["label"] == "from_start",
            "missing switch or comparison",
        )
        require(not cold["reused"] and warm["reused"] == reuse and warm["cold_match"], "incorrect replay")
        identical(warm, cold)
    return len(rows) // 4


def task_rows(root, build, mode):
    rows = []
    for part in range(4) if mode == "native" else (None,):
        suffix = "" if part is None else f"-{part}"
        data = load(root, f"tasks/{build}-{mode}{suffix}", build)
        require(data["mode"] == mode and data.get("block") == part, "wrong question block")
        if part is not None:
            require(data["options"] == NATIVE_OPTS and data["cap"] == 4096, "wrong sampling")
        elif build != "r2":  # The first direct control predates option metadata.
            require(data["options"] == DIRECT_OPTS and data["cap"] == 48, "wrong direct settings")
        require(
            data["total"] == len(data["runs"]) and data["score"] == sum(x["success"] for x in data["runs"]),
            "wrong task summary",
        )
        for row in data["runs"]:
            require(not row["reused"] and (not row["success"] or row["answered"]), "invalid grade")
            require(valid_digest(row["answer_sha256"]), "missing answer hash")
            if part is not None and row["finish"] == "length":
                require(row["tokens"] == 4096, "unexpected truncation")
        rows.extend(data["runs"])
    require(len(rows) == len({r["label"] for r in rows}) == 24, "wrong question count")
    return rows


def task_pair(root, mode):
    a, b = (task_rows(root, build, mode) for build in ("r2", "split"))
    for left, right in zip(a, b):
        same_input((left, right))
        require(left["expected"] == right["expected"], "answer key changed")

    def counts(rows):
        return {
            "correct": sum(r["success"] for r in rows),
            "no_answer": sum(not r["answered"] for r in rows),
            "cap": sum(r["finish"] == "length" for r in rows),
            "tokens": sum(r["tokens"] for r in rows),
            "wall": round(sum(r["wall_s"] for r in rows), 2),
        }

    return {
        "r2": counts(a),
        "split": counts(b),
        "different_grades": sum(l["success"] != r["success"] for l, r in zip(a, b)),
        "identical_outputs": sum(l["sha256"] == r["sha256"] for l, r in zip(a, b)),
    }


def score_rows(root, group, expected):
    folder = root / "scores"
    items = [json.loads(line) for line in (folder / (group + ".jsonl")).read_text().splitlines()]
    names = read(folder / "inputs.json")
    inputs = {x["sha256"]: x["tokens"] for x in names if x["name"] in expected}
    require(len(items) == len(inputs) == len(expected), "wrong fixture count")
    require({item["prefix_id"]: item["tokens"] for item in items} == inputs, "unexpected tokenized input")
    for x in items:
        require(x["positions"] == 256 and x["nll_items"] == 255, "wrong scored interval")
        require(valid_digest(x["reference_sha256"]) and valid_digest(x["candidate_sha256"]), "bad score hash")
        require(
            0 <= x["matched_confident"] <= x["confident"] <= x["positions"]
            and x["matched_confident"] <= x["top1"] <= x["positions"],
            "invalid top choices",
        )
        require(
            all(
                math.isfinite(x[k]) and x[k] >= 0 for k in ("kl_sum", "base_nll", "candidate_nll", "max_loss")
            ),
            "invalid distribution measurement",
        )

    return items


def screening(root):
    # Both original snippets are prefixes of the timed source question.
    ids = ("screen-512", "screen-2048")
    initial = (root / "scores/initial-screen.txt").read_text().splitlines()
    ref, again, first = (row.split() for row in initial)
    require([ref[0], again[0], first[0]] == ["control", "repeat", "fast15"], "wrong initial modes")
    require(
        all(
            len(row) == 15 and row[1] == "512" and row[5] == "256" and valid_digest(row[-1])
            for row in (ref, again, first)
        ),
        "wrong initial control",
    )
    require(
        ref[4:] == again[4:] and ref[4] == "256" and ref[6] == ref[7] and ref[-2] == "1",
        "unstable initial reference",
    )
    require(first[7] == ref[7] and first[-2] == "0" and first[-1] != ref[-1], "wrong initial variant")
    now = {x["tokens"]: x for x in score_rows(root, "screen", ids)}
    small = now[512]
    require(
        small["reference_sha256"] == ref[-1] and small["confident"] == int(ref[7]), "screen reference changed"
    )
    controls = score_rows(root, "native-split", (*ids, "probe-cpp", "control-code", "control-prose"))
    for row in controls:
        require(
            row["candidate_sha256"] == row["reference_sha256"]
            and row["base_nll"] == row["candidate_nll"]
            and row["kl_sum"] == row["max_loss"] == 0
            and row["top1"] == row["positions"]
            and row["confident"] == row["matched_confident"],
            "native split changed scores",
        )
        if row["tokens"] in now:
            target = now[row["tokens"]]
            require(
                row["reference_sha256"] == target["reference_sha256"]
                and row["prefix_id"] == target["prefix_id"],
                "wrong native screen",
            )
    return {
        "512_changed_initial": int(first[5]) - int(first[4]),
        "512_changed_split": small["positions"] - small["top1"],
        "512_changed_confident_initial": int(first[7]) - int(first[6]),
        "512_changed_confident_split": small["confident"] - small["matched_confident"],
        "2048_changed_split": now[2048]["positions"] - now[2048]["top1"],
        "native_split_identical_positions": sum(row["positions"] for row in controls),
    }


def scores(root, group):
    prefix = "wiki-" if group == "prose" else "probe-"
    names = {x["name"] for x in read(root / "scores/inputs.json") if x["name"].startswith(prefix)}
    require(len(names) == (32 if group == "prose" else 14), "wrong fixture count")
    items = score_rows(root, group, names)

    def total(key):
        return sum(x[key] for x in items)

    return {
        "matched": total("top1"),
        "positions": total("positions"),
        "confident_matched": total("matched_confident"),
        "confident": total("confident"),
        "kl": round(total("kl_sum") / total("positions"), 6),
        "ppl_change_pct": round(
            100 * math.expm1((total("candidate_nll") - total("base_nll")) / total("nll_items")), 4
        ),
    }


def verify(root):
    for build, n in (("r2", 39), ("tail", 39), ("split", 44)):
        isa = read(root / "isa" / (build + ".json"))
        require(
            isa["binary_sha256"] == DIGESTS[build]
            and isa["architecture"] == "gfx1151"
            and len(isa["kernels"]) == n
            and isa["images"] == 7,
            "unexpected HIP inventory",
        )
        if build != "r2":
            for row in isa["kernels"]:
                require(
                    not any(
                        row[k]
                        for k in (
                            "vgpr_spill_count",
                            "sgpr_spill_count",
                            "private_segment_fixed_size",
                            "uses_dynamic_stack",
                            "scratch_ops",
                        )
                    ),
                    "unexpected spill or scratch",
                )
    require(
        (root / "exact/scores.tsv").read_bytes() == (PREFILL / "r2.tsv").read_bytes(), "exact score mismatch"
    )
    control = read(PREFILL / "native.json")
    require(control["binary_sha256"] == DIGESTS["r2"], "wrong native reference")
    test = load(root, "exact/answers", "tail")
    require(len(test["runs"]) == len(control["runs"]) == 20, "wrong native reference count")
    for x, y in zip(control["runs"], test["runs"]):
        same_input((x, y))
        identical(x, y)
        require(x["reused"] == y["reused"], "cache use changed")
    a, b = speeds(root, "r2"), speeds(root, "split")
    times = {}
    for k in a:
        same_input(a[k] + b[k])
        stats = {}
        for name, group in (("r2", a[k]), ("split", b[k])):
            stats[name] = {
                "n": len(group),
                "tps": round(mean(x["prefill_tps"] for x in group), 2),
                "seconds": round(mean(x["prompt_ms"] for x in group) / 1000, 3),
            }
        stats["gain_pct"] = round(100 * (stats["split"]["tps"] / stats["r2"]["tps"] - 1), 2)
        stats["matching_tokens"] = a[k][0]["sha256"] == b[k][0]["sha256"]
        times[k] = stats
    require(
        (root / "scores/previous-layout.jsonl").read_bytes() == (root / "scores/source.jsonl").read_bytes(),
        "the two activation schedules disagree",
    )
    return {
        "prefill": times,
        "resumed": replay(root),
        "tail_exact_tokens": sum(r["tokens"] for r in test["runs"]),
        "screen": screening(root),
        "scores": {k: scores(root, k) for k in ("source", "prose")},
        "tasks": {k: task_pair(root, k) for k in ("direct", "native")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPORT)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
