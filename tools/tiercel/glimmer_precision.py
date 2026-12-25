"""Recalculate the 25 December paired decision scores without model files or a GPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from glimmer_report import read, require
from glimmer_r5_report import MIXED, NATIVE

RECORDS = Path(__file__).resolve().parents[2] / "docs/bench-results/2026-12-25-glimmer-r52-gfx1151"
INPUTS = {
    "direct": "e809471dd660650eb4ce165fc40abd9c18e150c5785f505d4394a713cf2b5389",
    "xhigh": "58fd3c825f1d4c857557d5ea4cfe1bb86dd618226bced5b203558ebc1cac952b",
}
OUTCOMES = {
    ("direct", "native"): "eda332c8c49e9959f81733452bb44322df9caa92af6317715d1b3cef7b06963c",
    ("direct", "mixed"): "eed3f20d4b94f387ae65bdf1b93b5a71c91c216a4eef7e807bcba2a04f787708",
    ("xhigh", "native"): "99531426b28e8d7eeb4e2672f89d315163a4f8c23ef43d2c23a8ca14d7345680",
    ("xhigh", "mixed"): "d250bc35f3edc624ccd43338e1852380f631e4a182eeaa28280a2e00a97ff7e8",
}


# Pin the per-row values too. A changed wrong answer can have the same pass/fail outcome.
ROWS = {
    ("direct", "mixed"): "920c3ed2724e3aa7315e5a9b274fae48e023a0175cbfad1fad0d28270af78a86",
    ("direct", "native"): "f4249227026a2328f844bb79cfd21d807d38e26da22e28ca69d31ccc5696d1a1",
    ("xhigh", "mixed"): "3d7186f95b87b6e28f1ec8e5d6e2c1b736508a0239b5269d3e4b2443c9c92b7f",
    ("xhigh", "native"): "3afc494accb13f095c04db9225c66c5409ac2a323ad1d51a490b43a2e5b8caf4",
}


def scored(root, mode, precision):
    data = read(root / f"{mode}-{precision}.json")
    cap = 48 if mode == "direct" else 4096
    require(data["mode"] == mode and data["precision"] == precision and data["cap"] == cap
            and data["binary"] == (NATIVE if precision == "native" else MIXED)
            and data["options"] == "cache_prompt=0 temperature=0 dflash2=1"
            and data["inputs"] == INPUTS[mode], "wrong decision controls")
    rows = data["runs"]
    by_id = {r["label"]: r for r in rows}
    families = ("revision", "invoice", "routing", "dispatch", "priority", "changes")
    require(len(rows) == 72 and set(by_id) == {f"{f}-{n:02d}" for f in families for n in range(12)}
            and len({r["prompt_sha256"] for r in rows}) == 72, "missing or repeated decision")
    outcomes = []
    for label, r in sorted(by_id.items()):
        require(0 < r["tokens"] <= cap and r["finish"] == "eos" and 512 <= r["prompt"] <= 3000
                and all(re.fullmatch(r"[a-f0-9]{64}", r[k]) for k in ("prompt_sha256", "sha256")),
                "invalid decision record")
        outcomes.append([label, r["prompt_sha256"], r["sha256"], r["finish"], r["answer"].strip() == r["expected"]])
    digest = hashlib.sha256(json.dumps(outcomes, separators=(",", ":")).encode()).hexdigest()
    require(digest == data["outcome"] == OUTCOMES[mode, precision]
            and sum(r[-1] for r in outcomes) == data["score"], "changed decision result")
    raw = json.dumps([by_id[k] for k in sorted(by_id)], separators=(",", ":"), sort_keys=True)
    require(hashlib.sha256(raw.encode()).hexdigest() == ROWS[mode, precision], "decision rows changed")
    return by_id


def verify_precision(root=RECORDS):
    lines = ["Glimmer R5.2 precision decision, 72 synthetic questions with fixed tool results"]
    direct = None
    for mode in ("direct", "xhigh"):
        native = scored(root, mode, "native")
        mixed = scored(root, mode, "mixed")
        counts = Counter()
        for key, a in native.items():
            b = mixed[key]
            require(all(a[k] == b[k] for k in ("prompt", "prompt_sha256", "expected")), "unpaired decision")
            if direct is not None:
                require(direct[key]["expected"] == a["expected"] and direct[key]["prompt"] == a["prompt"] + 3,
                        "answer format mismatch")
            counts[a["answer"].strip() == a["expected"], b["answer"].strip() == a["expected"]] += 1
        if mode == "direct":
            direct = native
        both, better, worse = counts[True, True], counts[True, False], counts[False, True]
        lines.append(f"{mode:7} native {both + better}/72, mixed {both + worse}/72, "
                     f"native only {better}, mixed only {worse}, both wrong {counts[False, False]}")
    return lines
