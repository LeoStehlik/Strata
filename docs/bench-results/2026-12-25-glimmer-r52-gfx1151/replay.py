"""Rebuild 72 synthetic prompts and optionally replay an unpacked Glimmer release."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without Python optimisation for the digest checks.")

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument(
    "--weights", type=Path, required=True, help="Directory with INT4 and INT4-assistant"
)
cli.add_argument("--mode", choices=("direct", "xhigh"), default="xhigh")
cli.add_argument("--profile", choices=("native", "mixed"), default="native",
                 help="mixed requires the historical R5.1 package")
cli.add_argument("--case", help="Optional single question, for example invoice-03")
cli.add_argument(
    "--out",
    type=Path,
    help="Start one worker and save results in this new file. Omit for input checks only.",
)
args = cli.parse_args()
root = Path.cwd()
sys.path.insert(0, str(root / "tools" / "tiercel"))
from glimmer_a4_check import visible
from glimmer_check import ANSWER, ChatTemplate, Worker, digest, g


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate(rows, reason):
    wanted = (
        "58fd3c825f1d4c857557d5ea4cfe1bb86dd618226bced5b203558ebc1cac952b"
        if reason
        else "e809471dd660650eb4ce165fc40abd9c18e150c5785f505d4394a713cf2b5389"
    )
    encoded = (json.dumps(rows, sort_keys=True, separators=(",", ":")) + "\n").encode()
    assert sha(encoded) == wanted, "Input or tokenization differs"
    print("Verified", len(rows), "prompts", wanted)
    return wanted


def action(name, number):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "id": "tool" + str(number),
                "function": {"name": name, "arguments": {}},
            }
        ],
    }


def result(name, number, content):
    return {"role": "tool", "name": name, "tool_call_id": "tool" + str(number), "content": content}


def tool(name, description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        },
    }


TAGS = ["CEDAR", "OSPREY", "SUMMIT", "FERN", "HERON", "QUARTZ", "DUNE", "LARCH", "POND", "RIDGE"]
DATE = "2026-12-25"
SEED = 12252026


def data(kind, n):
    rng = random.Random(SEED + kind * 113 + n)
    labels = rng.sample(TAGS, 5)
    a, b, c, d, e = labels
    # Keep the new prompts out of all earlier placement and calibration trials.
    if kind == 0:
        q = f"Look up parcel {a} in the event stream. Rows are in arrival order. Only confirmed updates count. Use the greatest revision among confirmed updates for this parcel. Return its location code only."
        base = rng.randint(10, 38)
        vals = rng.sample(["BIN-" + str(x) for x in range(10, 99)], 5)
        rows = [
            (a, base, "confirmed", vals[0]),
            (b, base + 6, "confirmed", vals[1]),
            (a, base + 4, "withdrawn", vals[2]),
            (a, base + 3, "confirmed", vals[3]),
            (a, base + 1, "confirmed", vals[4]),
        ]
        rng.shuffle(rows)
        rec = [f"parcel={x} rev={y} status={s} location={v}" for x, y, s, v in rows]
        expect = vals[3]
        assert (
            max((r for r in rows if r[0] == a and r[2] == "confirmed"), key=lambda r: r[1])[3]
            == expect
        )
        return "revision", q, rec, expect
    if kind == 1:
        q = f"Using the documents, how many units are still billable for {a}? Sum only posted shipments for {a} and subtract only posted credits for {a}. Reply with only the integer."
        v = rng.sample(range(21, 80), 4)
        credit = rng.randint(3, 19)
        rows = [
            (a, "shipment", "posted", v[0]),
            (a, "credit", "posted", credit),
            (a, "shipment", "void", v[2]),
            (b, "shipment", "posted", v[3]),
            (a, "shipment", "posted", v[1]),
        ]
        rng.shuffle(rows)
        rec = [f"account={x} type={y} status={s} units={z}" for x, y, s, z in rows]
        expect = v[0] + v[1] - credit
        assert (
            sum(z if y == "shipment" else -z for x, y, s, z in rows if x == a and s == "posted")
            == expect
        )
        return "invoice", q, rec, str(expect)
    if kind == 2:
        q = f"Resolve the queue for incident {a}. Follow the single current assignment from incident to asset, then asset to district, then district to queue. Return only the queue name."
        district = rng.sample(["Port", "Meadow", "Hill", "Bridge", "Brook", "Heath"], 2)
        queues = rng.sample(["North", "West", "South", "East", "Central", "Coastal"], 2)
        rec = [
            f"Incident {a} concerns asset {c}.",
            f"Asset {c} belongs to {district[0]}.",
            f"{district[0]} district uses queue {queues[0]}.",
            f"Asset {d} belongs to {district[1]}.",
            f"{district[1]} district uses queue {queues[1]}.",
            f"Incident {b} concerns asset {d}.",
        ]
        rng.shuffle(rec)
        return "routing", q, rec, queues[0]
    if kind == 3:
        q = f"Run the dispatch rules on case {a} only. Which one action follows? Return its exact lowercase operation name only."
        limit = rng.randint(15, 80)
        value = limit + ([-1, 0, 1, -1, 0, 1][n % 6])
        urgent = bool(n % 4 == 0)
        acts = rng.sample(
            ["open_route", "hold_route", "ask_driver", "send_notice", "mark_ready", "log_visit"], 3
        )
        rec = [
            f"Dispatch rules in priority order, first match wins. If urgent is yes use {acts[0]}. Otherwise if count < {limit} use {acts[1]}. Otherwise use {acts[2]}.",
            f"case={a} urgent={'yes' if urgent else 'no'}",
            f"case={a} count={value}",
            f"case={b} count={limit - 4}",
            f"case={b} urgent={'no' if urgent else 'yes'}",
        ]
        expect = acts[0 if urgent else 1 if value < limit else 2]
        return "dispatch", q, rec, expect
    if kind == 4:
        q = "Which pending job can run next? Both prerequisites must be marked complete. Choose the eligible job with the smallest priority number. Reply with only its name."
        x, y, z = rng.sample(["plan", "quote", "route", "fund", "train", "inspect"], 3)
        pa, pb, pc = rng.sample(range(1, 10), 3)
        rec = [
            f"{x} complete; {y} complete; {z} pending.",
            f"job {a} pending, needs {x} and {y}, priority {pa}.",
            f"job {b} pending, needs {y} and {z}, priority {pb}.",
            f"job {c} pending, needs {y} and {x}, priority {pc}.",
            f"job {d} complete, needed {x} and {y}, priority 0.",
        ]
        rng.shuffle(rec)
        return "priority", q, rec, a if pa < pc else c
    assert kind == 5
    q = f"For order {a}, apply the posted changes in sequence number order, smallest first. Its initial quantity is zero. SET replaces quantity, ADD increases it. Return only the final integer."
    start, inc, other, rubbish = rng.sample(range(11, 89), 4)
    rows = [
        (a, 1, "ADD", rubbish),
        (a, 2, "SET", start),
        (b, 3, "SET", other),
        (a, 4, "ADD", inc),
        (b, 5, "ADD", inc + 2),
    ]
    rng.shuffle(rows)
    rec = [f"seq={i} posted order={name} {op} {amt}" for name, i, op, amt in rows]
    qty = 0
    for name, i, op, amt in sorted(rows, key=lambda r: r[1]):
        if name == a:
            qty = qty + amt if op == "ADD" else amt
    assert qty == start + inc
    return "changes", q, rec, str(qty)


def fixture(kind, n, tok, template, reason):
    family, q, rec, expected = data(kind, n)
    rng = random.Random(SEED + kind * 179 + n + 4501)
    amount = [24, 43, 69][n % 3]
    stream = [
        f"Archive work note {i + 1}: {rng.choice(['Redwood', 'Harbour', 'Oak', 'Silk', 'Slate'])} team reviewed {rng.choice(['road maps', 'project notes', 'meeting dates', 'the monthly schedule', 'driver training', 'yard photos'])}. Filed in folder {rng.randrange(10, 90)}."
        for i in range(amount)
    ]
    idxs = [
        2 + int((len(stream) - 5) * ((j + rng.random() * 0.55) / (len(rec) - 0.35)))
        for j in range(len(rec))
    ]
    assert len(set(idxs)) == len(rec)
    for i, r in zip(idxs, rec):
        stream[i] = r
    sep = len(stream) // 2
    msg = [
        {
            "role": "system",
            "content": "Answer the user from the supplied ledger. Entries marked Archive work note are unrelated. Use only the requested value, with no prose or punctuation.",
        },
        {"role": "user", "content": "Fetch both halves of the ledger. " + q},
        action("read_first", 1),
        result("read_first", 1, "\n".join(stream[:sep])),
        action("read_second", 2),
        result("read_second", 2, "\n".join(stream[sep:])),
    ]
    tools = [
        tool("read_first", "Read ledger part one."),
        tool("read_second", "Read ledger part two."),
    ]
    raw = g.render_native(
        template, msg, tools=tools, current_date=DATE, reasoning_effort="xhigh", preserve_text=True
    )
    assert all(raw.count(l) == 1 for l in rec)
    ids = tok.encode(raw + ("" if reason else ANSWER), parse_special=True)
    assert 512 <= len(ids) <= 3000
    return dict(
        name=f"{family}-{n:02d}",
        family=family,
        n=n,
        expected=expected,
        ids=ids,
        sha=digest(ids),
        type="free" if reason else "direct",
        question=q,
        records=rec,
    )


def make(reason=False):
    model = args.weights.resolve() / "INT4"
    tok = g.tokenizer(model)
    tpl = ChatTemplate(model / "chat_template.jinja")
    d = [fixture(k, i, tok, tpl, reason) for k in range(6) for i in range(12)]
    assert len(set(r["sha"] for r in d)) == len(d)
    random.Random(SEED + 4000).shuffle(d)
    return d


def run():
    reason = args.mode == "xhigh"
    rows = make(reason)
    fp = validate(rows, reason)
    if args.case:
        rows = [r for r in rows if r["name"] == args.case]
        if len(rows) != 1:
            cli.error("Unknown case")
    if args.out is None:
        return
    if args.out.exists():
        cli.error("Choose a new output file")
    native = args.profile == "native"
    build = json.loads((root / "BUILD.json").read_text(encoding="utf-8"))
    if build.get("revision") not in ("r5.1", "r5.2"):
        cli.error("Run from an extracted R5.2 or R5.1 archive.")
    if not native and build["revision"] != "r5.1":
        cli.error("Only the archived R5.1 package has a mixed worker.")
    legacy = native and build["revision"] == "r5.1"
    exe = root / "bin" / ("strata-muse-glimmer-native" if legacy else "strata-muse-glimmer")
    want = (
        "6bd448028c0390f40f7aa8a0514758ad1d42964c5b5d02669cad0ae947aa3791"
        if native
        else "3f6789f7f641da516bd29ceb923b461996c5282ba0f403aa087c6a30a68d1c01"
    )
    if sha(exe.read_bytes()) != want:
        raise ValueError("The chosen binary differs from the measured worker.")
    model = args.weights.resolve() / "INT4"
    tok = g.tokenizer(model)
    cmd = [
        str(exe),
        "--serve",
        "--model",
        str(model),
        "--ctx",
        "131072",
        "--conversation-cache-mib",
        "4096",
        "--conversation-cache-slots",
        "4",
        "--min-free-mib",
        "32768",
        "--dflash-model",
        str(model.parent / "INT4-assistant"),
    ]
    opts = "cache_prompt=0 temperature=0 dflash2=1"
    cap = 4096 if reason else 48
    report = dict(
        mode=args.mode, profile=args.profile, binary=want, inputs=fp, options=opts, cap=cap, runs=[]
    )
    with Worker(cmd, report) as worker:
        for r in rows:
            ids, hit = worker.run(r["name"], r["ids"], cap, opts)
            e = report["runs"][-1]
            assert hit == 0 and e["prompt_sha256"] == r["sha"] and e["fresh"] == len(r["ids"])
            ans = visible(tok, ids, reason, e["finish"])
            e.update(
                expected=r["expected"],
                answer=ans,
                success=ans.strip() == r["expected"] and e["finish"] == "eos",
            )
    out = report["runs"]
    report["score"] = sum(r["success"] for r in out)
    canonical = sorted(
        [r["label"], r["prompt_sha256"], r["sha256"], r["finish"], r["success"]] for r in out
    )
    report["outcome"] = sha(json.dumps(canonical, separators=(",", ":")).encode())
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
    print(report["score"], "/", len(out), report["outcome"])
    if not args.case:
        reference = Path(__file__).with_name(f"{args.mode}-{args.profile}.json")
        expected = json.loads(reference.read_text(encoding="utf-8"))
        saved = {r["label"]: r for r in expected["runs"]}
        rows_match = all(
            {k: row[k] for k in saved[row["label"]]} == saved[row["label"]] for row in out
        )
        if report["outcome"] != expected["outcome"] or not rows_match:
            raise SystemExit("Results differ from the recorded run. Compare the output file by question.")


if __name__ == "__main__":
    run()
