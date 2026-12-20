"""Check greedy repeatability separately from variation across sampling seeds.

The two short-answer questions were selected because the original direct
comparison changed their grades. They do not measure general task accuracy.
"""
import argparse
import hashlib
import json
from pathlib import Path

from glimmer_a4_check import cases, encode, grade, visible
from glimmer_check import DATE, ChatTemplate, Worker, check, g

CASES = ("sum-1", "tool-name-1")
CAP = 48


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--precision", choices=("native", "mixed"), required=True)
    test = parser.add_mutually_exclusive_group(required=True)
    test.add_argument("--trial", type=int, choices=range(1, 11), help="short greedy and seeded trials")
    test.add_argument("--xhigh", action="store_true", help="two longer reasoning runs at seed 1717")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    tok = g.tokenizer(args.model)
    template = ChatTemplate(args.model / "chat_template.jinja")
    samples = [(k, encode(tok, template, p, native=args.xhigh), a) for k, p, a in cases() if k in CASES]
    check(tuple(k for k, _, _ in samples) == CASES, "diagnostic prompts have changed")
    cmd = [str(args.exe.resolve()), "--serve", "--model", str(args.model), "--dflash-model", str(args.draft)]
    report = {
        "binary_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        "precision": args.precision,
        "trial": args.trial,
        "profile": "all" if args.precision == "mixed" else None,
        "cap": 8192 if args.xhigh else CAP,
        "date_in_template": DATE,
        "runs": [],
    }
    # Exercise the actual defaults of each distributed executable.
    with Worker(cmd, report) as worker:
        profiles = [v for v in report["info"].split() if v.startswith("experimental_a4=")]
        check(profiles == (["experimental_a4=all"] if args.precision == "mixed" else []), "wrong precision")
        trial = args.trial or 1
        for mode in (("xhigh",) if args.xhigh else ("greedy", "sampled")):
            settings = "temperature=0" if mode == "greedy" else f"temperature=1 top_k=64 top_p=0.95 seed={1716+trial}"
            opts = "cache_prompt=0 dflash2=1 " + settings
            for name, ids, expected in samples:
                tokens, reused = worker.run(name, ids, report["cap"], opts)
                check(reused == 0, "unexpected prefix hit")
                row = report["runs"][-1]
                answer = visible(tok, tokens, args.xhigh, row["finish"])
                complete = not args.xhigh or (row["finish"] == "eos" and bool(tokens) and tokens[-1] in g.STOP)
                row.update(trial=args.trial, mode=mode, options=opts, expected=expected,
                           success=complete and grade(answer, expected))
                if args.xhigh:
                    row.update(answer_sha256=hashlib.sha256(answer.encode()).hexdigest())
                else:
                    row.update(answer=answer)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
