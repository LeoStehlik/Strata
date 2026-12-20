#!/usr/bin/env python3
"""Local diagnostic for the Glimmer split-activation lab. No listening socket.

Creates a fixed calibration fixture, independent source excerpts for the C++
teacher-forcing test, or a deterministic set of graded text tasks. Do not mix
the direct-answer and native reasoning reports. A first-token change is not
by itself a correct or an incorrect answer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from glimmer_check import ANSWER, DATE, ROOT, ChatTemplate, Worker, check, digest, g

REV = "08dfee0867ac82ba0feb4906ac7e4b075e194b09"
CALIBRATION = "7b667251b16258577b2fdff34c262b6968d33777b606d499405d335bdf3006ce"
PROFILES = ("control", "all", "hybrid", "ffn", "gate")
SHORT = [
    ("python", "tools/tiercel/glimmer_check.py", 230),
    ("md", "docs/INSTALL.md", 100),
    ("cpp", "engine/src/prefill/prefill.cpp", 519),
    ("gpu", "docs/AMD_HIP.md", 8082),
    ("mcp", "docs/MCP_SERVER.md", 350),
    ("tests", "tools/tiercel/test_glimmer.py", 10),
    ("readme", "README.md", 3128),
    ("header", "engine/src/muse_glimmer/prefix.hpp", 305),
]
LONG = [
    ("model", "engine/src/prefill/prefill.cpp", 32768),
    ("drivers", "docs/AMD_HIP.md", 12900),
    ("writing", "README.md", 6270),
    ("guide", "docs/AI_SETUP.md", 2000),
    ("server", "docs/COMMUNITY_BENCHMARKS.md", 2900),
    ("tuning", "engine/src/prefill/prefill.cpp", 114500),
]


def encode(tok, template, text, native=False, tools=None):
    msg = [{"role": "user", "content": text}]
    header = g.render_native(template, msg, current_date=DATE, tools=tools)
    return tok.encode(header + ("" if native else ANSWER), parse_special=True)


def calibration(tok, template):
    parts=[
    'The library opens on Monday at eight in the morning. The book return slot is on the other side of a blue door. Try to print only the opening hour.\\n',
    'Server log 3: task queue 14, dry run. {"item":23,"type":"record","values":[5,8,2],"active":true}\\n',
    'How many square tiles will fit into a rectangular garden? Assume no gaps. Write the answer as a positive integer.\\n',
    'Praha a Brno jsou dvě města v České republice. Počítej schody cestou do práce.\\n',
    'def count(data):\\n    return sum(len(str(i)) for i in data)\\n\\nassert count([0,10]) == 3\\n',
    'SELECT quantity, price, location FROM inventory WHERE quantity > 3 ORDER BY price;\\n',
    'Two heights span an interval of exactly one metre. Before returning the difference, explain why the result in centimetres is independent of the starting point.\\n',
    'template<typename T> int index(const T &rows) { int n = 0; for (const auto &row : rows) if (!row.empty()) ++n; return n; }\\n',
    'Testing a small change is often surprisingly useful. Pick an input that distinguishes the old code from the new one. Do the two runs agree?\\n',
    'A B C D E F 17 0089 144 1024 4096 2468 27.315. Quick compile, check status, open file, close handle.\\n',
    'Read this carefully. Keep your answer short. Explain how you counted the words and how you defined a line break.\\n'
    ]
    ids = encode(tok, template, "".join(parts * 3).replace("\\n", "\n"))[:512]
    check(digest(ids) == CALIBRATION, "wrong calibration text, tokenizer or template")
    return ids


def fixtures(tok, template, dest):
    def source(name):
        return subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=ROOT, text=True)

    def save(key, ids):
        (dest / f"{key}.ids").write_text(" ".join(map(str, ids)), encoding="ascii")
        manifest.append({"name": key, "tokens": len(ids), "sha256": digest(ids)})

    dest.mkdir()
    manifest = []
    save("calibration", calibration(tok, template))
    for size, data in ((768, SHORT), (2048, LONG)):
        for key, name, offset in data:
            text = source(name)
            if size == 2048:
                text += "\n" + source("docs/BENCHMARK_PROTOCOL.md")
            ids = tok.encode(text, parse_special=False)
            check(len(ids) >= size, "short source")
            start = min(offset, len(ids)-size)
            save(f"probe-{key}", ids[start:start+size])
            manifest[-1].update(source=name, offset=start)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


# Six distinct checks of behaviour, each at four lengths and insertion depths.
# All data is generated locally. The model never sees an answer key.
def cases():
    for index, n in enumerate((42, 87, 181, 352)):
        names = ["CEDAR", "LIME", "ALMOND", "MAPLE"]
        block = [f"Log {i} | rack {i%17} | {names[i%4]} | tag A{(i*101+27)%997:03d} | count {i%41}\n"
                 for i in range(n)]
        def material(records):
            data = list(block)
            for pos, fact in sorted(records, reverse=True):
                data.insert(int(n*pos), fact+"\n")
            return "Here is the run log for one shift.\n"+"".join(data)+"End of shift.\n"
        key = 3107 + 573*index
        text = material([(0.03, f"Parcel {key} moved to depot {83+index}."),
                         (0.50, f"Parcel {key+1} moved to depot {81-index}."),
                         (0.76, f"Depot {83+index} uses seal T{key+147}.")])
        yield f"join-{index}", text+f"Which seal should be on parcel {key}? Reply only with its seal code.", f"T{key+147}"

        # The last edit omits a field and must leave the preceding change intact.
        text = material([(0.09, f"INSERT item 72 with colour {names[index]}, size 8, count 9."),
                         (0.32, f"UPDATE item 72 SET colour = {names[(index+1)%4]}, size = {11+index}."),
                         (0.54, "UPDATE item 73 SET colour = DUNE, size = 0."),
                         (0.81, "UPDATE item 72 SET count = NULL.")])
        yield f"update-{index}", text+("Apply the statements for item 72 in recorded order. What is its final state? "
                "Return exactly colour,size,count in that order, comma separated, using NULL for null."), (
                f"{names[(index+1)%4]},{11+index},NULL")

        depth = (0.04, 0.28, 0.55, 0.85)[index]
        text = material([(depth, f"Runs start at 0. After every {11+index} runs, a new file opens. "
                                 f"The first file is number {2+index}.")])
        run = (11+index)*(5+index) - (index%2)
        yield f"boundary-{index}", text+f"Which file contains run {run}? Reply only with the file number.", (
                str(2+index + run//(11+index)))

        text = material([(0.07, f"Accepted units for batch F: {23+index*8}."),
                         (0.12, "Rejected units for batch F: 220."),
                         (0.66, f"Accepted units for batch F: {96-index*3}."),
                         (0.85, "Accepted units for batch G: 35.")])
        yield f"sum-{index}", text+("How many accepted units in batch F in total across entries? "
                                     "Reply only with the number."), str(119+5*index)

        # The instruction uses an earlier policy and a later fact.
        text = material([(0.02, f"Policy for state B: run inspect_bin for a count under {17+index}, "
                                    "otherwise run print_label. For state A use scan_rack."),
                         (0.51, f"At closing, the state was B, count {17+index-index%2}.")])
        yield f"tool-name-{index}", text+("What is the next operation at closing? "
                            "Return only its exact function name without parentheses."), (
                            "inspect_bin" if index%2 else "print_label")

        text = material([(depth, "Function under test in Python:\ndef step(x):\n"
                                     f"    return (3*x + {index+2}) % 17"),
                         (0.46, f"The starting argument of step is {10+index}.")])
        step = lambda x: (3*x+index+2) % 17
        yield f"trace-{index}", text+("Call step twice, using the first result as the second input. "
                                       "Reply only with the final integer."), str(step(step(10+index)))


def visible(tok, ids, native, reason):
    if not native:
        return tok.decode([i for i in ids if i not in g.STOP]).strip()
    parser = g.OutputParser()
    events = []
    pending = []
    for i in ids:
        if i not in g.CONTROL and i not in g.STOP:
            pending.append(i)
            continue
        if pending:
            events.extend(parser.feed_token(tok.decode(pending), is_special=False))
            pending = []
        if i in g.CONTROL:
            events.extend(parser.feed_token(g.CONTROL[i], is_special=True))
    if pending:
        events.extend(parser.feed_token(tok.decode(pending), is_special=False))
    events.extend(parser.finish(reason))
    return "".join(ev.text for ev in events if ev.kind == "content").strip()


def grade(answer, expected):
    def normal(s):
        return re.sub(r"\s*,\s*", ",", s.strip().strip("`").strip()).casefold()
    return normal(answer) == normal(expected)


def run(args, tok, template):
    check(not args.out.exists(), "choose a new report")
    cmd = [str(args.exe.resolve()), "--serve", "--model", str(args.model), "--dflash-model", str(args.draft)]
    if args.profile:
        cmd.extend(["--a4-profile", args.profile])
    report = {"binary_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(),
              "mode": args.mode, "profile": args.profile, "runs": []}
    native = args.mode == "native"
    with Worker(cmd, report) as worker:
        if args.profile:
            check("experimental_a4="+args.profile in report["info"].split(), "wrong lab profile")
        for key, prompt, expected in cases():
            ids = encode(tok, template, prompt, native)
            tokens, reused = worker.run(key, ids, 1024 if native else 48,
                                        "cache_prompt=0 temperature=0 dflash2=1")
            check(reused == 0, "unexpected prefix hit")
            row = report["runs"][-1]
            answer = visible(tok, tokens, native, row["finish"])
            # Retain hashes and grades only, never private reasoning.
            row.update(expected=expected, success=grade(answer, expected), answered=bool(answer),
                       answer_sha256=hashlib.sha256(answer.encode()).hexdigest())
            print("  grade", key, row["success"], row["finish"], flush=True)
    report["score"] = sum(row["success"] for row in report["runs"])
    report["total"] = len(report["runs"])
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f'{args.mode} {args.profile} {report["score"]}/{report["total"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--mode", choices=("fixtures", "direct", "native"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tok = g.tokenizer(args.model)
    template = ChatTemplate(args.model / "chat_template.jinja")
    if args.mode == "fixtures":
        fixtures(tok, template, args.out)
    else:
        if not (args.draft and args.exe):
            parser.error("please specify --draft and --exe")
        run(args, tok, template)


if __name__ == "__main__":
    main()
