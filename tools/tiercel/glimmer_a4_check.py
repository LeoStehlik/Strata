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
from glimmer_prefill_check import SIZES, exercise, source_prompt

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
    parts = [
        "The library opens on Monday at eight in the morning. The book return slot is on the other side of a blue door. Try to print only the opening hour.\n",
        'Server log 3: task queue 14, dry run. {"item":23,"type":"record","values":[5,8,2],"active":true}\n',
        "How many square tiles will fit into a rectangular garden? Assume no gaps. Write the answer as a positive integer.\n",
        "Praha a Brno jsou dvě města v České republice. Počítej schody cestou do práce.\n",
        "def count(data):\n    return sum(len(str(i)) for i in data)\n\nassert count([0,10]) == 3\n",
        "SELECT quantity, price, location FROM inventory WHERE quantity > 3 ORDER BY price;\n",
        "Two heights span an interval of exactly one metre. Before returning the difference, explain why the result in centimetres is independent of the starting point.\n",
        "template<typename T> int index(const T &rows) { int n = 0; for (const auto &row : rows) if (!row.empty()) ++n; return n; }\n",
        "Testing a small change is often surprisingly useful. Pick an input that distinguishes the old code from the new one. Do the two runs agree?\n",
        "A B C D E F 17 0089 144 1024 4096 2468 27.315. Quick compile, check status, open file, close handle.\n",
        "Read this carefully. Keep your answer short. Explain how you counted the words and how you defined a line break.\n",
    ]
    ids = encode(tok, template, "".join(parts * 3))[:512]
    check(digest(ids) == CALIBRATION, "wrong calibration text, tokenizer or template")
    return ids


WIKI_TEXT = "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"


def wiki_slices(tok, path):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == WIKI_TEXT, "wrong WikiText-2 test split or row order")
    ids = tok.encode(raw.decode("utf-8"), parse_special=False)
    check(len(ids) == 288371, "unexpected WikiText tokenization")
    blocks = len(ids) // 2048
    for j in range(32):
        at = (j * blocks // 32) * 2048
        yield f"wiki-{j:02d}", at, ids[at : at + 2048]


def sweep_fixtures(tok, source, save, wiki):
    """Recreate the layer and prefix trials without distributing source or prose."""
    layer_files = (
        "docs/AI_REFERENCE.md",
        "docs/SOURCE_INSTALL.md",
        "engine/src/muse_glimmer/main.cpp",
        "terminal/serve/muse_glimmer.py",
        "docs/AI_SETUP.md",
        "docs/SKEPTIKAL_TECHIE.md",
        "engine/src/muse_glimmer/prefix.hpp",
        "engine/include/strata/core/conversation_cache.hpp",
    )
    for i, path in enumerate(layer_files):
        ids = tok.encode(source(path), parse_special=False)
        check(len(ids) >= 1024, "short layer input")
        offset = int((len(ids) - 1024) * (0.04 + 0.12 * i))
        save(f"layer-{i}", ids[offset : offset + 1024])
    raw = wiki.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == WIKI_TEXT, "wrong WikiText-2 test split or row order")
    prose = tok.encode(raw.decode("utf-8"), parse_special=False)
    for i, block in enumerate((9, 44, 79, 114)):
        save(f"tail-prose{i}", prose[2048 * block : 2048 * (block + 4)])
    long_files = (
        "terminal/serve/muse_glimmer.py",
        "engine/src/prefill/prefill.cpp",
        "docs/AI_SETUP.md",
        "terminal/serve/frontend.py",
    )
    for i, path in enumerate(long_files):
        ids = tok.encode(source(path), parse_special=False)
        while len(ids) < 8192:
            ids += tok.encode(source("docs/INSTALL.md"), parse_special=False)
        start = (len(ids) - 8192) // 2
        save(f"tail-src{i}", ids[start : start + 8192])


def fixtures(tok, template, dest, wiki=None, sweep=False):
    def source(name):
        return subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=ROOT, text=True)

    def save(key, ids):
        (dest / f"{key}.ids").write_text(" ".join(map(str, ids)), encoding="ascii")
        manifest.append({"name": key, "tokens": len(ids), "sha256": digest(ids)})

    dest.mkdir()
    manifest = []
    if sweep:
        sweep_fixtures(tok, source, save, wiki)
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return
    save("calibration", calibration(tok, template))
    for size, data in ((768, SHORT), (2048, LONG)):
        for key, name, offset in data:
            text = source(name)
            if size == 2048:
                text += "\n" + source("docs/BENCHMARK_PROTOCOL.md")
            ids = tok.encode(text, parse_special=False)
            check(len(ids) >= size, "short source")
            start = min(offset, len(ids) - size)
            save(f"probe-{key}", ids[start : start + size])
            manifest[-1].update(source=name, offset=start)
    # The first rejection used the first 512 tokens of the 8K source prompt.
    # Preserve the input for a like-for-like comparison of the last 256 logits.
    prompt = source_prompt(
        ROOT,
        SIZES["start"],
        lambda text: encode(tok, template, text),
        lambda text: tok.encode(text, parse_special=False),
    )
    for width in (512, 2048):
        save(f"screen-{width}", prompt[:width])
    # Two independent longer controls let us compare a split with the
    # untouched forward pass on an unprotected prefix spanning several chunks.
    file = "engine/src/prefill/prefill.cpp"
    code = tok.encode(source(file), parse_special=False)
    check(len(code) >= 8192, "short control source")
    at = (len(code) - 8192) // 2
    save("control-code", code[at : at + 8192])
    manifest[-1].update(source=file, offset=at)
    if wiki:
        for name, offset, ids in wiki_slices(tok, wiki):
            save(name, ids)
            manifest[-1].update(source="wikitext-2-raw-v1/test", offset=offset)
        # Blocks 9-12 do not overlap the 32 shorter test excerpts.
        prose = tok.encode(wiki.read_bytes().decode("utf-8"), parse_special=False)
        save("control-prose", prose[9 * 2048 : 13 * 2048])
        manifest[-1].update(source="wikitext-2-raw-v1/test", offset=9 * 2048)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


# Six distinct checks of behaviour, each at four lengths and insertion depths.
# All data is generated locally. The model never sees an answer key.
def cases():
    for index, n in enumerate((42, 87, 181, 352)):
        names = ["CEDAR", "LIME", "ALMOND", "MAPLE"]
        block = [
            f"Log {i} | rack {i % 17} | {names[i % 4]} | tag A{(i * 101 + 27) % 997:03d} | count {i % 41}\n"
            for i in range(n)
        ]

        def material(records, block=block):
            data = list(block)
            for pos, fact in sorted(records, reverse=True):
                data.insert(int(len(block) * pos), fact + "\n")
            return "Here is the run log for one shift.\n" + "".join(data) + "End of shift.\n"

        key = 3107 + 573 * index
        text = material(
            [
                (0.03, f"Parcel {key} moved to depot {83 + index}."),
                (0.50, f"Parcel {key + 1} moved to depot {81 - index}."),
                (0.76, f"Depot {83 + index} uses seal T{key + 147}."),
            ]
        )
        yield (
            f"join-{index}",
            text + f"Which seal should be on parcel {key}? Reply only with its seal code.",
            f"T{key + 147}",
        )

        # The last edit omits a field and must leave the preceding change intact.
        text = material(
            [
                (0.09, f"INSERT item 72 with colour {names[index]}, size 8, count 9."),
                (0.32, f"UPDATE item 72 SET colour = {names[(index + 1) % 4]}, size = {11 + index}."),
                (0.54, "UPDATE item 73 SET colour = DUNE, size = 0."),
                (0.81, "UPDATE item 72 SET count = NULL."),
            ]
        )
        yield (
            f"update-{index}",
            text
            + (
                "Apply the statements for item 72 in recorded order. What is its final state? "
                "Return exactly colour,size,count in that order, comma separated, using NULL for null."
            ),
            (f"{names[(index + 1) % 4]},{11 + index},NULL"),
        )

        depth = (0.04, 0.28, 0.55, 0.85)[index]
        text = material(
            [
                (
                    depth,
                    (
                        f"Runs start at 0. After every {11 + index} runs, a new file opens. "
                        f"The first file is number {2 + index}."
                    ),
                )
            ]
        )
        run = (11 + index) * (5 + index) - (index % 2)
        yield (
            f"boundary-{index}",
            text + f"Which file contains run {run}? Reply only with the file number.",
            (str(2 + index + run // (11 + index))),
        )

        text = material(
            [
                (0.07, f"Accepted units for batch F: {23 + index * 8}."),
                (0.12, "Rejected units for batch F: 220."),
                (0.66, f"Accepted units for batch F: {96 - index * 3}."),
                (0.85, "Accepted units for batch G: 35."),
            ]
        )
        yield (
            f"sum-{index}",
            text
            + ("How many accepted units in batch F in total across entries? Reply only with the number."),
            str(119 + 5 * index),
        )

        # The instruction uses an earlier policy and a later fact.
        text = material(
            [
                (
                    0.02,
                    (
                        f"Policy for state B: run inspect_bin for a count under {17 + index}, "
                        "otherwise run print_label. For state A use scan_rack."
                    ),
                ),
                (0.51, f"At closing, the state was B, count {17 + index - index % 2}."),
            ]
        )
        yield (
            f"tool-name-{index}",
            text
            + (
                "What is the next operation at closing? "
                "Return only its exact function name without parentheses."
            ),
            ("inspect_bin" if index % 2 else "print_label"),
        )

        text = material(
            [
                (depth, f"Function under test in Python:\ndef step(x):\n    return (3*x + {index + 2}) % 17"),
                (0.46, f"The starting argument of step is {10 + index}."),
            ]
        )

        def step(x, addend=index + 2):
            return (3 * x + addend) % 17

        yield (
            f"trace-{index}",
            text
            + (
                "Call step twice, using the first result as the second input. "
                "Reply only with the final integer."
            ),
            str(step(step(10 + index))),
        )


def native_events(tok, ids, reason, tools=None):
    parser = g.OutputParser(tools=tools)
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
    # The worker emits "eos" for either final token. The frontend consumes
    # the stop token and completes an open ATEM call with "stop". A length
    # cap or a cancellation must never turn a partial call into a valid one.
    complete = reason == "eos" and bool(ids) and ids[-1] in g.STOP
    events.extend(parser.finish("stop" if complete else "length"))
    return events, parser.unread


def visible(tok, ids, native, reason):
    if not native:
        return tok.decode([i for i in ids if i not in g.STOP]).strip()
    events, _ = native_events(tok, ids, reason)
    return "".join(ev.text for ev in events if ev.kind == "content").strip()


def grade(answer, expected):
    def normal(s):
        return re.sub(r"\s*,\s*", ",", s.strip().strip("`").strip()).casefold()

    return normal(answer) == normal(expected)


def task_check(worker, tok, template, report, native, block):
    opts = "cache_prompt=0 dflash2=1 "
    opts += "temperature=1 top_k=64 top_p=0.95 seed=1717" if native else "temperature=0"
    count = 4096 if native else 48
    report.update(options=opts, cap=count, block=block)
    for key, prompt, expected in cases():
        if block is not None and not key.endswith("-" + str(block)):
            continue
        ids = encode(tok, template, prompt, native)
        tokens, reused = worker.run(key, ids, count, opts)
        check(reused == 0, "unexpected prefix hit")
        row = report["runs"][-1]
        answer = visible(tok, tokens, native, row["finish"])
        # Retain hashes and grades only, never private reasoning.
        row.update(
            expected=expected,
            success=grade(answer, expected),
            answered=bool(answer),
            answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
        )
        print("  grade", key, row["success"], row["finish"], row["answered"], flush=True)
    report["score"] = sum(row["success"] for row in report["runs"])
    report["total"] = len(report["runs"])


def clear(worker):
    worker.send("CLEAR")
    check(worker.line() == "CLEARED", "CLEAR failed")


def speed_check(worker, tok, template, long):
    def direct(text):
        return encode(tok, template, text)

    def raw(text):
        return tok.encode(text, parse_special=False)

    # Check the first uncached source request immediately after loading. Both
    # input families and the answer header match the R2 benchmark exactly.
    ids = source_prompt(ROOT, SIZES["start"], direct, raw)
    exercise(worker, "start", ids, direct, raw)
    ids = direct(
        "The code is ORANGE."
        + " Grey stone and a quiet sea." * 1138
        + " What is the code? Just the word please."
    )
    check(len(ids) == 8137, "unexpected synthetic prompt size")
    exercise(worker, "cold", ids, direct, raw)
    for case in long:
        clear(worker)
        ids = source_prompt(ROOT, SIZES[case], direct, raw)
        exercise(worker, case, ids, direct, raw)


def warmed_source(worker, tok, template):
    """Repeat an uncached read after model initialization and a warm-up."""

    def direct(text):
        return encode(tok, template, text)

    def raw(text):
        return tok.encode(text, parse_special=False)

    worker.run("warm_up", direct("Say hello."), 8, "cache_prompt=0 temperature=0")
    for case in ("start", "code-32k", "code-64k"):
        ids = source_prompt(ROOT, SIZES[case], direct, raw)
        first = None
        for _ in range(3 if case == "start" else 1):
            clear(worker)
            tokens, reused = worker.run(case, ids, 96, "temperature=0 dflash2=1")
            check(reused == 0, "source read should be uncached")
            check(first is None or first == tokens, "cold repetition changed tokens")
            first = tokens


def split(width):
    return 0 if width < 512 else (width - 256) // 128 * 128


def resume_check(worker, tok, template):
    # Test distinct paths through the 128-token boundary, including the
    # 2,048-token sliding window and a long answer that wraps the KV ring.
    def ids(n):
        return encode(
            tok,
            template,
            "A marker is OPAL."
            + " Dry stone walls, grey river banks." * 1400
            + " Which marker? Answer briefly.",
        )[:n]

    opts = "temperature=0 dflash2=1"
    for size, extra in (
        (511, 1),
        (512, 127),
        (551, 100),
        (2048, 33),
        (2048, 128),
        (4095, 257),
        (4480, 3072),
        (7631, 753),
    ):
        clear(worker)
        base = ids(size)
        extended = ids(size + extra)
        check(len(extended) == size + extra, "insufficient test tokens")
        worker.run(f"base-{size}-{extra}", base, 8, opts)
        worker.run("unrelated", encode(tok, template, "What is a bleacher?"), 8, opts)
        warm, n = worker.run("restored", extended, 24, opts)
        trial = worker.report["runs"][-1]
        mixed = (
            "experimental_a4=" in worker.report["info"]
            and "experimental_a4=control" not in worker.report["info"]
        )
        expected = split(size) if mixed and split(size) != split(size + extra) else size
        check(n == expected, f"wrong reuse at {size} + {extra}: {n} instead of {expected}")
        clear(worker)
        cold, n = worker.run("from_start", extended, 24, opts)
        trial["cold_match"] = warm == cold
        check(n == 0 and warm == cold, f"replayed tokens changed at {size} + {extra}")


def run(args, tok, template):
    check(not args.out.exists(), "choose a new report")
    cmd = [str(args.exe.resolve()), "--serve", "--model", str(args.model), "--dflash-model", str(args.draft)]
    if args.profile:
        cmd.extend(["--a4-profile", args.profile])
    report = {
        "binary_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        "mode": args.mode,
        "profile": args.profile,
        "runs": [],
    }
    native = args.mode == "native"
    with Worker(cmd, report) as worker:
        actual = [v for v in report["info"].split() if v.startswith("experimental_a4=")]
        expected = ["experimental_a4=" + args.profile] if args.profile else []
        check(actual == expected, "experimental binaries need an explicit matching --profile")
        if args.mode == "prefill":
            speed_check(worker, tok, template, args.long)
        elif args.mode == "warmed-source":
            warmed_source(worker, tok, template)
        elif args.mode == "resume":
            resume_check(worker, tok, template)
        else:
            task_check(worker, tok, template, report, native, args.block)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if "total" not in report:
        return
    print(f"{args.mode} {args.profile} {report['score']}/{report['total']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument(
        "--mode",
        choices=("fixtures", "sweep-fixtures", "direct", "native", "prefill", "warmed-source", "resume"),
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--wiki-text",
        type=Path,
        help="optionally include the pinned WikiText-2 test excerpts in --mode fixtures",
    )
    parser.add_argument("--block", type=int, choices=range(4), help="one of four six-task sets")
    parser.add_argument(
        "--long",
        choices=("code-32k", "code-64k"),
        action="append",
        default=[],
        help="also measure longer source reads during --mode prefill",
    )
    args = parser.parse_args()
    make_inputs = args.mode in ("fixtures", "sweep-fixtures")
    if args.mode == "sweep-fixtures" and not args.wiki_text:
        parser.error("sweep-fixtures requires --wiki-text")
    if (args.wiki_text and not make_inputs) or (args.long and args.mode != "prefill"):
        parser.error("--wiki-text requires fixtures and --long requires prefill")
    if args.block is not None and args.mode not in ("direct", "native"):
        parser.error("--block requires direct or native")
    tok = g.tokenizer(args.model)
    template = ChatTemplate(args.model / "chat_template.jinja")
    if make_inputs:
        fixtures(tok, template, args.out, args.wiki_text, sweep=args.mode == "sweep-fixtures")
    else:
        if not (args.draft and args.exe):
            parser.error("please specify --draft and --exe")
        run(args, tok, template)


if __name__ == "__main__":
    main()
