#!/usr/bin/env python3
"""Replay one Glimmer R2 workload in a separate worker. Requires the model and a quiet GPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from glimmer_check import ANSWER, DATE, DEFAULT_EXE, ROOT, ChatTemplate, Worker, check, g
from glimmer_report import SOURCE

SIZES = {"start": 8192, "code-32k": 32768, "code-64k": 65536}
WIDTHS = (16, 17, 31, 32, 33, 42, 63, 64, 65, 82, 127, 128, 129, 256)


def source_text(repo, *, min_chars=360000,
                folders=("engine/src/muse_glimmer", "engine/include/strata/core", "engine/src/prefill")):
    """Use a fixed source revision so changes to the checkout cannot change the measured input."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo).decode("utf-8")

    parts = []
    for folder in folders:
        for name in git("ls-tree", "-r", "--name-only", SOURCE, "--", folder).splitlines():
            if name.endswith((".cpp", ".hpp", ".c", ".h")):
                parts.append("\nFile " + name + "\n" + git("show", SOURCE + ":" + name))
                if sum(map(len, parts)) > min_chars:
                    return "".join(parts)
    return "".join(parts)


def source_prompt(repo, size, direct, encode):
    marker = "MUSE_CODE_CHUNK_X372"
    template = direct("Read the following extract from the Strata source tree. The last file might be truncated.\n"
                      + marker + "\nEnd of extract. In a short paragraph, explain how the Muse Glimmer worker "
                      "decides how many fresh prompt tokens to run after it restores a cached prefix. "
                      "Name the file where you see this.")
    key = encode(marker)
    index = next(i for i in range(len(template)) if template[i:i+len(key)] == key)
    count = size - len(template) + len(key)
    # Preserve the original input on the published <= 64K comparisons.
    # Longer prompts continue into the next files in the same pinned tree.
    text = source_text(repo, min_chars=max(360000, 5 * size))
    ids = template[:index] + encode(text)[:count] + template[index+len(key):]
    check(len(ids) == size, "unexpected size for source prompt")
    return ids


def exercise(worker, case, ids, direct, encode):
    if case != "start":
        worker.run("warm_up", direct("Say hello."), 8, "cache_prompt=0 temperature=0")
    for _ in range(3 if case == "cold" else 1):
        if case == "cold":
            worker.send("CLEAR")
            check(worker.line() == "CLEARED", "could not clear the prompt cache")
        cap = 96 if case in SIZES else 16
        opts = "temperature=0" if case == "cold" else "temperature=0 dflash2=1"
        first, reused = worker.run("first" if case == "start" else "cold", ids, cap, opts)
        check(reused == 0, "unexpected cached input")
        repeat, reused = worker.run("return", ids, cap, opts)
        check(reused == len(ids) and first == repeat, "repeat differs or missed the cache")
    opts = "temperature=0 dflash2=1 ckpt=0"
    if case == "suffix":
        for i in range(3):
            for width in (WIDTHS[::-1] if i == 1 else WIDTHS):
                tail = encode(" Follow the instructions carefully. " * (1 + width // 4)
                              + " What colour was the code? Just the word please.")[-width:]
                check(len(tail) == width, "short input for suffix")
                _, n = worker.run(f"w{width}_{i}", ids + tail, 4, opts)
                check(n == len(ids), "wrong restored prefix")
    if case in ("code-32k", "code-64k"):
        other = direct("Name the colour. " + "BLUE is the colour in this passage. " * 350 + " Say the colour only.")
        worker.run("switch", other, 8, "temperature=0")
        for label, tail in (("append", " Write just the file name now." + " Focus on the prefix." * 7),
                            ("branch", " Explain which information is required to rule out reuse."
                             + " Name a check." * 18)):
            _, n = worker.run(label, ids + encode(tail), 32, opts)
            check(n == len(ids), "wrong restored source prefix")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=["cold", "suffix", *SIZES])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--draft", required=True, type=Path)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--repo", type=Path, default=ROOT, help="Strata checkout containing " + SOURCE)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    check(not args.out.exists(), "choose a new output file")
    tok = g.tokenizer(args.model)
    template = ChatTemplate(args.model / "chat_template.jinja")

    def direct(text):
        msg = [{"role": "user", "content": text}]
        return tok.encode(g.render_native(template, msg, current_date=DATE) + ANSWER, parse_special=True)

    def encode(text):
        return tok.encode(text, parse_special=False)

    data = {"binary_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(), "runs": []}
    if args.case in SIZES:
        data["source"] = SOURCE
        ids = source_prompt(args.repo, SIZES[args.case], direct, encode)
    else:
        ids = direct("The code is ORANGE." + " Grey stone and a quiet sea." * 1138
                     + " What is the code? Just the word please.")
        check(len(ids) == 8137, "unexpected synthetic prompt size")

    command = [str(args.exe.resolve()), "--serve", "--model", str(args.model), "--dflash-model", str(args.draft)]
    with Worker(command, data) as worker:
        exercise(worker, args.case, ids, direct, encode)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    for row in data["runs"]:
        if row["label"] in ("cold", "first"):
            print(f"{row['fresh']:,} fresh tokens in {row['prompt_ms']/1000:.3f} s, {row['prefill_tps']:.2f} tok/s")


if __name__ == "__main__":
    main()
