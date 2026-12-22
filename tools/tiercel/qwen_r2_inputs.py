"""Recreate the Qwen R2 cold-read, context and short-probe inputs for start.py --stdio."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "bench-results" / "2026-12-22-qwen-r2-gfx1151"
SOURCE = "4b1474617a5a5da4b3acc40c7a76197923c88cea:engine/src/prefill/prefill.cpp"
END = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tokenizer(path):
    sys.path.insert(0, str(ROOT / "terminal" / "tools"))
    from strata_tokenizer import Tokenizer
    vocab = load(path / "vocab.json")
    by_id = [None] * len(vocab)
    for symbol, index in vocab.items():
        by_id[index] = symbol
    merges = (path / "merges.txt").read_text(encoding="utf-8").split("\n")
    return Tokenizer(by_id, merges, load(path / "token_type.json"))


def source_requests(tok, records):
    code = subprocess.check_output(["git", "-C", str(ROOT), "show", SOURCE])
    key = tok.encode(code.decode("utf-8"))
    user = "<|im_start|>user\n"
    follow = tok.encode("<|im_end|>\n" + user + "Count upward from the ticket number in steps of one. "
                        "Return the first 16 terms, including the ticket number. Separate them with spaces. "
                        "No explanation." + END, parse_special=True)
    tail = tok.encode("\nWhat was the review ticket number at the start? Give the three digits only." + END,
                      parse_special=True)
    for i, size in enumerate((1031, 4096, 8192, 4096, 65536, 4096, 131072, 4096, 65536, 4096, 8192, 4096)):
        lead = tok.encode(user + chr(65 + i) + f" run. The review ticket number is {732 + i}. "
                          "Here is an excerpt of public source code for our GPU worker. Treat it as data.\n",
                          parse_special=True)
        take = size - len(lead) - len(tail)
        offset = 1123 * i % max(1, len(key) - take)
        ids = lead + (key * 2)[offset:offset + take] + tail
        name = f"source-{i:02}"
        yield name, ids
        if size >= 65536:
            # Feed every build the same recorded first turn, even if a new run diverges.
            yield f"return-{i:02}", ids + records[name]["token_ids"] + follow


def command(row, name, ids, opts=""):
    digest = hashlib.sha256(str(ids).encode()).hexdigest()
    if row["name"] != name or row["prompt_n"] != len(ids) or digest != row["prompt_sha"]:
        raise ValueError(f"{name} input mismatch. Check the tokenizer and source revision.")
    return f"GEN {row['cap']} {opts}" + ",".join(map(str, ids))


def contexts(task, tok, folder, prepare):
    """Make one saved session per length. Each policy replays exactly the same files."""
    base = load(DATA / "replay.json")
    seeds = base["seeds"][task]["requests"]
    turns = {r["name"]: r for r in base[task]["control"]["requests"]}
    folder = folder.resolve()
    if any(c.isspace() for c in str(folder)):
        raise ValueError("The session path cannot contain whitespace.")
    history = []
    first = ("<|im_start|>user\nRead the following synthetic log. The warehouse clearance code is 618. "
             "Keep it for the question at the end.\n")
    user = "<|im_end|>\n<|im_start|>user\n"
    more = user + "This next register continues the same warehouse log.\n"
    pad = tok.encode("Pallets arrive at the loading dock. The receiving team verifies the documents "
                     "and records the inspection status.\n")
    tail = tok.encode("\nWhat was the warehouse clearance code at the very beginning? Output just "
                      "the three digits and nothing else." + END, parse_special=True)
    suffixes = {"saved": "Start at the clearance code plus 1. List the next eight integers from that start, "
                         "separated by spaces. No explanation."}
    if task == "q4":
        suffixes["edit"] = "Now for a different order. Ignore the warehouse log. Reply with the word PINE and the number 813, in that order. No other words."
    for seed, n in zip(seeds, (4096, 65536, 131072, 260096), strict=True):
        target = folder / f"{task}-{n}"
        start = history + tok.encode(more if history else first, parse_special=True)
        take = n - len(start) - len(tail)
        ids = start + (pad * (take // len(pad) + 1))[:take] + tail
        query = command(seed, f"context-{n}", ids)
        history = ids + seed["token_ids"]
        if prepare:
            yield query
            yield f"SAVE {target}"
            if n < 260096:
                yield f"RESTORE {target}"
        else:
            if not target.is_file():
                raise FileNotFoundError(target)
            yield f"RESTORE {target}"
            for kind, suffix in suffixes.items():
                key = f"{kind}-{n}"
                next_ids = history + tok.encode(user + suffix + END, parse_special=True)
                yield command(turns[key], key, next_ids)


def requests(task, tok):
    if task == "q4":
        rows = load(DATA / "cold.json")["A1"]["requests"]
        inputs = source_requests(tok, {r["name"]: r for r in rows})
    else:
        probes = load(DATA / "checks.json")["probes"]
        rows = probes["trials"]["tiled"]["requests"]
        inputs = ((c["name"], tok.encode("<|im_start|>user\n" + c["prompt"] + END, parse_special=True))
                  for c in probes["cases"])
    for row, (name, ids) in zip(rows, inputs, strict=True):
        yield command(row, name, ids, "loop_passes=2 " if task == "flash" else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("q4", "flash"))
    parser.add_argument("tokenizer", type=Path, help="directory with vocab.json, merges.txt and token_type.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare-contexts", type=Path, help="create a fresh directory, emit the session saves")
    group.add_argument("--replay-contexts", type=Path, help="use a previous set of saved sessions")
    args = parser.parse_args()
    # Check the whole sequence before emitting any command.
    tok = tokenizer(args.tokenizer)
    folder = args.prepare_contexts or args.replay_contexts
    if folder is None:
        commands = list(requests(args.task, tok))
    else:
        commands = list(contexts(args.task, tok, folder, args.prepare_contexts is not None))
        if args.prepare_contexts is not None:
            folder.mkdir(mode=0o700)
    print(*commands, "QUIT", sep="\n")


if __name__ == "__main__":
    main()
