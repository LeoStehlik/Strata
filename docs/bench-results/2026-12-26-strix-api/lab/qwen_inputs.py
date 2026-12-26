"""Re-create recorded Qwen4 or Flash-Next requests with the matching local pack."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "terminal/tools"))
from strata_tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="directory containing tokenizer/")
    parser.add_argument("--flash", choices=("longer", "shorter"),
                        help="use a Flash-Next tokenizer and the selected seven-request replay")
    opts = parser.parse_args()
    root = opts.pack / "tokenizer"
    vocab = json.loads((root / "vocab.json").read_bytes())
    pieces = [""] * len(vocab)
    for name, pos in vocab.items():
        pieces[pos] = name
    tok = Tokenizer(pieces, (root / "merges.txt").read_text(encoding="utf-8").split("\n"),
                    json.loads((root / "token_type.json").read_bytes()))
    if opts.flash:
        data = json.loads((HERE.parent / "raw/flash-text.json").read_bytes())
        commands = []
        for row in data["prompts"][opts.flash]:
            text = data["prompt_format"].format(text=row["text"])
            ids = tok.encode(text, parse_special=True)
            actual = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
            if actual != row["sha256"] or len(ids) != row["tokens"]:
                raise ValueError(f"prompt {row['case']} differs from the frozen token sequence")
            commands.append(data["request_template"].format(cache_prompt=row["cache_prompt"],
                                                            ids=",".join(map(str, ids))))
        print("\n".join(commands))
        return
    data = json.loads((HERE.parent / "raw/router.json").read_bytes())
    ref = next(x["runs"] for x in data["tests"] if x["name"] == "profile-pinned")
    requests = []
    for row, text in zip(ref, data["prompts"], strict=True):
        s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        ids = tok.encode(s, parse_special=True)
        if hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"prompt {row['id']} differs from the frozen token sequence")
        # Preserve the measured command line. Qwen ignores cache_prompt and
        # ignore_eos. Check REUSED and DONE for every run before comparing.
        requests.append(f"GEN {row['generated']} temperature=0 cache_prompt=0 ignore_eos=1 seed=42 "
                        + ",".join(map(str, ids)))
    print("\n".join(requests))


if __name__ == "__main__":
    main()
