"""Run two cold completion fixtures on the stock and Titus GGUF engines via stdin."""
import argparse
import json
import subprocess
from pathlib import Path

# Qwen4 tokenizer, plain-text completions. No chat template or sampling.
PROMPTS = {
    "The capital of France is": "760,6511,314,9338,369",
    "def add(a, b):\n    return": "727,884,2784,11,292,1590,198,262,460",
}


def run(args, engine, passes):
    cmd = [engine, "--serve", "--pack", args.pack, "--native", args.trunk,
           "--native-dense-gguf", args.trunk, "--ple-gguf", args.ple,
           "--expert-profile", args.profile, "--expert-cache", "64", "--mmap-experts",
           "--ple-io", "mmap", "--kv", "int8", "--max-context", "512", "--prefill", "64",
           "--spec", "2", "--conversation-cache-mib", "0", "--prompt-cache", "0", "--adapt-swaps", "0"]
    if passes > 1:
        cmd += ["--loop-adapter", args.adapter, "--loop-passes", str(passes)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    results = {}

    def read_until(marker):
        rows = []
        for line in proc.stdout:
            if line.startswith("ERR"):
                raise RuntimeError(line.strip())
            if line.startswith(("T ", "LP ")):
                rows.append(line.rstrip())
            if line.startswith(marker):
                return rows
        raise RuntimeError(f"engine exited before {marker}")

    try:
        read_until("READY ")
        for active in sorted({1, passes}):
            for prompt, ids in PROMPTS.items():
                proc.stdin.write(f"GEN 8 loop_passes={active} logprobs=10 {ids}\n")
                proc.stdin.flush()
                rows = read_until("DONE ")
                assert [line.split()[0] for line in rows] == ["T", "LP"] * 8, rows
                assert all(len(line.split()) == 12 for line in rows[1::2])
                results[f"{active}:{prompt}"] = rows
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        if proc.wait(timeout=15):
            raise RuntimeError("engine returned an error on exit")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "candidate", "pack", "trunk", "ple", "profile", "adapter"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    stock = run(args, args.stock, 1)
    two = run(args, args.candidate, 2)
    three = run(args, args.candidate, 3)
    for prompt in PROMPTS:
        assert stock["1:" + prompt] == two["1:" + prompt] == three["1:" + prompt]
        first = [result[f"{p}:{prompt}"][1] for p, result in ((1, stock), (2, two), (3, three))]
        assert len(set(first)) == 3, (prompt, first)
    print(json.dumps({"stock": stock, "two": two, "three": three}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
