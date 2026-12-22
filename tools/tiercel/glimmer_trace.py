"""Summarize one mixed prefill from a rocprofv3 kernel CSV without host identifiers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys


def summarize(events, tokens):
    if tokens not in (8192, 65536):
        raise ValueError("use the frozen 8K or 64K prefill")
    # rocprofv3 can flush records out of order. The first EmbedKernel
    # belongs to calibration. The last 256 prompt rows run at W4A8.
    rows = sorted(events, key=lambda x: int(x["Start_Timestamp"]))
    starts = [i for i, x in enumerate(rows) if "::EmbedKernel(" in x["Kernel_Name"]]
    groups = tokens // 2048
    batches = [512] + [2048] * (groups - 1) + [1792, 256]
    if [int(rows[i]["Grid_Size_X"]) for i in starts] != [n * 256 for n in batches]:
        raise ValueError("expected calibration followed by exactly one mixed prompt")
    selected = rows[starts[1]:]
    if len({r["Queue_Id"] for r in selected}) != 1:
        raise ValueError("expected a single queue")
    last = 0
    kernels = {}
    for row in selected:
        start = int(row["Start_Timestamp"])
        end = int(row["End_Timestamp"])
        if start < last or end <= start:
            raise ValueError("invalid or overlapping kernel intervals")
        last = end
        namespace = "gufo::models::muse_glimmer::rocm::(anonymous namespace)::"
        if namespace not in row["Kernel_Name"]:
            raise ValueError("unexpected kernel in prefill interval")
        name = row["Kernel_Name"].split(namespace)[-1].split("(")[0]
        record = kernels.setdefault(name, {"calls": 0, "ns": 0})
        record["calls"] += 1
        record["ns"] += end - start
    if name != "CapKernel" or kernels["CapKernel"]["calls"] != groups + 1:
        raise ValueError("incomplete prompt trace")
    return dict(prompt=tokens, batches=batches[1:], kernels=dict(sorted(kernels.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="rocprofv3 *_kernel_trace.csv")
    parser.add_argument("--exe", type=Path, required=True, help="traced mixed worker")
    parser.add_argument("--request", type=Path, required=True, help="worker input with GEN on the first line")
    args = parser.parse_args()
    with args.request.open(encoding="utf-8") as f:
        *options, ids = f.readline().split()
    if options != ["GEN", "0", "prefill=1", "cache_prompt=0"]:
        parser.error("expected a single uncached prefill")
    tokens = [int(i) for i in ids.split(",")]
    with args.trace.open(encoding="utf-8", newline="") as f:
        result = summarize(csv.DictReader(f), len(tokens))
    result["binary_sha256"] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
    result["prompt_sha256"] = hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, struct.error) as error:
        sys.exit(f"Invalid prefill trace: {error}")
