"""Summarize one native or mixed prefill from a rocprofv3 kernel CSV without host identifiers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys


def summarize(events, tokens, *, native=False):
    if tokens not in (8192, 65536):
        raise ValueError("use the frozen 8K or 64K prefill")
    # rocprofv3 can flush records out of order. Only mixed runs have
    # a calibration batch and a separate 256-row W4A8 tail.
    rows = sorted(events, key=lambda x: int(x["Start_Timestamp"]))
    starts = [i for i, x in enumerate(rows) if "::EmbedKernel(" in x["Kernel_Name"]]
    groups = tokens // 2048
    batches = [2048] * groups if native else [512] + [2048] * (groups - 1) + [1792, 256]
    if [int(rows[i]["Grid_Size_X"]) for i in starts] != [n * 256 for n in batches]:
        raise ValueError("unexpected batch sequence for the chosen precision")
    selected = rows[starts[0 if native else 1]:]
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
    prompt_batches = batches if native else batches[1:]
    if name != "CapKernel" or kernels["CapKernel"]["calls"] != len(prompt_batches):
        raise ValueError("incomplete prompt trace")
    result = dict(prompt=tokens, batches=prompt_batches, kernels=dict(sorted(kernels.items())))
    if native:
        span = last - int(selected[0]["Start_Timestamp"])
        total = sum(k["ns"] for k in kernels.values())
        if any(name.startswith("GemmKernel4") for name in kernels):
            raise ValueError("mixed projection seen in a native trace")
        result.update(precision="native", span_ns=span, gap_ns=span - total)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="rocprofv3 *_kernel_trace.csv")
    parser.add_argument("--exe", type=Path, required=True, help="traced worker")
    parser.add_argument("--native", action="store_true", help="W4A8 throughout, no calibration")
    parser.add_argument("--request", type=Path, required=True, help="worker input with GEN on the first line")
    args = parser.parse_args()
    with args.request.open(encoding="utf-8") as f:
        *options, ids = f.readline().split()
    if options != ["GEN", "0", "prefill=1", "cache_prompt=0"]:
        parser.error("expected a single uncached prefill")
    tokens = [int(i) for i in ids.split(",")]
    with args.trace.open(encoding="utf-8", newline="") as f:
        result = summarize(csv.DictReader(f), len(tokens), native=args.native)
    result["binary_sha256"] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
    result["prompt_sha256"] = hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, struct.error) as error:
        sys.exit(f"Invalid prefill trace: {error}")
