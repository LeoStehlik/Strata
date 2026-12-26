#!/usr/bin/env python3
"""Compare gfx1151 route-and-plan dispatches from two rocprofv3 kernel traces.

Pass the baseline CSV first. Include only projection + planning kernels in
the sums, leaving any scheduling gaps out of the comparison. The first
call and graph warmup are intentionally included. No model files needed.
"""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
import statistics


def samples(rows, fused):
    last = {}
    widths = collections.defaultdict(list)
    for row in rows:
        key = (row["Agent_Id"], row["Queue_Id"], row["Stream_Id"])
        name = row["Kernel_Name"].replace("(anonymous namespace)::", "").split("(")[0].split("::")[-1]
        start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
        duration = end - start
        if duration < 0:
            raise ValueError("invalid timestamps")
        if name.startswith("route_and_plan_256x8_"):
            width = int(row["Workgroup_Size_Y"])
            typ = "t1" if width == 1 else "m4" if width <= 4 else "m8"
            if fused or width not in range(1, 9) or not name.startswith("route_and_plan_256x8_" + typ + "_kernel"):
                raise ValueError("unexpected baseline routing shape")
            prev, elapsed, stop = last.get(key, ("", 0, 0))
            expected = "bf16_f32_mmvf_aux1_kernel" if width == 1 else "bf16_f32_mmvf_rows_kernel"
            if not prev.startswith(expected + "<") or stop > start:
                raise ValueError("missing or overlapping projection before route")
            widths[width].append(duration + elapsed)
        elif name.startswith("router_gemv_and_plan_256x8_kernel"):
            match = re.search(r"kernel<([1-8]),", name)
            if not fused or not match:
                raise ValueError("unexpected fused dispatch")
            widths[int(match[1])].append(duration)
        last[key] = (name, duration, end)
    if not widths:
        raise ValueError("no matching router calls")
    return widths


def report(before, after):
    if set(before) != set(after) or any(len(before[w]) != len(after[w]) for w in before):
        raise ValueError("the width histograms differ")
    return {str(w): dict(calls=len(before[w]), baseline_ns=sum(before[w]), fused_ns=sum(after[w]),
                         baseline_median_ns=statistics.median(before[w]),
                         fused_median_ns=statistics.median(after[w])) for w in sorted(before)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("fused", type=Path)
    args = parser.parse_args()
    with args.baseline.open(newline="") as a, args.fused.open(newline="") as b:
        print(json.dumps(report(samples(csv.DictReader(a), False), samples(csv.DictReader(b), True)), indent=2))
