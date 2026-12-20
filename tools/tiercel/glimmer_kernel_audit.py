"""Read the actual gfx1151 images in a linked Glimmer worker, without running it.

Use ROCm's llvm-objdump, llvm-readelf and llvm-cxxfilt on PATH. The assembly
check counts explicit scratch instructions. The metadata check also catches a
private allocation or a spill when no scratch mnemonic is visible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

COUNTS = (
    "sgpr_count", "vgpr_count", "sgpr_spill_count", "vgpr_spill_count",
    "group_segment_fixed_size", "private_segment_fixed_size",
)


def flagged(k):
    return any(k[f] for f in ("sgpr_spill_count", "vgpr_spill_count",
                             "private_segment_fixed_size", "uses_dynamic_stack", "scratch_ops"))


def entries(metadata, assembly):
    """Parse the AMDGPU metadata format from ROCm LLVM. Fail on missing evidence."""
    records = re.split(r"^  - \.", metadata, flags=re.MULTILINE)[1:]
    if not records or not re.search(r"^amdhsa.target:\s+amdgcn-amd-amdhsa--gfx1151\b", metadata, re.MULTILINE):
        raise ValueError("expected gfx1151 AMDGPU kernel records")
    symbols = set()
    for entry in records:
        fields = dict(re.findall(r"^    \.([a-z0-9_]+): +(\S+)", entry, re.MULTILINE))
        symbol = fields["name"]
        if symbol in symbols or fields["symbol"] != symbol + ".kd":
            raise ValueError(f"ambiguous descriptor for {symbol}")
        symbols.add(symbol)
        start = re.search(r"^[0-9a-fA-F]+ <" + re.escape(symbol) + r">:\s*$", assembly, re.MULTILINE)
        if not start:
            raise ValueError(f"no disassembly for {symbol}")
        body = re.split(r"^[0-9a-fA-F]+ <[^>]+>:", assembly[start.end():], maxsplit=1, flags=re.MULTILINE)[0]
        if not body.strip() or fields["uses_dynamic_stack"] not in ("true", "false"):
            raise ValueError(f"incomplete disassembly or stack data for {symbol}")
        data = {field: int(fields[field]) for field in COUNTS}
        data["uses_dynamic_stack"] = fields["uses_dynamic_stack"] == "true"
        data["scratch_ops"] = len(re.findall(r"^\s*scratch_\w+", body, re.MULTILINE))
        yield {"symbol": symbol, **data}
    if len(symbols) != len(re.findall(r"^    \.symbol:", metadata, re.MULTILINE)):
        raise ValueError("kernel count disagrees with descriptor count")


def inventory(exe):
    kernels = []
    with tempfile.TemporaryDirectory() as temp:
        # --offloading extracts alongside the executable, so use a private copy.
        local = Path(temp, "worker")
        shutil.copyfile(exe, local)
        worker = hashlib.sha256(local.read_bytes()).hexdigest()
        subprocess.run(["llvm-objdump", "--offloading", "worker"], check=True,
                       stdout=subprocess.DEVNULL, cwd=temp)
        objects = sorted(local.parent.glob("worker.*gfx1151"))
        if len(objects) != 7:
            raise ValueError(f"expected all seven Glimmer HIP images, found {len(objects)}")
        for idx, obj in enumerate(objects):
            metadata = subprocess.check_output(["llvm-readelf", "-n", obj], text=True)
            assembly = subprocess.check_output(["llvm-objdump", "-d", obj], text=True)
            records = list(entries(metadata, assembly))
            count = len(re.findall(r"^\s*scratch_\w+", assembly, re.MULTILINE))
            if count != sum(r["scratch_ops"] for r in records):
                raise ValueError(f"{obj.name} has scratch instructions outside kernel bodies")
            for row in records:
                name = subprocess.check_output(["llvm-cxxfilt", row.pop("symbol")], text=True).strip()
                kernels.append({"image": idx, "name": name, **row})
    return {"binary_sha256": worker, "architecture": "gfx1151", "images": len(objects), "kernels": kernels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expect", type=int, help="require this many compiled kernel entries")
    parser.add_argument("--check", action="store_true", help="fail on spills or private memory use")
    args = parser.parse_args()
    report = inventory(args.worker)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    kernels = report["kernels"]
    print(f"{len(kernels)} gfx1151 kernels in {report['binary_sha256']}")
    if args.expect is not None and args.expect != len(kernels):
        parser.error(f"expected {args.expect} entries, found {len(kernels)}")
    problems = [k for k in kernels if flagged(k)]
    for row in problems:
        print(f"{row['name']}  private bytes={row['private_segment_fixed_size']} "
              f"SGPR spills={row['sgpr_spill_count']} VGPR spills={row['vgpr_spill_count']} "
              f"scratch instructions={row['scratch_ops']} dynamic stack={row['uses_dynamic_stack']}")
    print(f"{len(problems)} kernels use private memory, a dynamic stack, spills or scratch operations")
    if args.check and problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
