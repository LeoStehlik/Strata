#!/usr/bin/env python3
"""Verify the official Muse Glimmer 1.5 INT4 files, optionally fetching missing files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.parse

MANIFEST = Path(__file__).with_suffix(".json")


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == entry["sha256"]


def materialize(root, spec, download):
    if download:
        root.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, entry in spec["files"].items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"invalid filename {name}")
        final = root / name
        if not verify(final, entry):
            if final.exists() or final.is_symlink():
                raise ValueError(f"digest or length mismatch, retained existing file {final}")
            if not download:
                raise ValueError(f"missing {final}")
            tmp = final.with_name(name + ".part")
            if tmp.is_symlink():
                raise ValueError(f"refusing partial symlink {tmp}")
            url = f'https://huggingface.co/{spec["repo"]}/resolve/{spec["revision"]}/{urllib.parse.quote(name)}'
            if not tmp.exists() or tmp.stat().st_size < entry["bytes"]:
                print(f"Downloading {name} ({entry['bytes']:,} bytes)", flush=True)
                subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https",
                                "--fail", "--location", "--show-error", "--silent",
                                "--connect-timeout", "20", "--speed-time", "60", "--speed-limit", "10000",
                                "--retry", "5", "--continue-at", "-", "--output", str(tmp), url], check=True)
            if not verify(tmp, entry):
                raise ValueError(f"partial file failed validation, move it aside and retry: {tmp}")
            # Do not replace an existing file, even if a concurrent download completed.
            final.hardlink_to(tmp)
            tmp.unlink()
        print(f"Verified {final}", flush=True)
        total += entry["bytes"]
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing INT4 and optionally INT4-assistant")
    parser.add_argument("--download", action="store_true", help="resume missing files with curl")
    parser.add_argument("--draft", action="store_true", help="also check the DFlash-2 assistant")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    try:
        total = materialize(args.root / "INT4", manifest["INT4"], args.download)
        if args.draft:
            total += materialize(args.root / "INT4-assistant", manifest["INT4-assistant"], args.download)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        parser.exit(1, f"{err}\n")
    print(f"All requested files verified ({total:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
