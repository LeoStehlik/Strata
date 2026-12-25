#!/usr/bin/env python3
"""Run the Muse Glimmer 1.5 HIP profile with Strata's own HTTP server."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "muse-glimmer-1.5-30b-int4"
WORKER = "strata-muse-glimmer"


def native_worker(root):
    """The unsuffixed executable in R3 through R5.1 used mixed activations."""
    manifest = root / "BUILD.json"
    main = root / "bin" / WORKER
    legacy = main.with_name(WORKER + "-native")
    if manifest.is_file():
        build = json.loads(manifest.read_text(encoding="utf-8"))
        if build.get("prefill", "").endswith("-mixed") or "mixed_worker" in build:
            return legacy
        return main
    if legacy.is_file():
        return legacy
    return main if main.is_file() else root / "build-glimmer" / WORKER


DEFAULT_EXE = native_worker(ROOT)


def mixed_worker(exe):
    """Recognise legacy paths for migration errors and historical diagnostics."""
    return (exe.name == WORKER + "-a4-lab" or
            (exe.name == WORKER and exe.parent.name == "bin" and
             native_worker(exe.parent.parent).name == WORKER + "-native"))


def profile(args):
    for name, lo, hi in (("context", 256, 262144), ("chunk", 32, 2048), ("cache_mib", 0, 65536),
                         ("cache_slots", 0, 64), ("cache_min", 0, 262144), ("min_free_mib", 0, 131072),
                         ("port", 1, 65535)):
        if not lo <= getattr(args, name) <= hi:
            raise ValueError(f"--{name.replace('_', '-')} must be in {lo}..{hi}")
    model = args.model.resolve()
    exe = (args.exe or DEFAULT_EXE).resolve()
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f"missing executable {exe}")
    if mixed_worker(exe):
        raise ValueError("Mixed prefill was retired in R5.2. Use the native worker or reproduce mixed runs with R5.1.")
    if not (model / "config.json").is_file():
        raise ValueError(f"missing model config in {model}")
    worker = ["--model", str(model), "--ctx", str(args.context), "--chunk", str(args.chunk),
              "--conversation-cache-mib", str(args.cache_mib), "--conversation-cache-slots", str(args.cache_slots),
              "--conversation-cache-min-tokens", str(args.cache_min), "--min-free-mib", str(args.min_free_mib)]
    if args.draft:
        if not (args.draft / "config.json").is_file():
            raise ValueError(f"missing assistant config in {args.draft}")
        worker += ["--dflash-model", str(args.draft.resolve())]
    if args.vision:
        worker.append("--vision")
    if args.prompt_lookup:
        worker.append("--prompt-lookup")
    return {"arch": "muse_glimmer", "model_name": MODEL_ID, "tokenizer": str(model), "exe": str(exe),
            "backend": "hip", "gpu": 0, "parallel": 1, "args": worker,
            "env": {"STRATA_CONV_CACHE_GDSF": "0" if args.lru else "1"},
            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
            "muse_reasoning_effort": args.effort, "max_queue": 8, "queue_timeout": 300}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    cli.add_argument("--model", type=Path, required=True, help="directory with the official packed INT4 target")
    cli.add_argument("--draft", type=Path, help="optional official INT4-assistant directory for DFlash-2")
    cli.add_argument("--vision", action="store_true", help="enable the model's built-in still-image encoder")
    cli.add_argument("--prompt-lookup", action="store_true",
                     help="propose exact text continuations before DFlash-2 and verify every token")
    worker = cli.add_mutually_exclusive_group()
    worker.add_argument("--exe", type=Path, help="path to a custom worker")
    # DEFAULT_EXE already picks native. Older argparse versions can miss a
    # conflict with --exe if an explicit argument is identical to its default.
    worker.add_argument("--precision", choices=("native",), default=argparse.SUPPRESS,
                        help="native is the default, with eight-bit activations and INT4 weights")
    cli.add_argument("--context", type=int, default=131072)
    cli.add_argument("--chunk", type=int, default=2048)
    cli.add_argument("--cache-mib", type=int, default=4096)
    cli.add_argument("--cache-slots", type=int, default=4)
    cli.add_argument("--cache-min", type=int, default=256)
    cli.add_argument("--min-free-mib", type=int, default=16384)
    cli.add_argument("--lru", action="store_true", help="use oldest-first eviction instead of GDSF")
    cli.add_argument("--effort", choices=("low", "medium", "high", "xhigh"), default="xhigh",
                     help="server-wide Glimmer reasoning strength")
    cli.add_argument("--port", type=int, default=18261, help="loopback HTTP port")
    cli.add_argument("--plan", action="store_true", help="print the Strata profile without loading a model")
    args = cli.parse_args(argv)
    try:
        cfg = profile(args)
    except ValueError as exc:
        cli.error(str(exc))
    if args.plan:
        print(json.dumps(cfg, indent=2))
        return 0
    if os.environ.get("STRATA_API_KEY", "").strip().lower() in ("", "none"):
        cli.error("set STRATA_API_KEY before starting the local server")
    terminal = ROOT / "terminal"
    sys.path[:0] = [str(terminal), str(terminal / "tools")]
    from serve import server
    with tempfile.TemporaryDirectory(prefix="strata-glimmer-") as tmp:
        path = Path(tmp) / "profile.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return server.main(["--engine", "strata", "--config", str(path), "--offline",
                            "--host", "127.0.0.1", "--port", str(args.port)])


if __name__ == "__main__":
    raise SystemExit(main())
