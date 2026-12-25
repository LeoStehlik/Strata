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


def worker_paths(root):
    """Prefer native even in legacy archives where the unsuffixed executable is mixed."""
    manifest = root / "BUILD.json"
    main = root / "bin" / WORKER
    legacy = main.with_name(WORKER + "-native")
    if manifest.is_file():
        build = json.loads(manifest.read_text(encoding="utf-8"))
        if build.get("prefill") in ("gfx1151-r3-mixed", "gfx1151-r4-mixed", "gfx1151-r5-mixed", "custom-mixed"):
            return legacy, legacy, main
    elif legacy.is_file():
        return legacy, legacy, main
    elif not main.is_file():
        main = root / "build-glimmer" / WORKER
    return main, main, main.with_name(WORKER + "-a4-lab")


DEFAULT_EXE, NATIVE_EXE, MIXED_EXE = worker_paths(ROOT)


def mixed_worker(exe):
    return exe.resolve() == MIXED_EXE.resolve() or exe.name == WORKER + "-a4-lab"


def profile(args):
    for name, lo, hi in (("context", 256, 262144), ("chunk", 32, 2048), ("cache_mib", 0, 65536),
                         ("cache_slots", 0, 64), ("cache_min", 0, 262144), ("min_free_mib", 0, 131072),
                         ("port", 1, 65535)):
        if not lo <= getattr(args, name) <= hi:
            raise ValueError(f"--{name.replace('_', '-')} must be in {lo}..{hi}")
    model = args.model.resolve()
    exe = (args.exe or {"native": NATIVE_EXE, "mixed": MIXED_EXE, None: DEFAULT_EXE}[args.precision]).resolve()
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f"missing executable {exe}")
    if mixed_worker(exe) and (args.vision or args.chunk != 2048 or args.context < 2048):
        raise ValueError("Mixed prefill requires text, --chunk 2048 and --context >= 2048. "
                         "For images or other chunk sizes select --precision native.")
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
    worker.add_argument("--precision", choices=("native", "mixed"),
                        help="prompt activations (native by default, mixed requires a separate laboratory worker)")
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
