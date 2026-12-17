#!/usr/bin/env python3
"""Start a Skeptikal Techie Strata archive, or check its resolved engine command offline."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def require(path, digest=None, size=None):
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing or empty file: {path}")
    if size and path.stat().st_size != size:
        raise SystemExit(f"Expected {size} bytes in {path}")
    if digest:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise SystemExit(f"SHA-256 mismatch: {path}")
    return path


def ranks():
    """Deterministic STRP v1 ordering, round-robin across all 40 layers."""
    header = struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240)
    order = b"".join(struct.pack("<HH", layer, expert)
                     for expert in range(256) for layer in range(40))
    inverse = b"".join(struct.pack("<I", 40 * expert + layer)
                       for layer in range(40) for expert in range(256))
    return header + order + inverse


def write_private(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def resolve(cfg, paths):
    if isinstance(cfg, dict):
        return {key: resolve(value, paths) for key, value in cfg.items()}
    if isinstance(cfg, list):
        return [resolve(item, paths) for item in cfg]
    if isinstance(cfg, str):
        return cfg.format_map(paths)
    return cfg


def flag(args, name):
    return args[args.index(name) + 1] if name in args else None


def cli(meta):
    flash = meta["geometry"] == "flash_next"
    p = argparse.ArgumentParser(description=meta["build"] + " • one slot, text, 127.0.0.1")
    p.add_argument("--runtime", type=Path, required=True, help="directory with the Halo ROCm libraries")
    p.add_argument("--pack", type=Path, required=True, help="iq_pack output directory")
    p.add_argument("--native", type=Path, required=True, help="Flash-Next shard 1" if flash else "split 40-layer GGUF")
    if flash:
        p.add_argument("--draft", type=Path, required=True, help="Strata tuned DFlash2 .pack")
        p.add_argument("--adapter", type=Path, required=True, help="ckpt_final.safetensors beside ckpt_final.json")
    else:
        p.add_argument("--ple", type=Path, required=True, help="separate BF16 engram GGUF")
        p.add_argument("--mtp", type=Path, required=True, help="native Qwen4 MTP directory")
        p.add_argument("--hc-inject", choices=("exact", "library", "verify"),
                       help="Qwen4 HC projection: guarded fast path (default), library, or compare every eligible call")
    p.add_argument("--no-tool-args-as-written", action="store_true",
                   help="HTTP: render tool calls with the original library serialization")
    p.add_argument("--no-thinking-recovery", action="store_true",
                   help="HTTP: disable the one-token recovery and fallback close after early stops")
    p.add_argument("--port", type=int, default=8083)
    p.add_argument("--state-dir", type=Path, default=Path.home() / ".local/state/skeptikal-strata" / meta["upstream"])
    p.add_argument("--exe", type=Path, help="explicit local rebuild instead of the release binary")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="resolve and verify the command without loading weights or serving")
    mode.add_argument("--stdio", action="store_true", help="use engine protocol for local benchmarks, no HTTP")
    a = p.parse_args()
    if not 1 <= a.port <= 65535:
        p.error("port must be in 1..65535")
    return a


def agent_settings(cfg, a):
    """Apply HTTP overrides before importing the frontend, which reads its environment once."""
    if a.no_tool_args_as_written:
        cfg["env"]["STRATA_TOOL_ARGS_AS_WRITTEN"] = "0"
    if a.no_thinking_recovery:
        cfg["think_eos_ban"] = cfg["reasoning_close_retry"] = False


def main():
    os.umask(0o077)
    meta = json.loads((ROOT / "BUILD.json").read_text())
    a = cli(meta)
    flash = meta["geometry"] == "flash_next"
    state = a.state_dir.expanduser().resolve() / meta["build"]
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    if state.is_symlink() or state.stat().st_uid != os.getuid() or state.stat().st_mode & 0o077:
        raise SystemExit(f"Choose an owner-only state directory (0700): {state}")
    key = os.environ.pop("STRATA_API_KEY", "").strip()
    if not (a.check or a.stdio or key):
        raise SystemExit("Set STRATA_API_KEY for the local HTTP server.")
    control = ROOT / "terminal"
    require(control / "strata.py")
    paths = {k: v.expanduser().resolve() for k, v in vars(a).items() if isinstance(v, Path)}
    paths.update(state=state, control=control)
    exe = require(paths["exe"] if a.exe else ROOT / "bin/strata", None if a.exe else meta["binary_sha256"])
    runtime = paths["runtime"]
    for lib in ("libamdhip64.so.7", "libhipblas.so.3", "libhipblaslt.so.1", "librocblas.so.5"):
        require(runtime / lib)
    for name in ("dense.bin", "index.txt", "native_experts.txt"):
        require(paths["pack"] / name)
    if not (paths["pack"] / "tokenizer").is_dir():
        raise SystemExit("Missing pack/tokenizer")
    require(paths["native"])
    if flash:
        if not paths["native"].name.endswith("00001-of-00004.gguf"):
            raise SystemExit("Pass the first of four Flash-Next UD-Q4_K_XL shards.")
        for i in range(2, 5):
            require(paths["native"].with_name(paths["native"].name.replace("00001-of-", f"{i:05d}-of-")))
        require(paths["adapter"], "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602")
        require(paths["adapter"].with_suffix(".json"), "18abd13b055cfa771783d9141380b9f27cd800b1da2613f620a1fd86eacaf8b7")
        require(paths["draft"], "4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c")
        require(control / "data/expert-profile.bin")
        require(control / "data/draft_vocab.bin")
        paths["mtp"] = control / "data"  # DFlash2 uses the vocabulary only.
    else:
        require(paths["ple"], size=40960917696)
        require(paths["native"], size=37317581696)
        for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt", "draft_vocab.bin"):
            require(paths["mtp"] / name)
        require(runtime / "tuning/gfx1151-hipblaslt-100401.txt",
                "7e9e4e81b2306cab0906936e1e836fdf7f2f4e0805d17ab7596ea398a0946ac9")
        write_private(state / "expert-profile.bin", ranks())
    cfg = resolve(meta["launch"], paths)
    agent_settings(cfg, a)
    if not flash and a.hc_inject:
        cfg["env"]["STRATA_HALO_Q4_INJECT_EXACT"] = {"library": "0", "exact": "1", "verify": "2"}[a.hc_inject]
    cfg.update(exe=str(exe), args_written=cfg["args"].copy(), host="127.0.0.1", port=a.port,
               cwd=str(control), lib_dirs=[str(runtime)], tokenizer=str(paths["pack"] / "tokenizer"),
               log=str(state / "strata.log"))
    # Keep one build's fast-kernel and packing switches out of the other build.
    for name in list(os.environ):
        if name.startswith("STRATA_"):
            del os.environ[name]
    os.environ.update(cfg["env"])
    os.environ.update(STRATA_INSTALL_DIR=str(state), STRATA_NO_HANDOVER="1",
                      LD_LIBRARY_PATH=str(runtime) + (":" + os.environ["LD_LIBRARY_PATH"] if os.getenv("LD_LIBRARY_PATH") else ""))
    for option, expected in (("--geometry", meta["geometry"]), ("--version", meta["engine_version"])):
        probe = subprocess.run([exe, option], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if probe.returncode or expected not in probe.stdout.split():
            raise SystemExit(f"Expected {expected} for {option}. Check runtime, glibc and build.\n{probe.stdout}")
    # A local rebuild can report the same version and geometry yet lack the kernel.
    if not flash and a.exe and cfg["env"].get("STRATA_HALO_Q4_INJECT_EXACT", "0") != "0":
        with exe.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as binary:
            if binary.find(b"STRATA_HALO_Q4_INJECT_EXACT") == -1:
                raise SystemExit("This --exe lacks exact HC injection. Use the packaged engine or --hc-inject library.")
    sys.path.insert(0, str(control))
    from serve import server
    args = server.engine_args(cfg, str(exe), announce=False)
    pins = {"--kv": "int8", "--spec": "8" if flash else "3", "--prefill": "16384" if flash else "4096"}
    if flash:
        pins.update({"--draft": "dflash2", "--loop-passes": "2", "--draft-conf": "0.35",
                     "--draft-model": str(paths["draft"])})
    else:
        pins.update({"--mtp": str(paths["mtp"]), "--ple-gguf": str(paths["ple"]), "--loop-passes": None})
    for name, value in pins.items():
        if flag(args, name) != value:
            raise SystemExit(f"Control resolved {name} to {flag(args, name)}, expected {value}. Check model files and hardware.")
    if a.check:
        print("Checked", meta["build"], meta["engine_source"], file=sys.stderr)
        print("HTTP settings", json.dumps({k: cfg[k] for k in ("think_eos_ban", "reasoning_close_retry")}),
              file=sys.stderr)
        print(shlex.join([str(exe), "--serve", *args]))
        print(json.dumps(cfg["env"], sort_keys=True))
        return
    if a.stdio:
        os.execv(exe, [str(exe), "--serve", *args])
    cfg["api_key"] = key
    path = state / "profile.json"
    write_private(path, (json.dumps(cfg, indent=2) + "\n").encode())
    os.execv(sys.executable, [sys.executable, str(control / "strata.py"), "serve", "--profile", str(path)])


if __name__ == "__main__":
    main()
