# Skeptikal Techie Strata v0.2.33 R2 · Linux HIP on AMD Strix Halo

[Release and SHA256SUMS](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151-r2) · [Source and credits](https://github.com/LeoStehlik/Strata/tree/skeptikal-techie-v0.2.33-gfx1151-r2) · [R2 conversation tests](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/qwen4-conversation-cache-2026-12-18) · [v0.2.33 measurements](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-v0.2.33-2026-12-17) · [Earlier R2 kernel study](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/qwen4-exact-injection-2026-12-16)

**Upgrading from [v0.2.33](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151)?** Only Qwen4 needs a new download. Extract the R2 archive into a fresh directory. Reuse your weights and HIP libraries. Run the new launcher, Control and executable together. The R2 launcher gives Qwen4 a separate state directory. Keep your old installation for rollback. Flash-Next is byte-identical to the first v0.2.33 archive.

I maintain two executables for the same Linux machine. Each archive contains one tested `bin/strata`, its pinned subset of Strata Control, `BUILD.json` with source revision and flags, the `start.py` launcher, notices and checksums. The examples below assume Bash in the extracted archive. Start with one profile. On a shared-memory APU a second loaded model competes with the first for memory.

| Package suffix | `--geometry` | Model and draft | Engine revision |
| --- | --- | --- | --- |
| `qwen4-q8-bf16` | `q4_lite` | Qwen4-35B-A3B Q8_0, BF16 engram, native Q8 MTP depth 3, one pass | [9885c9718](https://github.com/LeoStehlik/Strata/tree/9885c971832080a3eb90472626c9a11f2acd1258) |
| `flash-next-t2` | `flash_next` | Qwen3.8 Flash-Next UD-Q4_K_XL, Fateev two-pass adapter, tuned DFlash2 Q4_0 selector | [b4bd0fcae](https://github.com/LeoStehlik/Strata/tree/b4bd0fcae4d0f794a1887889ebec1cac7da0a0e9) |

Both executables report `strata 0.1.83`. Both include [upstream v0.2.33](https://github.com/Niko1221/Strata/tree/4f07a6b1821ddb9f367ed113d68341d7761b1ceb). Qwen4 packages [Control at 278d932cd](https://github.com/LeoStehlik/Strata/tree/278d932cd1838c814566002f4a4049bbd91af5e0), including the updated settings register. Flash-Next keeps [its original Control revision](https://github.com/LeoStehlik/Strata/tree/0226ef00085f01da7c6fcedd4830aeced7681c6e). Check `--geometry` and the SHA-256 in `BUILD.json` to identify the binary. The packaging commit tracks distribution files separately. Bring your own weights and runtime.

## Agent turns

Both HTTP profiles have these changes enabled. The flags below belong to `start.py`. Inherited `STRATA_*` tuning variables are cleared before the selected profile is applied. Use `--check` to inspect the resolved settings.

| Change in this fork | What happens | How to compare |
| --- | --- | --- |
| [#9857](https://github.com/Niko1221/Strata/pull/9857) · `774444b88` | The server keeps the written form and order of tool arguments for up to 4,096 calls in memory. An unchanged call ID, function and arguments can then reproduce the original prefix. Changed calls, unknown IDs and calls lost on restart fall back to ordinary rendering. | `--no-tool-args-as-written` |
| [#10013](https://github.com/Niko1221/Strata/pull/10013) · `096d1db11` | On a premature stop inside thinking, a supported engine with budget left masks stop tokens for one step, then resumes ordinary generation. At most 16 such steps are attempted per answer. | `--no-thinking-recovery` |
| [#9998](https://github.com/Niko1221/Strata/pull/9998) · `caaf06007` | When the fallback closes thinking, an unmatched backtick can no longer make the parser treat the server’s own closing marker as quoted text. | The same switch disables the fallback retry. The parser fix remains in the code. |

Tool history is process-local. Clients need to return the original call ID. The normal cache limits, eviction and differences elsewhere in a prompt still matter. The two recovery options are `think_eos_ban` and `reasoning_close_retry`. The raw engine protocol bypasses the HTTP layer. [Read the measurements and limitations](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-v0.2.33-2026-12-17).

## Runtime

Tested on Ubuntu 26.04.1 x86-64, Radeon 8060S, Ryzen AI Max+ 395 (`gfx1151`), 128 GB unified memory. Check `getconf GNU_LIBC_VERSION` first. The supplied executables reference `GLIBC_2.43` and `GLIBCXX_3.4.32` and link to OpenSSL 3. If your system lacks those versions, [rebuild locally](#build-from-source). Keep the distro’s system libc intact. You need a working AMD GPU driver and access to the render and KFD devices.

1. Download one archive and `SHA256SUMS` from the release. In the download directory, run `sha256sum --check --ignore-missing SHA256SUMS` and confirm the filename you want says `OK`. Extract it and enter its folder.
2. Run the following in that folder. It checks every shipped file, sets up Python and extracts the upstream **library** package into a separate directory. The runtime archive also contains an older executable. The launcher always picks this release’s `bin/strata` by default.

```bash
set -e
sha256sum --check --quiet SHA256SUMS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt
curl -fL --retry 3 -o halo.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.25/strata-engine-0.1.73-linux-x86_64-hip-halo.tar.gz
echo '0f23bf7e320f691dd4f4ddeaebee827f9d7fa456da57318da94502a2ebb18454  halo.tar.gz' | sha256sum -c -
mkdir halo
tar -xzf halo.tar.gz -C halo
LD_LIBRARY_PATH="$PWD/halo" bin/strata --geometry
python start.py --help
```

Keep the ROCm libraries, rocBLAS data, hipBLASLt data and tuning files together. Tiercel runs Python 3.12. We also checked both launchers in a fresh Python 3.14 environment. Model weights, the adapter, drafter and ROCm runtime have their own licensing terms. The preparation examples below use the Hugging Face `hf` CLI when a download is required. Install it separately, or point the commands at existing files. Leave room for both inputs and conversion outputs. Set `D` to a fresh directory on SSD.

## Qwen4 Q8 with BF16

The [Tiercel measurements](QWEN4_TIERCEL_CACHE.md) cover the R2 executable, RAM cache, SSD restores, expert routing and MTP thresholds. The [original v0.2.33 archive](https://github.com/LeoStehlik/Strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151) predates these settings.

The input pair is [Unsloth Q8_0 shard 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/Q8_0) and the [BF16 per-layer embedding table](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/engram). This path needs the 38.23 GB first shard with the MTP layer. The separate 40.96 GB BF16 table supplies the PLE data usually read from shard 2. Allow about 120 GB for the originals, split trunk and packs. The PLE table stays memory mapped.

```bash
D="$HOME/models/st-qwen4"
mkdir -p "$D"
rev=3260a77d6f04ad2a5b227b1915b6a1d148140fad
src=Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
ple=engram/Qwen4-35B-A3B-engram-BF16.gguf_file
hf download unsloth/Qwen4-35B-A3B-GGUF "$src" "$ple" --revision "$rev" --local-dir "$D"
echo "6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04  $D/$src" | sha256sum -c -
echo "a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f  $D/$ple" | sha256sum -c -
python terminal/tools/qwen4_split_gguf.py --gguf "$D/$src" --out "$D/trunk40.gguf"
echo "ded1eb843f10d516c4f85a9be0784c48c1c0c1fef7cf02bdbc38196ab68270ef  $D/trunk40.gguf" | sha256sum -c -
python terminal/tools/iq_pack.py --gguf "$D/trunk40.gguf" --out "$D/pack" --compat-bf16
python terminal/tools/qwen4_mtp_rt.py --gguf "$D/$src" --out "$D/mtp" --experts native
cp terminal/data/draft_vocab.bin "$D/mtp/"
args=(--runtime "$PWD/halo" --pack "$D/pack" --native "$D/trunk40.gguf"
      --ple "$D/$ple" --mtp "$D/mtp")
python start.py --check "${args[@]}"
```

The converter splits the merged tensors, isolates 40 trunk layers and builds the MTP pack from the original shard. The compatibility pass rounded 303 smaller tensors on our input. `start.py` generates the tested STRP v1 round-robin expert ordering. All 10,240 experts fit on Tiercel. A smaller host might show different performance.

The package carries [#9012](https://github.com/Niko1221/Strata/pull/9012) and [#9013](https://github.com/Niko1221/Strata/pull/9013) by ppkrol. The selected profile sets `STRATA_HALO_Q4=1`, `STRATA_HALO_Q4_EXACT=0` and `STRATA_PF_FUSED=0`. It leaves `STRATA_Q8_PACKED` and `STRATA_Q8_INPLACE` unset. The starter clears inherited Strata switches, enables message-boundary caching and pins the gfx1151 hipBLASLt 100401 tuning file. It uses 4,096-token prefill chunks, INT8 KV, 8,192 MiB for the conversation cache and a 1,536 MiB reserve. `--spec 3` controls MTP lookahead. This model has no loop adapter.

The earlier fast profile can change greedy answers compared with the conservative preset. Repeats matched all 1,045 token IDs, but the first token changed on four of four open-ended prompts versus the patched reference. For a numerical reference run or if you need to score a change, see [the profile comparison](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-gfx1151-2026-12-16).

## Switching conversations

Qwen4 R2 keeps up to four conversations in RAM while one slot serves requests. The 8 GiB ceiling lets a 2,659 MiB snapshot fit alongside a returning conversation. Saving a new snapshot also has to leave 16 GiB free. A large conversation can still miss when memory is tight. The number of conversations that fit depends on their sizes.

| Launcher setting | Effect |
| --- | --- |
| Default | The expert router uses a fused wave32 path on supported gfx1151 hardware. The RAM cache is on. The engine has `--conversation-spill-mib 0` even if the weights live in a `packs/` directory. |
| `--conversation-cache-mib 2048` | Try the old RAM budget. Use `0` to disable parking. This setting does not change the 16 GiB admission floor. |
| `--no-fused-router` | Use the original expert router. The hardware guard also leaves unsupported paths on the existing implementation. |
| `--persist-conversations` | Allow unencrypted session files in the private Qwen4 state directory. A nonzero RAM cache is required. This is the only mode that enables SSD conversation storage in the R2 launcher. |

**To keep conversations across clean stops**, add the following to the Qwen4 arguments in the same shell before starting the API. Omit these two lines to stay RAM-only.

```bash
args+=(--persist-conversations)
python start.py --check "${args[@]}"
```

Look for `--conversation-spill-persist`, a 16,384 MiB disk limit, `--session-min-free-mib 65536`, `STRATA_SESSION_READ=async` and `STRATA_HALO_Q4_DEFER_IDLE_SAVE=1`. The engine can still write on eviction. It skips idle timer writes and attempts to save at a clean shutdown within eight seconds. Leave time for Control to stop the worker. On the first persistent launch, hashing the model can take a minute. Look for `idle saves deferred to shutdown` in the engine log to confirm the feature actually activated.

**Treat snapshots like conversation history.** They can contain recoverable tokens and model state. Use a private `--state-dir` for each deployment or trust domain. The scope derives from the user ID and the path. Separate API clients of the same process share that deployment. The `conversations/` subdirectory must be owner-only (0700). It is managed by the engine, which may prune incompatible images. Starting without the flag stops SSD reuse and leaves existing files on disk. Always retain the original messages. A forced stop, checksum failure, low free space or a different model, routing setting or state path can mean a cold read.

[Reproduce the two-thread comparison](QWEN4_TIERCEL_CACHE.md#reproducing-the-conversation-test). The Qwen4 archive includes the replay client and tests. The packaged router is on by default. In a raw source build it requires `STRATA_HALO_Q4_ROUTE_PLAN=1`.

## Check the Qwen4 kernel

The Qwen4 package retains the [Qwen4 HC injection kernel](https://github.com/LeoStehlik/Strata/blob/7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49/engine/src/prefill/halo_inject.inc) and enables it in `BUILD.json`. It computes four values per token in the same order as the reference reduction. The implementation is limited to the supported Halo path, tested BF16 shapes and rocBLAS `5.5.0.cd957402`. Unsupported cases continue through the existing library path.

The launcher clears inherited `STRATA_*` tuning variables. Use its Qwen4 flag to change the calculation. These options work with `--check`, `--stdio` and the HTTP server.

| Option | Profile value | Behaviour |
| --- | ---: | --- |
| `--hc-inject exact` (default) | `1` | Compare the first eligible call and each change of chunk length or stride against the library. Any mismatch disables this kernel for the worker and the library overwrites that result. |
| `--hc-inject library` | `0` | Run the previous library calculation. This isolates the change without replacing the executable. |
| `--hc-inject verify` | `2` | Compare every eligible projection. This synchronises with the host and costs time. Use it for diagnostics only. |

Run these commands from the Qwen4 archive with the arguments prepared above.

```bash
python start.py --check "${args[@]}"
python3 -c 'import json; print(json.load(open("BUILD.json"))["binary_sha256"], " bin/strata")' | sha256sum --check -
```

The default check should print `STRATA_HALO_Q4_INJECT_EXACT` with value `1`. The second command reads this archive’s binary digest from `BUILD.json` and should print `bin/strata: OK`. Verify the outer archive against the published `SHA256SUMS` first. For a live check, [start the API](#start-the-api) and send a fresh text prompt of several thousand tokens. In the server log under the state directory, look for `strata halo_inject_check` with `mode=1` and `differing_values=0/…`. A short chat follow-up can bypass batched prefill entirely. A successful `--check` confirms the requested settings. Only an eligible model call exercises the GPU guard.

Leave `STRATA_PF_FUSE_INJECT` unset. That [earlier fusion](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/qwen4-fused-injection-2026-12-16) changed some answers. The [v0.2.32 R2 comparison](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/qwen4-exact-injection-2026-12-16) measured 8.7–9.2% faster cold prefill at 4K, 16K and 64K. It checked 40,654,080 intermediate FP32 values in diagnostic mode and matched 3,925 generated token IDs in normal fast mode. This covers the tested inputs. It does not guarantee every possible completion.

## Flash-Next T2

**One correction from v0.2.32.** The previous download set `STRATA_GDN_CHUNKED=1`. Tiercel’s service cleared it. The launcher now leaves it unset in both places. That option changes the order of the recurrence calculation. Our [earlier measurements](https://github.com/LeoStehlik/qwen-strix-halo/blob/main/docs/STRATA-PERFORMANCE-2026-11-07.md) found no clear prompt speed gain on this machine.

Use the [four pinned GGUF shards](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66/UD-Q4_K_XL), [Fateev’s adapter and JSON](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/6dd1db3e9e66ae80e29cfc816f604cc0960e0cec) and the tuned DFlash2 selector. Existing installations can reuse those files and their `iq_pack` output. The GGUF shards total about 111 GB. Allow additional room for the pack and SSD cache.

```bash
D="$HOME/models/st-flash-next"
mkdir -p "$D"
hf download unsloth/Qwen3.8-Flash-Next-GGUF --include 'UD-Q4_K_XL/*.gguf' \
  --revision 38bb39ee97821de2c9009abb7e93950eec396e66 --local-dir "$D"
hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json \
  --revision 6dd1db3e9e66ae80e29cfc816f604cc0960e0cec --local-dir "$D/adapter"
src="$D/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
python terminal/tools/iq_pack.py --gguf "$src" --out "$D/pack" --compat-bf16
PYTHONPATH=terminal python - "$D" <<'PY'
import sys
from strata_control.drafting_fetch import ensure_tuned
pack = ensure_tuned(sys.argv[1], backend="hip")
if not pack:
    raise SystemExit("Tuned DFlash2 pack unavailable. See the pinned digest in the guide.")
print(pack)
PY
args=(--runtime "$PWD/halo" --pack "$D/pack" --native "$src"
      --adapter "$D/adapter/ckpt_final.safetensors"
      --draft "$D/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack")
python start.py --check "${args[@]}"
```

`ensure_tuned` uses Strata’s feed. If the feed changes, supply a local copy with SHA-256 `4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c`. The launcher checks both adapter files and the drafter against the recorded hashes. The shard hashes are in `UNSLOTH_SHARDS` in `terminal/setup.py`.

This profile repeats core layers 16–31, uses 16,384-token prefill chunks, INT8 KV, a 700 MiB reserve, a separate spill directory and DFlash2 with an eight-token window. The packaged draft vocabulary replaces the copy in the original MTP directory. DFlash2 runs alone. The released profile is text-only. Tiercel’s optional image sidecar is separate. Control can size the RAM conversation cache at startup from available memory. Learn about the [eight upstream changes and verification](https://github.com/LeoStehlik/Strata/blob/skeptikal-techie-v0.2.33-gfx1151-r2/docs/TIERCEL_FLASH_NEXT.md).

## Start the API

Run one of the model recipes above in the same shell first. `--check` resolves Control’s arguments and checks the binary, model layout, selected files and runtime. It does not allocate the model or measure free GPU memory. The API listens on `127.0.0.1:8083` by default. Change the port with `--port`. Generate your own secret and keep it outside the checkout.

```bash
umask 077
mkdir -p "$HOME/.config/skeptikal-strata"
keyfile="$HOME/.config/skeptikal-strata/api-key"
if [ ! -e "$keyfile" ]; then openssl rand -hex 32 > "$keyfile"; fi
STRATA_API_KEY="$(cat "$keyfile")" python start.py "${args[@]}"
```

In a second terminal, check the selected model by ID. The API IDs are `qwen4-35b-a3b-q8_0` and `qwen3.8-flash-next-unsloth-ud-q4_k_xl`.

```bash
python3 - <<'PY'
import json
from pathlib import Path
from urllib.request import Request, urlopen
key = (Path.home() / ".config/skeptikal-strata/api-key").read_text().strip()
headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
base = "http://127.0.0.1:8083/v1/"
models = json.load(urlopen(Request(base + "models", headers=headers), timeout=30))
model = models["data"][0]["id"]
print(model)
data = dict(model=model, messages=[dict(role="user", content="Return only 317 + 824 as an integer.")],
            temperature=0, max_tokens=128)
request = Request(base + "chat/completions", data=json.dumps(data).encode(), headers=headers)
result = json.load(urlopen(request, timeout=180))
print(result["choices"][0]["message"]["content"])
PY
```

Expect 1,141. Stop the foreground server with Ctrl+C before changing builds. Control stores a local profile containing the API key with mode 0600, logs and any spill data under `~/.local/state/skeptikal-strata/v0.2.33-r2/qwen4-q8-bf16/` for Qwen4 or `~/.local/state/skeptikal-strata/v0.2.33/flash-next-t2/` for Flash-Next. Keep this directory private. To change it use `--state-dir DIR`. The launcher appends the build name. When changing weight sets, start with a fresh state root. To roll back, start the prior archive and its matching configuration. Leave the old state intact until you have verified the new one.

`--stdio` bypasses HTTP and uses the local line protocol with the same resolved argument list printed by `--check`. Never expose the line protocol as a network listener.

## Build from source

Use a normal Git clone with the full history of the tag. The helper extracts the requested revision into a new directory and invokes the corresponding HIP build. The release tag also contains the launcher and both JSON profiles. You need a gfx1151-capable ROCm SDK (tested with 7.14.1), GCC with C++20, CMake, Ninja, Python 3, OpenSSL and liburing development headers and libraries. Set `ROCM_PATH` to the SDK root. Flash-Next also runs its focused HIP tests, so build it on an idle GPU.

```bash
git clone --branch skeptikal-techie-v0.2.33-gfx1151-r2 https://github.com/LeoStehlik/Strata.git strata-halo
cd strata-halo
export ROCM_PATH=/opt/rocm
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib"
tools/tiercel/build-pinned.sh qwen4-q8-bf16 build-qwen4
# Or choose the two-pass engine
tools/tiercel/build-pinned.sh flash-next-t2 build-flash
```

For Qwen4, confirm `build-qwen4/engine-source.txt` contains `9885c971832080a3eb90472626c9a11f2acd1258`. You can run the numerical test on an idle gfx1151 host with the same ROCm runtime and tuning data used by the server.

```bash
# Set RUNTIME to the absolute path of the extracted halo directory.
export STRATA_HIPBLASLT_TUNING="$RUNTIME/tuning/gfx1151-hipblaslt-100401.txt"
cmake --build build-qwen4/out --target hip_halo_inject_parity -j 4
LD_LIBRARY_PATH="$RUNTIME:$LD_LIBRARY_PATH" ctest --test-dir build-qwen4/out -V -R '^hip_halo_inject_parity$'
```

Check for 114 passing trials. A skipped case cannot qualify a runtime. See the [reproduction guide](https://github.com/LeoStehlik/qwen-strix-halo/blob/main/experiments/qwen4-exact-injection-2026-12-16/REPRODUCE.md) for the adjacent tests and full model replay.

Each result is `<build-dir>/out/strata`. You can point the corresponding extracted archive’s `start.py` at your own binary with `--exe /absolute/path/to/strata`. That explicit override skips the released executable digest check and still checks the version and geometry. If your liburing installation lives outside the system paths, append `-DSTRATA_URING_INCLUDE=/path/to/include -DSTRATA_URING_LIBRARY=/path/to/liburing.a`. Build paths, toolchains and linked dependencies can change the resulting digest. The release packaging helper `tools/tiercel/package.sh` accepts only the two recorded binary hashes.

## What to watch on an APU

The engine warns about combining adaptive tiering with I/O prefetch under memory pressure. The warning cites resets observed on a Radeon 780M. It also appears at startup on our 8060S. We saw a 188 ms driver pause during a cold 143K request and no reset during that run. Watch the kernel log, available memory and swap writes on sustained traffic. The short benchmarks cannot establish long-term memory behaviour.

## Verification scope

- [Conversation tests and raw data](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/qwen4-conversation-cache-2026-12-18) include two matched 180K returns per RAM budget, two clean service restarts, invalidation and corruption tests. The near-instant returns apply to matching prefixes after the engine is ready.
- On gfx1151, eleven selected HIP tests passed with the router disabled and enabled. In the 31 matched requests all 6,099 generated token IDs agreed. The depth comparison at MTP 3 and threshold 0.5 matched 4,644 IDs including warm-ups.
- The previous v0.2.33 checks below cover the retained kernel, HTTP implementation and unchanged Flash-Next build.

- The Qwen4 GPU test compared 403,584 FP32 results across 114 trials with zero differences on the tested runtime. Both adjacent GPU tests passed.
- All 24 focused Flash-Next tests passed. The two-pass and three-pass adapter probes matched the saved reference. The package uses two passes.
- All four groups of HTTP tests passed with 2,892 tests passing and 27 skipped. This includes rendering the same streamed tool history with both model templates.
- [Full measurements and caveats](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-v0.2.33-2026-12-17) · [v0.2.32 R2 evidence](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/qwen4-exact-injection-2026-12-16)
