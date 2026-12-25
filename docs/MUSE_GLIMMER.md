# Muse Glimmer 1.5 on Skeptikal Strata

**Experimental Linux x86-64 build for the Radeon 8060S (gfx1151).** Two HIP workers for Meta’s Muse Glimmer 1.5 30B INT4, tested on a Ryzen AI Max+ 395 with 128 GB of unified memory. Both use the same weights. The Qwen releases are separate.

[Download R5.1](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1) · [Maintenance notes](STRIX_MAINTENANCE.md) · [Previous R3](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3) · [GPU experiments](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3/docs/bench-results/2026-12-20-glimmer-split-gfx1151/wave) · [Changed answers](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3/docs/bench-results/2026-12-20-glimmer-split-gfx1151/precision) · [Blind OpenCode review](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3/docs/bench-results/2026-12-20-glimmer-split-gfx1151/review) · [Previous R2 download](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r2)

## Native precision and the R5.1 preview

**Use native for every request.** This checkout defaults to the R5 native worker, with eight-bit prompt activations and INT4 model weights. Packages built here contain just that worker. The [R5 measurements](bench-results/2026-12-22-glimmer-r5-gfx1151/README.md) show the cost on one source prompt at 65,536 tokens. Native took 100.622 seconds and mixed took 74.321 seconds. Each figure averages two uncached reads.

**For the published R5.1 archive**, add `--precision native` to the launcher. Its original default is mixed. Check the path with `--plan` before serving. Regenerate any saved JSON profile that still points to the mixed executable.

R5 gives both workers a faster way to read packed global keys and values. For eligible long reads the GPU expands each tile once for a batch of queries. It borrows the existing attention workspace. Small batches, wrapped caches and undersized workspaces keep the prior path. The mixed worker also packs activations with fewer operations. The two switches are independent.

### R5.1 server changes

R5.1 keeps the December 22 R5 workers, sampler, draft policy and launch defaults. It includes the shared queue, worker command and streaming fixes. The Glimmer server also handles the following cases.

* A tool parameter declared as text or null keeps strings such as `123` and `true` as text. A literal `null` still yields null when the schema allows it.
* Tool values such as `NaN`, `Infinity` and `1e999` keep their spelling as text, including inside arrays and objects. Ordinary numbers retain their types.
* Messages and tool results preserve literal source fragments such as `<image>`, `<video>` and `a <| b`. Actual control words in text remain escaped, even when split across adjacent text parts. Real media retains its markers. This can change the input tokens for affected files.
* The drafting field in `/metrics` reports whether the Glimmer worker loaded DFlash-2. Per-request counters show whether a particular turn used it.

To check the renderer offline with the pinned tokenizer, run `python3 tools/tiercel/glimmer_text_check.py --model "$WEIGHTS/INT4"` from the project or package root. The check reads the tokenizer and template without loading the model. The [R5 numerical comparisons](bench-results/2026-12-22-glimmer-r5-gfx1151/README.md#how-we-checked-the-maths) still apply to the unchanged workers. Mixed and native precision can give different answers.

### Which parts use four bits?

The mixed worker uses real AMD INT4 matrix instructions on eligible projection tiles. It gives 32 of every 256 input channels a second nibble. A calibration pass selects those channels. Native here means W4A8, with four-bit weights and eight-bit activations. It handles the end of the prompt and generation. Global attention **stores** four-bit keys and values. Its matrix operations use FP16 inputs and FP32 accumulators in both workers. The R5 switches leave these choices alone.

### Inherited from R4

This checkout carries the [Gufo 0.1.1 model code](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/e88cc56961804482520df82a85ec7bebe83a6dea) and Skeptikal’s HIP kernels for gfx1151. See [R4 measurements, controls and reproducible commands](bench-results/2026-12-21-glimmer-r4-gfx1151/README.md). You can identify a worker with `--version`. The full R4 and R5 model revision is `e88cc56961804482520df82a85ec7bebe83a6dea`.

The candidate keeps global keys and values packed in the same four-bit representation already used by the model. The sliding and assistant windows use FP16. Native and mixed refer to **activation precision**. Both workers get the packed cache and numerical fixes. There is no model conversion or migration of old session files.

## Choose a worker

| Launcher option | Prompt processing | Use it for |
| --- | --- | --- |
| `--precision native` | Eight-bit activations with optimised attention and final layers | Default in this checkout. Use for text, tools and images. Images also require `--vision`. |
| `--precision mixed` | Four-bit activations with selected channels kept at eight bits early in long prompts | Historical experiments only. The original R3 to R5.1 dual-worker archives defaulted to this mode. |

The R3 mixed worker read **65,536 fresh source tokens in 77.60 seconds**, down from 108.88 on R2, two reads each. The 8,192-token source prompt reached 974 tok/s on one first request and averaged 1,013 tok/s on three uncached repeats after warm-up. These times exclude model loading and answer generation. During one measured load the mixed worker spent 862 ms on calibration. Its correction tables took 1,496 MiB.

**The answer can change.** Both workers use native arithmetic at the end of the prompt and during generation, but the model still sees the earlier state. In a short greedy check, three of 24 output sequences differed. One answer improved, one regressed and the third stayed wrong. Both workers answered those two questions correctly in separate xhigh runs. The native worker matched all 4,839 generated token IDs in 65 comparisons with R2. [Test design and limits](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3/docs/bench-results/2026-12-20-glimmer-split-gfx1151/precision/METHODS.md).

## Install the Linux binary

The archive contains both HIP workers, Strata server, launcher, benchmark data, checksums and third-party notices. The model weights and ROCm runtime are separate downloads. If you have extracted the archive, start at step 2.

1. In a new directory, fetch and verify the archive. The last line checks both binaries against `BUILD.json` and the recorded measurements, then recalculates the prefill and decode rates. This check needs Python only.

```bash
set -eo pipefail
release=https://github.com/LeoStehlik/skeptikal-strata/releases/download/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1
pkg=skeptikal-strata-v0.2.34-gfx1151-glimmer-1.5-int4-r5.1
curl -fLO "$release/$pkg.tar.gz"
curl -fLO "$release/SHA256SUMS"
grep -F "  $pkg.tar.gz" SHA256SUMS | sha256sum --check -
tar -xzf "$pkg.tar.gz"
cd "$pkg"
sha256sum --check --quiet SHA256SUMS
python3 -ISB tools/tiercel/glimmer_report.py --package
```

2. Use a ROCm 7 installation with `libamdhip64.so.7` and permission to access `/dev/kfd` and the render node. The executable references glibc through `GLIBC_2.38`, `GLIBCXX_3.4.32` and OpenSSL 3. Your ROCm libraries can add their own requirements. The system tested was Ubuntu 26.04.1 with ROCm 7.14.1. Set `ROCM_PATH` to your installation.

```bash
export ROCM_PATH=/opt/rocm
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bin/strata-muse-glimmer --version
bin/strata-muse-glimmer-native --version
python3.12 -m venv .venv-glimmer
source .venv-glimmer/bin/activate
python -m pip install -r terminal/requirements.txt
```

3. Continue at [Get the weights](#get-the-weights), then [Run locally](#run-locally). Plan for **17.8 GB** of weights with the assistant. The basic profile is text-only. Run one large model at a time on a shared-memory machine. A cold start after a model switch also drops any saved conversation prefixes.

## What runs where

```text
OpenCode or another local client
    → Strata HTTP server
    → Muse Glimmer tokenizer, chat template and tool parser
    → strata-muse-glimmer or strata-muse-glimmer-native
    → gfx1151 HIP kernels, with optional DFlash-2 and native-only vision
```

Strata owns the API, authentication, queue, request cancellation, sampling, target verification, prompt cache and usage numbers. The worker loads Meta’s packed safetensors directly. No model conversion or external inference server is needed.

The model implementation and original GPU kernels come from [Francesco Moca’s MIT-licensed Glimmer extension for Gufo](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/e88cc56961804482520df82a85ec7bebe83a6dea). The [R3 pin](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf) predates the packed global cache. We apply the gfx1151 prefill patch to the extracted source and compile the model, draft policy, vision encoder and HIP sources into a native Strata worker. The small headers under `engine/src/muse_glimmer/compat` supply the input types those files expect. The worker implements its own checkpoint reader and sampler. The build downloads pinned source archives and checks each digest. The archive includes the extension, Inkling, split-activation and nlohmann/json license notices. The [GPU study](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3/docs/bench-results/2026-12-20-glimmer-split-gfx1151) describes our changes and credits Alex Fateev’s CUDA work as inspiration for the HIP scheduling experiments.

## Build from source

Use a Linux x86-64 machine with Radeon 8060S, a working ROCm 7 development environment, CMake 3.24 or newer, Ninja, a C++20 compiler, OpenSSL development headers, OpenMP, GNU patch, curl and Python 3.12. We use ROCm 7.14.1 on Tiercel. The source build takes the HIP compiler from `ROCM_PATH`. The GPU tests need access to the render node and `/dev/kfd`.

From the root of this checkout, use the commands below to build the native worker included in R5.1. The source benchmarks use an earlier commit for their input text and require a checkout with that history. To reproduce the earlier R3 binaries, use a separate checkout at the `skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3` tag and follow its own instructions.

```bash
export ROCM_PATH=/opt/rocm
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3.12 -m venv .venv-glimmer
source .venv-glimmer/bin/activate
python -m pip install -r terminal/requirements.txt
bash tools/tiercel/build-glimmer.sh \
  -DSTRATA_MUSE_GFX1151_TAIL=ON -DSTRATA_MUSE_GFX1151_WAVE=ON \
  -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_LONG_SEGMENTS=OFF \
  -DSTRATA_MUSE_A4_LAB=OFF -DSTRATA_MUSE_GFX1151_STAGE=ON \
  -DSTRATA_MUSE_GFX1151_SPLIT=OFF
```

The native executable is `build-glimmer/strata-muse-glimmer` in a checkout and `bin/strata-muse-glimmer` in a new package. The old dual-worker archives put native at `bin/strata-muse-glimmer-native`. Their unsuffixed executable prints `experimental-a4` in `--version` and runs mixed. To reproduce the original dual-worker package, use the [R5.1 tag](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1) and its instructions.

The build option `STRATA_MUSE_GLIMMER=ON` selects this worker alone. Normal builds retain the Qwen paths. A connected first build fetches the source dependencies. To build offline, prepopulate a directory with `muse-e88cc56961804482520df82a85ec7bebe83a6dea.tar.gz` (R3 used `muse.tar.gz`), `json.hpp` and `json.LICENSE` matching the hashes in `engine/src/muse_glimmer/CMakeLists.txt` and pass `-DSTRATA_MUSE_SOURCES=/absolute/path` to the build helper. A skipped GPU test is not a hardware pass.

To reproduce R4 native, change `-DSTRATA_MUSE_GFX1151_STAGE` to `OFF`. Use a second build directory if you intend to run both. STAGE requires WAVE and SPLIT requires A4_LAB. Both default to off. The plain helper builds the native worker with the updated extension and prefill patch. It keeps global attention reductions in groups of 256 keys. For a separate experiment, `-DSTRATA_MUSE_LONG_SEGMENTS=ON` selects groups of 1,024 beyond 8,192 keys. It changed a greedy answer in our long test. The release packaging helper rejects that option.

To compare the unpatched extension, including its own segment policy, build a second worker in a new directory. You can also switch the option in one build directory. CMake refreshes the extracted source timestamps to prevent stale object reuse.

~~~bash
BUILD_DIR="$PWD/build-glimmer-control" bash tools/tiercel/build-glimmer.sh -DSTRATA_MUSE_GFX1151_PREFILL=OFF
~~~

To repeat the 8,137-token cold test, stop other model processes, set `WEIGHTS` as below, then run `python tools/tiercel/glimmer_prefill_check.py --model "$WEIGHTS/INT4" --draft "$WEIGHTS/INT4-assistant" --case cold --out cold.json`. For source prompts, use a checkout with the recorded source commit. The [R2 report](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r2/docs/bench-results/2026-12-20-glimmer-prefill-gfx1151) gives the full sequence.

## Get the weights

Run these commands from the extracted archive or the fork root. The helper verifies sizes and SHA-256 digests, resumes partial downloads and refuses to replace a different existing file. Without `--download` it only verifies local files. For the target alone, omit `--draft` from the downloader and `--dflash-model "$WEIGHTS/INT4-assistant"` from the inspection command.

| Directory | Source | Exact bytes including metadata |
| --- | --- | ---: |
| `INT4` | [Meta Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) | 16,048,784,343 |
| `INT4-assistant` | [Matching DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928) | 1,750,463,591 |

```bash
export WEIGHTS="$HOME/models/muse-glimmer-1.5"
python tools/tiercel/glimmer_weights.py "$WEIGHTS" --draft --download
worker=bin/strata-muse-glimmer
if [ ! -x "$worker" ]; then worker=build-glimmer/strata-muse-glimmer; fi
"$worker" --inspect --model "$WEIGHTS/INT4" \
  --dflash-model "$WEIGHTS/INT4-assistant"
```

The worker checks the model geometry, index, shapes, payload ranges and draft metadata. The frontend checks the tokenizer and template digests before rendering. Inspecting the headers does not replace verifying every file with the download helper.

## Run locally

The launcher uses `127.0.0.1:18261`, requires `STRATA_API_KEY` and runs the HTTP server in offline mode. It leaves all saved serving profiles alone. Use a fresh shell. This example keeps the key in a private local file so a second terminal can use it. If you already manage the key, export it in both shells and skip the file creation.

```bash
umask 077
keydir="${XDG_RUNTIME_DIR:-$HOME/.local/state}/strata-glimmer"
mkdir -p "$keydir"
if [ ! -s "$keydir/api.key" ]; then
  python -c 'import secrets; print(secrets.token_hex(32))' > "$keydir/api.key"
fi
export STRATA_API_KEY="$(cat "$keydir/api.key")"
python tools/tiercel/glimmer.py --model "$WEIGHTS/INT4" \
  --draft "$WEIGHTS/INT4-assistant" --precision native
```

On R4 and R5, `--prompt-lookup` opts into speculation from exact token sequences in the current request. The target model verifies each proposal. A match needs 24 tokens when sampling or using the assistant, or 12 for greedy decoding without the assistant. The worker skips lookup for image inputs, constrained headers and requests with `dflash2=0`. Its `DONE` record reports `lookup_offered` and `lookup_accepted` separately from total draft counts. Leave the switch off for the default behaviour. Files shown with line numbers can have few long exact matches.

Set the client base URL to `http://127.0.0.1:18261/v1` and choose `muse-glimmer-1.5-30b-int4`. Use the same key as a bearer token. The launcher stays in the foreground. Stop it with Ctrl+C. Omit `--draft` and its path for the target alone. Add `--precision native --vision` to enable still images sent as data URLs. This profile serves a single trusted user or team. Keep it on loopback. All clients share the worker and RAM cache.

After the server reports ready, open a second terminal in the same folder. The first request should list `muse-glimmer-1.5-30b-int4`. The second streams an answer. The server may emit reasoning before visible text.

```bash
source .venv-glimmer/bin/activate
keydir="${XDG_RUNTIME_DIR:-$HOME/.local/state}/strata-glimmer"
export STRATA_API_KEY="$(cat "$keydir/api.key")"
glimmer_curl() {
  printf 'Authorization: Bearer %s\n' "$STRATA_API_KEY" | curl -fsS -H @- "$@"
}
glimmer_curl http://127.0.0.1:18261/v1/models
glimmer_curl -N -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-30b-int4","messages":[{"role":"user","content":"What is 19 times 7? Reply with the number."}],"max_tokens":1024,"stream":true}' \
  http://127.0.0.1:18261/v1/chat/completions
```

If a call times out before a visible answer, check prompt length, queue time and reasoning tokens separately. Restoring a saved prompt removes the cost of reading that prefix. The model still has to generate its next answer.

For the regular Strata terminal, save a profile with `--plan`. This writes no key into the JSON.

```bash
python tools/tiercel/glimmer.py --model "$WEIGHTS/INT4" \
  --draft "$WEIGHTS/INT4-assistant" --precision native --plan > glimmer.local.json
python terminal/strata.py serve --profile glimmer.local.json \
  --host 127.0.0.1 --port 18261 --offline --plan
```

Remove the last `--plan` to serve with the normal CLI. Stop the other worker first. Do not start a second copy for the checks below.

| Setting | Default | Behaviour |
| --- | ---: | --- |
| Context | 131,072 | Mixed requires at least 2,048 tokens. For native, `--context` accepts 256 to 262,144. The checkpoint advertises a longer window. This profile deliberately caps allocation. |
| Prefill | 2,048 | Mixed requires 2,048. For native, `--chunk` accepts 32 to 2,048 tokens. |
| Reasoning | xhigh | `--effort` selects low, medium, high or xhigh for the whole server. Generic per-request thinking switches cannot silently reduce it. |
| Sampling | 1.0 / 0.95 / 64 | Meta’s temperature, top-p and top-k. Temperature zero selects greedy decoding. |
| Parked prompts | 4 / 4,096 MiB | `--cache-slots` and `--cache-mib` bound snapshots. GDSF is on. `--lru` selects oldest-first eviction. |
| Admission | 256 tokens | `--cache-min`. The current live state can still extend without a parked snapshot. |
| RAM reserve | 16,384 MiB | The worker checks available host memory at load and before parking. The guard can skip a save. Other processes can still consume memory later. |
| Parallelism | 1 | One active request. Other clients wait in Strata’s queue. |
| Images | Off | `--precision native --vision` uses the checkpoint’s own encoder. Up to 4,096 patches per still and 8,192 per request. No video support. |

## How to check it

The following check starts its own worker, so run it with the Glimmer server stopped. It compares token IDs with drafting disabled and enabled on the same loaded model. It uses direct-answer prompts for speed, one greedy pair and one fixed-seed pair per task. It also checks two long conversations, a changed fact, a cancelled prefill and the same suffix from cold and restored state. The JSON stores timing and hashes, never generated reasoning. For a source build, optionally add `--fixtures` with the absolute path to the pinned extension’s `tests/fixtures` directory in `build-glimmer/src/muse_glimmer/`.

```bash
python tools/tiercel/glimmer_check.py --model "$WEIGHTS/INT4" \
  --target-only --tokens 400 --out target.json
python tools/tiercel/glimmer_check.py --model "$WEIGHTS/INT4" \
  --draft "$WEIGHTS/INT4-assistant" --control target.json \
  --tokens 400 --prefill 8192 --out native.json
```

The check defaults to native in this checkout. In the published R5.1 archive, add `--exe bin/strata-muse-glimmer-native` to both invocations. The first invocation loads only the target. The second requires matching prompt and output token hashes from that separate process in addition to its own draft-on and draft-off pairs. To check only the second process, omit `--control target.json`.

A source checkout can also compare GPU prefill and single-token decode against the pinned model implementation’s CPU reference. Stop the server first. This diagnostic loads the real weights without the worker’s RAM guard. It prints top-1 agreement and KL divergence for the quantized reference, followed by additional precision controls.

```bash
cmake --build build-glimmer --target muse_gpu_probe
printf '%s\n' '200000 200022 1556 200023 11746 5900 290 2182 2543 26 2473 373 220 1504 4332 220 1087 43 10505 517 1809 290 1289 310 19116 26 200008 200022 140680 328 76976 200023' > oracle.tokens
OMP_NUM_THREADS=6 build-glimmer/src/muse_glimmer/muse_gpu_probe "$WEIGHTS/INT4" oracle.tokens check
```

On R4 and R5, `muse_numerics` also prints separate SHA-256 digests of the finite FP32 scores produced by the CPU and HIP implementations. Compare like with like across revisions. The optional `muse_numerics` target compares **every FP32 output logit** for the same fixed input under nine alternative GPU execution paths. The control is single-token decode without the assistant. It returns an error on the first batch width with a difference. It separately reports the CPU reference’s top-token agreement, KL divergence and perplexity. Small arithmetic differences can change the INT8 activation rounding, so CPU and GPU equality is not assumed. This probe needs 42 GiB available to start.

```bash
cmake --build build-glimmer --target muse_numerics
PYTHONPATH=tools/tiercel python - <<'PY'
from pathlib import Path
import glimmer_check as check
import os
tok = check.g.tokenizer(Path(os.environ["WEIGHTS"]) / "INT4")
source = Path(check.__file__).read_text(encoding="utf-8")
ids = tok.encode(source[source.index("def check("):], parse_special=False)[:256]
print(check.digest(ids))
Path("python.ids").write_text(" ".join(map(str, ids)) + "\n")
PY
OMP_NUM_THREADS=6 build-glimmer/src/muse_glimmer/muse_numerics \
  "$WEIGHTS/INT4" "$WEIGHTS/INT4-assistant" python.ids
```

When a request offers tools, Strata restricts the recipient and the ATEM function name to matching headers built from that turn’s declarations. The generic `tool` recipient can select a declared function. An old call in the history grants no permission on the next turn. Arguments still come from the model. The client must check permissions before executing a call.

With the server running, use the HTTP check from a shell with the same API key. It checks authentication, chat streaming, named and automatic tool calls, the result turn, a choice between two file tools and Anthropic Messages. If vision is enabled, it sends two equal-size images with different pixels and then revisits the first. Its first-content times include the model’s reasoning.

```bash
python tools/tiercel/glimmer_http_check.py --port 18261 --out http.json --long-reuse
```

Run `--long-reuse` on a fresh instance. It adds two long synthetic prompts with different facts at the start, returns to each, and changes one in a follow-up. Omit the option for the shorter checks. Counts for Messages combine uncached input, cache creation and cache reads.

## OpenCode

The folder `docs/bench-results/2026-12-19-glimmer-gfx1151/opencode` includes the client profiles and exercises for OpenCode 1.19.6. Use its README for a disposable workspace. The `read` exercise asks for an inventory number the model can only get from a file. The `edit` exercise checks a fix to a print inventory calculation. The client can work through the authenticated Strata API without touching any running Qwen profile.

## What the cache remembers

Each worker retains a verified token prefix. When an extension moves the mixed precision boundary, the worker reprocesses the affected tail. A saved prompt also holds its last logits, all 13 full-attention layers, the current 2,048-token windows of 39 sliding layers and the corresponding draft state when loaded. Mixed snapshots reserve up to 384 additional sliding and draft rows to recompute the native tail when the precision boundary moves. Identical prompts can resume without rereading a token. A changed early message or changed image cannot reuse a checkpoint spanning the change. Images participate in matching by position, grid and pixel digest. Switching models or restarting the process starts cold.

These are RAM snapshots at completed prompt boundaries. A matching prefix alone cannot guarantee a hit. In [one HTTP test](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3/docs/bench-results/2026-12-20-glimmer-split-gfx1151/precision#what-happened-on-the-running-service) a repeat after a forced reasoning close missed the cache. A separate inventory tool call reused all 4,654 prompt tokens. There is no SSD spill, cross-process reuse, shared-prefix pin or continuous batching in this profile.

## Local packaging

Run `bash tools/tiercel/package-glimmer.sh build-glimmer dist` from a clean checkout after the build above. The helper packages only the native worker, writes `BUILD.json` and verifies SHA-256 checksums. Extract into an empty folder to avoid stale binaries.

Add `--release` as the third argument for the checked local variant, labelled `r5.1-native` in its manifest. That path requires the pinned R5 engine, the native configuration above, all 13 native checks, and the same worker digest as R5.1 native. The fourteenth test in the old build exercised the mixed encoder. The local filename includes the source commit. Neither command publishes a release.

Run `python3 -ISB tools/tiercel/glimmer_report.py` to recalculate the recorded data. Add `--package` inside a checked archive to verify its worker against the measurements. The original R5.1 archive check still requires both workers. The native package check requires one. The historical comparison data covers both precision modes.
