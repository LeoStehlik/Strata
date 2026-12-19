# Muse Glimmer 1.5 on Skeptikal Techie Strata

**Experimental Linux build for AMD Strix Halo, gfx1151.** This is a separate model family on the fork’s v0.2.34 base. The two published Qwen archives predate this work. Choose this build only for the official packed INT4 Glimmer 1.5 30B checkpoint.

The first hardware report, raw results and two small OpenCode exercises live in `docs/bench-results/2026-12-19-glimmer-gfx1151/` in both the checkout and the packaged archive.

## What runs where

```text
OpenCode or another local client
    → Strata HTTP server
    → Muse Glimmer tokenizer, chat template and tool parser
    → strata-muse-glimmer --serve
    → gfx1151 HIP kernels, with optional DFlash-2 and vision
```

Strata owns the API, authentication, queue, request cancellation, sampling, target verification, prompt cache and usage numbers. The worker loads Meta’s packed safetensors directly. No model conversion or external inference server is needed.

The model and GPU kernels come from [Francesco Moca’s MIT-licensed Glimmer extension for Gufo](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf). We compile the model, draft policy, vision encoder and HIP sources into a native Strata worker. The small headers under `engine/src/muse_glimmer/compat` supply the input types those files expect. The worker implements its own checkpoint reader and sampler. The build downloads pinned source archives and checks each digest. The archive includes the extension, Inkling and nlohmann/json license notices.

## Build from source

Use a Linux x86-64 machine with Radeon 8060S, a working ROCm 7 development environment, CMake 3.24 or newer, Ninja, a C++20 compiler, OpenSSL development headers, OpenMP, curl and Python 3.12. We use ROCm 7.14.1 on Tiercel. The source build takes the HIP compiler from `ROCM_PATH`. The GPU tests need access to the render node and `/dev/kfd`.

From the fork root, run the following. If you have an extracted Glimmer binary archive, skip the last command and use `bin/strata-muse-glimmer` in place of `build-glimmer/strata-muse-glimmer` below. The helper scripts check both locations.

```bash
export ROCM_PATH=/opt/rocm
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3.12 -m venv .venv-glimmer
source .venv-glimmer/bin/activate
python -m pip install -r terminal/requirements.txt
bash tools/tiercel/build-glimmer.sh
```

The build option `STRATA_MUSE_GLIMMER=ON` selects this worker alone. Normal builds retain the Qwen paths. A connected first build fetches the source dependencies. To build offline, prepopulate a directory with `muse.tar.gz`, `json.hpp` and `json.LICENSE` matching the hashes in `engine/src/muse_glimmer/CMakeLists.txt` and pass `-DSTRATA_MUSE_SOURCES=/absolute/path` to the build helper. A skipped GPU test is not a hardware pass.

## Get the weights

The download helper verifies sizes and SHA-256 digests, resumes partial downloads and refuses to replace a different existing file. Without `--download` it only verifies local files. The archive contains no weights.

| Directory | Source | Exact bytes including metadata |
| --- | --- | ---: |
| `INT4` | [Meta Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) | 16,048,784,343 |
| `INT4-assistant` | [Matching DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928) | 1,750,463,591 |

```bash
export WEIGHTS="$HOME/models/muse-glimmer-1.5"
python tools/tiercel/glimmer_weights.py "$WEIGHTS" --draft --download
build-glimmer/strata-muse-glimmer --inspect --model "$WEIGHTS/INT4" \
  --dflash-model "$WEIGHTS/INT4-assistant" --vision
```

The worker checks the model geometry, index, shapes, payload ranges and draft metadata. The frontend checks the tokenizer and template digests before rendering. Inspecting the headers does not replace verifying every file with the download helper.

## Run locally

The launcher uses `127.0.0.1:18261`, requires `STRATA_API_KEY` and runs the HTTP server in offline mode. It leaves all saved serving profiles alone. Use a fresh shell and keep the key local.

```bash
export STRATA_API_KEY="$(python -c 'import secrets; print(secrets.token_hex(24))')"
python tools/tiercel/glimmer.py --model "$WEIGHTS/INT4" \
  --draft "$WEIGHTS/INT4-assistant" --vision
```

Set the client base URL to `http://127.0.0.1:18261/v1` and choose `muse-glimmer-1.5-30b-int4`. Send the key as a bearer token. Omit `--draft` for the target alone, or `--vision` for text only. Send images as data URLs. This profile serves a single trusted user or team. Keep it on loopback. A bearer token controls access to the server and does not create an isolated model process for each client.

For the regular Strata terminal, save a profile with `--plan`. This writes no key into the JSON.

```bash
python tools/tiercel/glimmer.py --model "$WEIGHTS/INT4" \
  --draft "$WEIGHTS/INT4-assistant" --vision --plan > glimmer.local.json
python terminal/strata.py serve --profile glimmer.local.json \
  --host 127.0.0.1 --port 18261 --offline --plan
```

Remove the last `--plan` to serve with the normal CLI. Stop the other worker first. Do not start a second copy for the checks below.

| Setting | Default | Behaviour |
| --- | ---: | --- |
| Context | 131,072 | `--context` accepts 256 to 262,144. The checkpoint advertises a longer window. This profile deliberately caps allocation. |
| Prefill | 2,048 | `--chunk` accepts 32 to 2,048 tokens. |
| Reasoning | xhigh | `--effort` selects low, medium, high or xhigh for the whole server. Generic per-request thinking switches cannot silently reduce it. |
| Sampling | 1.0 / 0.95 / 64 | Meta’s temperature, top-p and top-k. Temperature zero selects greedy decoding. |
| Parked prompts | 4 / 4,096 MiB | `--cache-slots` and `--cache-mib` bound snapshots. GDSF is on. `--lru` selects oldest-first eviction. |
| Admission | 256 tokens | `--cache-min`. The current live state can still extend without a parked snapshot. |
| RAM reserve | 16,384 MiB | The worker checks available host memory at load and before parking. The guard can skip a save. Other processes can still consume memory later. |
| Parallelism | 1 | One active request. Other clients wait in Strata’s queue. |
| Images | Off | `--vision` uses the checkpoint’s own encoder. Up to 4,096 patches per still and 8,192 per request. No video support. |

## How to check it

The native check starts its own worker, so run it with the Glimmer server stopped. It compares token IDs with drafting disabled and enabled on the same loaded model. It uses direct-answer prompts for speed, one greedy pair and one fixed-seed pair per task. It also checks two long conversations, a changed fact, a cancelled prefill and the same suffix from cold and restored state. The JSON stores timing and hashes, never generated reasoning. For a source build, optionally add `--fixtures` with the absolute path to the pinned extension’s `tests/fixtures` directory in `build-glimmer/src/muse_glimmer/`.

```bash
python tools/tiercel/glimmer_check.py --model "$WEIGHTS/INT4" \
  --target-only --tokens 400 --out target.json
python tools/tiercel/glimmer_check.py --model "$WEIGHTS/INT4" \
  --draft "$WEIGHTS/INT4-assistant" --control target.json \
  --tokens 400 --prefill 8192 --out native.json
```

The first invocation loads only the target. The second requires matching prompt and output token hashes from that separate process in addition to its own draft-on and draft-off pairs. To check only the second process, omit `--control target.json`.

A source checkout can also compare GPU prefill and single-token decode against the pinned model implementation’s CPU reference. Stop the server first. This diagnostic loads the real weights without the worker’s RAM guard. It prints top-1 agreement and KL divergence for the quantized reference, followed by additional precision controls.

```bash
cmake --build build-glimmer --target muse_gpu_probe
printf '%s\n' '200000 200022 1556 200023 11746 5900 290 2182 2543 26 2473 373 220 1504 4332 220 1087 43 10505 517 1809 290 1289 310 19116 26 200008 200022 140680 328 76976 200023' > oracle.tokens
OMP_NUM_THREADS=6 build-glimmer/src/muse_glimmer/muse_gpu_probe "$WEIGHTS/INT4" oracle.tokens check
```

The optional `muse_numerics` target compares **every FP32 output logit** for the same fixed input under nine alternative GPU execution paths. The control is single-token decode without the assistant. It returns an error on the first batch width with a difference. It separately reports the CPU reference’s top-token agreement, KL divergence and perplexity. Small arithmetic differences can change the INT8 activation rounding, so CPU and GPU equality is not assumed. This probe needs 42 GiB available to start.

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

The native session retains a verified token prefix. A saved prompt also holds its last logits, all 13 full-attention layers, the current 2,048-token windows of 39 sliding layers and the corresponding draft state when loaded. Identical prompts can resume without rereading a token. A changed early message or changed image cannot reuse a checkpoint spanning the change. Images participate in matching by position, grid and pixel digest. Switching models or restarting the process starts cold.

These are RAM snapshots at completed prompt boundaries. Matching a fraction of a past prompt does not guarantee a cache hit. There is no SSD spill, cross-process reuse, shared-prefix pin or continuous batching in this profile. Accuracy and speed need measuring on the target workload. A speculative speedup on repetitive code does not predict the speed of a conversation or an agent task.

## Local packaging

From a clean source revision with a tested build, run `bash tools/tiercel/package-glimmer.sh build-glimmer dist`. The helper reruns the native tests, copies the installed worker, third-party notices and committed Strata files, and writes `BUILD.json` plus internal and external SHA-256 checksums. The archive requires the host ROCm runtime and Python packages. Nothing is published by this command.
