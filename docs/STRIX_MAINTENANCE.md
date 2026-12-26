# Qwen R2.2 and Muse Glimmer R5.3

**26 December 2026 · Skeptikal Strata v0.2.34 · Linux x86-64 · gfx1151**

| Download | Executable | Change for clients |
| --- | --- | --- |
| [Qwen4 R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) | Same as Qwen4 R2, one pass and MTP depth 3 | New server and Python dependencies |
| [Qwen3.8 Flash-Next R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) | Two passes with tiled value heads, rebuilt with DFlash-2 image matching | Same server updates, plus a check on image identity when resuming draft work |
| [Glimmer R5.3 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.3) | Same native W4A8 worker as R5.2 | Same server updates, plus explicit cold reads |

**Strict JSON.** The server checks the completed answer against the requested schema. An invalid final answer in our non-streaming test returned `502 structured_output_failed`. An explicit strict request without the validator now returns HTTP 400 before generation. For an optional schema without that dependency the object-only fallback remains. This validates model output after generation. A tool call can still precede the final answer.

**Tool order.** In JSON mode, text between two tool calls could arrive after both calls. The Responses API now emits that text in place. The server still buffers a standalone structured answer for validation. A mixed text and `video_url` Chat request on these profiles now returns HTTP 400. A caption cannot substitute for an unseen video.

**Model specifics.** Glimmer forwards `cache_prompt: false` to its worker. Saving is controlled separately by `strata_checkpoint`. Flash-Next now distinguishes equal image placeholders backed by different pictures. The shipped Qwen launcher is text-only. Our additional image test used a separately installed v0.2.27 vision helper. [Measurements, caveats, credit and offline verification](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-gfx1151-r2.2/docs/bench-results/2026-12-26-strix-api).

## Upgrade and verify

Pick one archive from the release for your model. In an empty directory download that archive and the same release's `SHA256SUMS`. Set `pkg` to its filename without `.tar.gz`. The Qwen release has two archives. The following example verifies just the one you selected.

```bash
set -eo pipefail
pkg=skeptikal-strata-v0.2.34-gfx1151-r2.2-flash-next-t2
grep -F "  $pkg.tar.gz" SHA256SUMS | sha256sum --check -
tar -xzf "$pkg.tar.gz"
cd "$pkg"
sha256sum --check --quiet SHA256SUMS
python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt
python -m pip check
python -IB tools/tiercel/api_check.py
python -IB tools/tiercel/maintenance_check.py --package --queue
```

Run the checks on an idle machine. They use local test servers and scripted replies, with no model or GPU required. Glimmer users can also run `python3 -ISB tools/tiercel/glimmer_report.py --package`. Keep the previous application folder, Python environment, profiles and model state for rollback. Use the existing weights with a fresh profile. If reverting, stop the new service and restore the old folder and its environment together. The server, launcher and dependencies are part of the update even when the worker bytes match.

## December 25 · Qwen4 R2.1 and Muse Glimmer 1.5 R5.2

**[Glimmer R5.2 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.2)** ships the R5.1 native worker alone. Native got 60 of 72 immediate answers right, compared with 53 for mixed. With xhigh both got all 72 right. [Read the evidence and speed cost](https://github.com/LeoStehlik/skeptikal-strata/blob/483ec223db2e9d01476873f40cd1fb4979241864/docs/bench-results/2026-12-25-glimmer-r52-gfx1151/README.md). The normal in-memory prefix cache stays. There is no edit-checkpoint experiment in this build.

Extract into a new directory and regenerate saved profiles with `--plan`. The new `bin/strata-muse-glimmer` matches the previous `bin/strata-muse-glimmer-native`. The R5.1 server, tool handling, streaming, DFlash-2 and weight files are unchanged. To reproduce this behaviour with the [R5.1 archive](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1), pass `--precision native`.

## Earlier R5.1 and Qwen4 R2.1 maintenance checks

**25 December 2026 · Skeptikal Strata v0.2.34 · Linux x86-64 · Radeon 8060S (gfx1151)**

The oldest of six requests went fifth. We reproduced that on both servers by holding the single slot, sending six requests over ten seconds and letting the first request send a keepalive. After the patch the server took requests 1, 2, 3, 4, 5 and 6 in that order. You can run the same check in eleven seconds without loading weights.

| Download | Keep | Change |
| --- | --- | --- |
| [Qwen4 R2.1](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.1) | Qwen4-35B-A3B Q8_0, BF16 PLE, one pass, MTP depth 3, R2 executable and settings | Server updates and XML file writes |
| [Glimmer R5.1 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1) | Glimmer 1.5 30B INT4 weights, R5 mixed and native workers, DFlash-2 policy | First public package with R4 and R5 GPU work, plus text rendering, tool argument and reporting fixes |
| [Flash-Next T2 R2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2) | Existing two-pass release | No new archive |

The R5.1 and R2.1 tags point to the same fork commit. They package different workers. We stayed on our v0.2.34 base and brought over selected changes after reviewing upstream [v0.2.41](https://github.com/Niko1221/Strata/releases/tag/v0.2.41), [v0.2.42](https://github.com/Niko1221/Strata/releases/tag/v0.2.42) and pending patches. The experimental R6 two-path decoder stays out. Our [R5 and R6 comparison](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff/blob/main/docs/glimmer-r5-r6.md) explains the decision.

## What changed in R2.1 and R5.1

- [Queue order, #11411](https://github.com/Niko1221/Strata/pull/11411). A waiting client keeps its original arrival time across retries. The server chooses among requests currently waiting. Another client can take a free turn while an earlier one is away sending its keepalive. Cancelling leaves no reservation behind.
- [Worker commands, #11478](https://github.com/Niko1221/Strata/pull/11478). The server writes and flushes each VRAM, save or restore command under the worker's write lock. If the pipe closes during that operation, the caller gets a worker-exit error.
- [Stream framing, #10350](https://github.com/Niko1221/Strata/pull/10350), [failed-write handling](https://github.com/Niko1221/Strata/commit/96d5c5ee2cefed85d144832ce92d18175d05ac54) and [UTF-8 headers](https://github.com/Niko1221/Strata/commit/8f301fa62bf6815e5f91a7bcefdb5f34f2d6fd4a). HTTP/1.1 event streams end with a zero-length chunk. A failed write or flush stops further writes. HTTP/1.0 streams still end at connection close. Ordinary JSON replies keep their content length. Raw socket consumers should decode the transfer encoding before parsing events. Most HTTP libraries do this for you.
- [Qwen4 XML, #11220](https://github.com/Niko1221/Strata/pull/11220). An inner `</parameter>` in a file can look like the end of the tool argument. The parser now preserves the complete XML file, including streamed arguments. In the scripted replay, 72 of 192 completed calls matched before and 192 after. The streamed subset went from 36/96 to 96/96.
- Glimmer keeps [nullable text](https://github.com/Niko1221/Strata/pull/10918), preserves [non-finite numbers as text](https://github.com/Niko1221/Strata/pull/11177) even when nested, keeps [literal markup in tool results](https://github.com/Niko1221/Strata/pull/11300) and reports the [loaded DFlash-2 assistant](https://github.com/Niko1221/Strata/pull/11191) in `/metrics`. This can change the prompt for a file containing markup. It can also change the arguments a tool receives.

The queue and parser tests use scripted responses. Glimmer preserved the intended types in 28 of 28 text cases, up from 13. These checks measure whether the server delivers the supplied arguments intact. They say nothing about the model’s choice of arguments or inference speed.

## How we checked the December 25 packages

We used OpenCode and OpenClaw in isolated sessions with temporary files. A scripted worker asked each client to read a file, waited for the tool result and returned a UTF-8 reply. We held the slot past the ten-second keepalive. In a separate trial we disconnected mid-stream and checked that the server saw the cancellation, released the slot and left the queue empty.

We also ran the workers with real weights. Qwen4 streamed an arithmetic answer, passed a four-line XML file to a tool unchanged and read back a receipt. We checked the full 262,144-token launch profile separately and limited the second copy of Qwen4 to an 8,192-token context for inference. Both Glimmer workers handled the HTTP and tool checks. Native also handled an image change and a return to the original image. See each earlier release’s `maintenance-checks.json` for the tested settings and limits. These are short functional checks. We did not repeat the coding benchmark.

## Checking an earlier single-archive download

Use a fresh directory for each release. Download its one `.tar.gz` archive, `maintenance-checks.json` and `SHA256SUMS`. From that directory, verify both files, then check the extracted contents.

```bash
sha256sum --check SHA256SUMS || exit 1
archive=(skeptikal-strata-*.tar.gz)
tar -xzf "${archive[0]}" || exit 1
cd "${archive[0]%.tar.gz}" || exit 1
sha256sum --check --quiet SHA256SUMS || exit 1
python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only
```

The Python command uses only the standard library. To compare the archive with the tag, append `--expected-source` followed by the full commit ID from `git rev-parse '<tag>^{commit}'` in the source checkout. The Glimmer archive also supports `python3 -ISB tools/tiercel/glimmer_report.py --package` to recheck the published GPU measurements.

After installing `terminal/requirements.txt` in a virtual environment, run the following command inside either extracted package.

```bash
python3 -IB tools/tiercel/maintenance_check.py --package --queue
```

It uses a loopback server and a scripted engine. It checks chat completions, Messages and Responses, then runs the six-request queue replay. The Qwen4 parser test covers eight files, both argument orders, two recovery settings, two streaming settings and three chunk sizes. The Glimmer test covers 28 text cases and seven numeric cases, each with four fragment sizes on both parser interfaces. From a source checkout, omit `--package` to run both sets. The release assets also include `maintenance-checks.json` with the build and test record.

## December 25 worker identities and rollback

`BUILD.json` records the release commit as `control_source`. The native source pins and binary hashes are separate. Match the entire digest in that file when checking a worker.

| Worker | Engine source | Binary SHA-256 prefix |
| --- | --- | --- |
| Qwen4 R2 | `027fa4393a3d00d089a2e84ecd2ea1702274fc77` | `d71f9a5952a5` |
| Glimmer R5 mixed | `8be7a73e85d556ea2e3582a8a8f5421fbbf48f2a` | `3f6789f7f641` |
| Glimmer R5 native | same | `6bd448028c03` |
| Glimmer R5.2 native | `3dd34d9d1d9389c81460211bc4edb6700811d42b` | `6bd448028c03` |

Keep old folders and state directories separate. Qwen4 uses a fresh `v0.2.34-r2.1` state directory unless you supply one. To roll back, stop the new server and launch [Qwen R2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2) or [Glimmer R5.1](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1) with `--precision native` from its own folder. The model weights can stay in place. Start a fresh conversation when changing builds.

For source builds see the [Qwen4 guide](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2.1/docs/SKEPTIKAL_TECHIE.md#build-from-source) and [Glimmer guide](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.2/docs/MUSE_GLIMMER.md#build-from-source). The release packagers require the measured worker digests. Build paths can affect HIP symbol names even with identical sources. To reproduce the Qwen4 archive from the published executable, run `bash tools/tiercel/package.sh --qwen4 /path/to/bin/strata new-output-directory` from the exact release commit.
