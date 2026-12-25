# Qwen4 R2.1 and Muse Glimmer 1.5 R5.2

**[Glimmer R5.2 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.2)** ships the R5.1 native worker alone. Native got 60 of 72 immediate answers right, compared with 53 for mixed. With xhigh both got all 72 right. [Read the evidence and speed cost](bench-results/2026-12-25-glimmer-r52-gfx1151/README.md). The normal in-memory prefix cache stays. There is no edit-checkpoint experiment in this build.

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

## What changes for a client

- [Queue order, #11411](https://github.com/Niko1221/Strata/pull/11411). A waiting client keeps its original arrival time across retries. The server chooses among requests currently waiting. Another client can take a free turn while an earlier one is away sending its keepalive. Cancelling leaves no reservation behind.
- [Worker commands, #11478](https://github.com/Niko1221/Strata/pull/11478). The server writes and flushes each VRAM, save or restore command under the worker's write lock. If the pipe closes during that operation, the caller gets a worker-exit error.
- [Stream framing, #10350](https://github.com/Niko1221/Strata/pull/10350), [failed-write handling](https://github.com/Niko1221/Strata/commit/96d5c5ee2cefed85d144832ce92d18175d05ac54) and [UTF-8 headers](https://github.com/Niko1221/Strata/commit/8f301fa62bf6815e5f91a7bcefdb5f34f2d6fd4a). HTTP/1.1 event streams end with a zero-length chunk. A failed write or flush stops further writes. HTTP/1.0 streams still end at connection close. Ordinary JSON replies keep their content length. Raw socket consumers should decode the transfer encoding before parsing events. Most HTTP libraries do this for you.
- [Qwen4 XML, #11220](https://github.com/Niko1221/Strata/pull/11220). An inner `</parameter>` in a file can look like the end of the tool argument. The parser now preserves the complete XML file, including streamed arguments. In the scripted replay, 72 of 192 completed calls matched before and 192 after. The streamed subset went from 36/96 to 96/96.
- Glimmer keeps [nullable text](https://github.com/Niko1221/Strata/pull/10918), preserves [non-finite numbers as text](https://github.com/Niko1221/Strata/pull/11177) even when nested, keeps [literal markup in tool results](https://github.com/Niko1221/Strata/pull/11300) and reports the [loaded DFlash-2 assistant](https://github.com/Niko1221/Strata/pull/11191) in `/metrics`. This can change the prompt for a file containing markup. It can also change the arguments a tool receives.

The queue and parser tests use scripted responses. Glimmer preserved the intended types in 28 of 28 text cases, up from 13. These checks measure whether the server delivers the supplied arguments intact. They say nothing about the model’s choice of arguments or inference speed.

## How we checked the packages

We used OpenCode and OpenClaw in isolated sessions with temporary files. A scripted worker asked each client to read a file, waited for the tool result and returned a UTF-8 reply. We held the slot past the ten-second keepalive. In a separate trial we disconnected mid-stream and checked that the server saw the cancellation, released the slot and left the queue empty.

We also ran the workers with real weights. Qwen4 streamed an arithmetic answer, passed a four-line XML file to a tool unchanged and read back a receipt. We checked the full 262,144-token launch profile separately and limited the second copy of Qwen4 to an 8,192-token context for inference. Both Glimmer workers handled the HTTP and tool checks. Native also handled an image change and a return to the original image. See each earlier release’s `maintenance-checks.json` for the tested settings and limits. These are short functional checks. We did not repeat the coding benchmark.

## Check a download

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

## Identity and rollback

`BUILD.json` records the release commit as `control_source`. The native source pins and binary hashes are separate. Match the entire digest in that file when checking a worker.

| Worker | Engine source | Binary SHA-256 prefix |
| --- | --- | --- |
| Qwen4 R2 | `027fa4393a3d00d089a2e84ecd2ea1702274fc77` | `d71f9a5952a5` |
| Glimmer R5 mixed | `8be7a73e85d556ea2e3582a8a8f5421fbbf48f2a` | `3f6789f7f641` |
| Glimmer R5 native | same | `6bd448028c03` |
| Glimmer R5.2 native | `3dd34d9d1d9389c81460211bc4edb6700811d42b` | `6bd448028c03` |

Keep old folders and state directories separate. Qwen4 uses a fresh `v0.2.34-r2.1` state directory unless you supply one. To roll back, stop the new server and launch [Qwen R2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2) or [Glimmer R5.1](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1) with `--precision native` from its own folder. The model weights can stay in place. Start a fresh conversation when changing builds.

For source builds see the [Qwen4 guide](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-gfx1151-r2.1/docs/SKEPTIKAL_TECHIE.md#build-from-source) and [Glimmer guide](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.2/docs/MUSE_GLIMMER.md#build-from-source). The release packagers require the measured worker digests. Build paths can affect HIP symbol names even with identical sources. To reproduce the Qwen4 archive from the published executable, run `bash tools/tiercel/package.sh --qwen4 /path/to/bin/strata new-output-directory` from the exact release commit.
