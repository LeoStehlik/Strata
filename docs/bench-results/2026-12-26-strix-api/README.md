# A strict verdict, two images and a faster Qwen4 router

**26 December 2026 · Qwen R2.2 and Muse Glimmer R5.3 preview · AMD Ryzen AI Max+ 395, Radeon 8060S (gfx1151), 128 GB · Ubuntu Linux x86-64, ROCm 7.14.1**

I asked the server for a JSON verdict. It had to say `merge` or `hold`. A scripted worker returned `{"outcome":3}` and the server said HTTP 200. This happened on all three installed configurations. The validator was missing.

We fixed the shared server, corrected the way Flash-Next matches images to draft history and made Glimmer honour explicit cold reads. The Qwen4 routing experiment stays in this report. Neither released Qwen worker includes it.

[Upgrade and rollback](../../STRIX_MAINTENANCE.md) · [Qwen profiles](../../SKEPTIKAL_TECHIE.md) · [Glimmer profile](../../MUSE_GLIMMER.md) · [Offline verifier](verify.py)

## What a client receives

I started each installed server in a separate process with its own Python environment. The old Qwen4 R2.1, Flash-Next R2 with the local R2.1 server overlay and native Glimmer R5.1 all gave the same [before result](raw/before.json). The new server ran in a clean Python 3.12 environment. The [after result](raw/after.json) uses the new dependencies. I also ran the new code in [environments without the validator](raw/unavailable.json).

These first checks use a scripted engine on loopback. We control the answer to test the API independently of model quality. Both `/v1/chat/completions` and `/v1/responses` received the same cases. Counts below are per endpoint.

| Strict JSON Schema case | Old | New |
| --- | --- | --- |
| Valid verdict | HTTP 200 | HTTP 200 |
| Wrong type, missing field, unknown verdict, extra field | All four returned HTTP 200 | All four returned HTTP 502 |
| Incomplete JSON | HTTP 502 | HTTP 502 |
| Streamed wrong type | Answer delivered | Error event, no answer text |
| Strict request with validator missing, stream off and on | Both accepted | Both refused with HTTP 400 before generation |

A streaming client must inspect terminal events. Once headers go out, the HTTP status stays 200. Chat sends `structured_output_failed`. Responses finishes with `response.failed`. Check the final status before acting on a result. Installing the validator also enables schema checks when the caller omits `strict` or sets it to false. Only those non-strict requests retain the object-only fallback if the dependency is absent. This API validates completed answers after generation. It cannot guarantee that generation will produce a valid answer.

**Text between calls.** In JSON mode, `before → A → between → B → after` could arrive as `before → A → B → betweenafter`. The Responses assembler now leaves the observation between the calls. We enumerated every sequence of one to six text or tool events containing a call, with and without a separate tool start, and two finish reasons. That gives 480 cases per mode. The counts measure event emission inside the assembler.

| Check | Before | After |
| --- | ---: | ---: |
| JSON mode, output items in order | 224/480 | 480/480 |
| JSON mode, text after a call emitted on the same input event | 0/804 | 804/804 |
| Ordinary output in order | 480/480 | 480/480 |
| Ordinary text emitted immediately after a call | 804/804 | 804/804 |

Standalone structured answers still wait for validation. A tool call can precede a final answer. [The test program](../../../tools/tiercel/api_check.py) includes the exact requests, schema, responses and event generator.

**With weights loaded.** In private HTTP processes each worker streamed `391` for 23 × 17, returned the requested `{"outcome":"hold"}` object and rejected a text plus `video_url` request with HTTP 400. The schema here allows exactly one answer. These are client compatibility tests. There was no code review or intelligence test. Both Qwen checks used a smaller 8,192-token context and 1,024-token prefill chunks. Glimmer used its 131,072-token profile.

## Flash-Next and two different pictures with the same token IDs

The target engine already knew which image belonged to a prompt. DFlash-2 could still match its own draft history using token IDs alone. Two images can have identical placeholder IDs. We now compare each image's start position and hash before restoring draft rows. The comparison stops at the requested prefix length, so an image starting exactly at the cut belongs to the new suffix.

To isolate this, I linked a control with only the new image comparison replaced by the token-only result. Both paths used the same drafter pack and synthetic hidden states. In the 1,661-row case the IDs were fixed and the image order changed.

| GPU test | Token-only control | R2.2 |
| --- | --- | --- |
| Live mismatch with the draft log disabled | Failed | Passed |
| Live mismatch with the draft log enabled | Failed | Passed |
| Restore the matching parked history with the log enabled | Failed | Passed |
| Restored image K/V rows identical to the expected bits | Failed | Passed |

The negative control reproduces a draft state error. We did not establish that it changed a final generated answer. Separately, a two-pass worker with tiled value heads, DFlash-2 width 8 and an installed v0.2.27 vision helper identified red, blue, red, blue, red on five 112 × 112 images. Each request used 87 tokens. The last four reused the 42 tokens before the image. This test requested 512 expert slots and the engine used 655. The public Qwen launcher remains text-only.

[Image and draft test records](raw/flash-ring.json) · [HTTP run](raw/flash.json) · [GPU regression source](../../../engine/src/core/dflash2_ring_test.cpp) · [Prefix comparison](../../../engine/include/strata/core/conversation_image_key.hpp)

Two fresh Flash-Next builds in different absolute directories produced `6f0a25857de7fddeff3e8acf1cb9e3cc46305cdb96b4396fd3da04c110dd4c54`. The compiler previously used the full build path in HIP diagnostics and compilation-unit IDs. The pinned helper normalises that path while keeping a distinct ID for each compilation. This result holds for the same SDK and build options. Both builds passed 26/26 focused tests. The drafter projection passed 96/96 comparisons with the CPU reference.

During development a test of free GPU memory failed once while another process used the GPU. It passed five isolated repeats. That test reads device-wide memory. The overlap is a possible explanation. The two final builds ran their checks serially.

### Does the new Flash worker produce the same text?

On the first short replay, four of seven sequences changed. **The same new binary then gave both sets of results.** Reversing the launch order brought all seven back into agreement. Both workers used greedy sampling, two passes, tiled value heads, an 8,192-token context and a fresh process for each group of seven requests. Each generated 32 tokens per request. These are short reasoning prefixes. We did not score completed answers.

| Replay | First worker | Matching 32-token sequences |
| --- | --- | ---: |
| 305–365 input tokens, adaptive drafting | R2 | 7/7 |
| 46–57 tokens, adaptive | R2.2 | 3/7 |
| Same short set, adaptive | R2 | 7/7 |
| Same short set, fixed draft costs | R2.2 then R2, separate pairs | 7/7 and 7/7 |
| Same short set, drafting disabled | R2 | 7/7 |
| Same short set, adaptive with tracing | R2.2 then R2, separate pairs | 7/7 and 7/7 |

In the mismatched pair, requests 4–7 first differed at generated indices 29, 4, 9 and 4 (counting from zero). Both processes reused exactly the same prefix lengths. The draft policy can choose different verification widths as timings change. In one traced pair the two processes proposed 258 and 254 tokens yet emitted identical IDs. We did not record the widths of the mismatched pair, so the cause remains open. Fixing costs was a diagnostic only. The release retains adaptive scheduling. There is no guarantee of identical text.

Two controls matter. On the longer replay the test's cgroup memory limit prevented five parking attempts on R2.2. The last two returns reread the prompt while R2 reused 302 tokens. The short pairs ran with more headroom. There the last request reused 43 tokens on both workers even with `cache_prompt=0` in the raw command. That key is ignored by this Qwen parser. Glimmer has its own parser and a separate test.

[All eight comparisons, synthetic inputs, token IDs, hashes, reuse and draft counts](raw/flash-text.json) · [Draft cost policy](../../../engine/src/spec/draft_policy.cpp)

## Native Glimmer and a real cold read

With the same native binary and DFlash-2, I sent the same 2,010-token prompt six times. Each reply generated 170 tokens and finished with `ORANGE`. These numbers count prompt tokens the worker reused.

| Order | Request | [Before](raw/glimmer-before.json) | [R5.3](raw/glimmer.json) |
| --- | --- | ---: | ---: |
| 1 | Initial read | 0 | 0 |
| 2 | Repeat | 2,010 | 2,010 |
| 3 | `cache_prompt: false` | 2,010 | 0 |
| 4 | `cache_prompt: true` | 2,010 | 2,010 |
| 5 | Both `cache_prompt` and `strata_checkpoint` false | 2,010 | 0 |
| 6 | Warm return | 2,010 | 2,010 |

The Chat API lost the explicit false flag before the worker saw it. The two switches cover different operations. One controls reading a matching prefix and the other controls saving. The table measures reads only. The previous R5.2 precision comparison sent requests straight to the worker. That comparison did not depend on this HTTP path.

**Where to spend the next hour on native prefill.** The R5 traces used the retired mixed worker. I traced the same token IDs on the native W4A8 binary `6bd44802…` with rocprofv3. Each row is one uncached source-code prefill with profiling enabled. The native worker used 2,048-token batches throughout. There was no generation.

| Prompt | Worker time | Tokens/s under profiling | Two 128-token projection kernels | Share of summed GPU kernel time | Global attention and staging |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [8,192](raw/native-8192.json) | 11.913 s | 687.7 | 10.654 s | 89.56% | 0.238 s |
| [65,536](raw/native-65536.json) | 100.718 s | 650.7 | 78.697 s | 78.18% | 13.771 s |

The two columns for GPU work include `GemmKernel<128, true/false>` and `WholeKernel<true/false>` plus `StageKvKernel` respectively. The 65,536 trace spans 100.717 s with 60 ms between dispatches in total. The first 8,192 capture showed overlapping timestamps and failed the trace reader. I repeated it and kept the clean capture. [Worker records](raw/native-reads.json) · [Capture reader](../../../tools/tiercel/glimmer_trace.py).

The first place I would profile further is the gated 128-token projection, which alone took 42.648 s at 65,536 tokens. Keep the weights, activation rounding and accumulation order fixed. A large share of runtime only identifies where time goes. It does not show how much of that time we can recover.

## Qwen4 and the cost of a faster router

The existing Qwen4 worker combines expert selection and planning. We tried folding in the preceding projection too. Qwen4 has 256 experts, chooses eight and has a hidden width of 2,048. Flash-Next has a different shape. The experiment ran only on Qwen4.

I used the R2 Q8_0 backbone, BF16 PLE, one pass, MTP depth 3, 10,240 resident expert slots and 8,192 context. I reduced the context after the memory guard stopped a full-context attempt. A separate partially resident trial had a different memory profile and is excluded. The short runs do not establish long-context performance. The shipped profile retains its full 262,144-token context. [Qwen4 HTTP check](raw/qwen4.json).

**Isolating the work.** The trace covered the first two requests including warmup. I matched the projection immediately preceding each plan on the same queue and stream, summed those two dispatch durations and compared them with the fused dispatch. These GPU times exclude gaps between kernels.

| Tokens in verification window | Calls per path | Separate projection and plan, median | Fused median |
| ---: | ---: | ---: | ---: |
| 1 | 320 | 13.385 µs | 13.425 µs |
| 2 | 480 | 22.321 µs | 15.388 µs |
| 3 | 2,480 | 23.203 µs | 17.351 µs |
| 4 | 120 | 27.370 µs | 19.035 µs |
| 5 | 400 | 24.946 µs | 21.299 µs |

Summed over 3,800 calls, routing went from **90.827 to 65.526 ms**. In the separate engine stage profile, average projection and routing time went from **1.015 to 0.805 ms per verification window**. The first comparison uses raw GPU dispatches. The second uses the engine's rounded counters, averaged over six prompts.

**Did the same experts get the same work?** An instrumented build ran both implementations on the same activations in 15,640 calls, including warmup. All 11,991,040 router logits, 46,840 auxiliary scores and 374,720 selected expert IDs and weights matched bit for bit. At width five there were 11,268 changes in the positions within expert groups. The original implementation uses an atomic rank. The fused one assigns rank by bit mask. Group boundaries, expert pointers and token membership all matched. The layouts themselves differ.

**How much time did it save?** I changed the flag on one lab executable. Each process generated 48 warmup tokens, then 128 tokens on each of six fixed prompts. The runs used greedy decoding. Each request reported zero reused tokens and stopped at its requested length. The wall time covers those six requests including prefill and decode. It excludes process startup and warmup. These are fixed-length replays.

**Read the counters.** The Qwen [worker parser](../../../engine/src/program/generate.cpp) skips unknown keys. Our raw lines included `cache_prompt=0` and `ignore_eos=1`. Neither key controls the Qwen engine at these pins. We kept both in the reproducer to match the measured input. We checked `RESUME`, `REUSED`, `DONE` and the emitted token IDs in all 144 records, including warmups and the shorter trace runs. Every request actually read the full prompt and reached its length cap. Glimmer has a separate parser and an explicit cold-read test above.

| Workload | Fusion off | Fusion on |
| --- | ---: | ---: |
| Four quiet runs per setting, mean decode | 10.045 s | 10.003 s |
| Same runs, mean wall | 11.651 s | 11.603 s |
| Same runs, wall range | 11.594–11.712 s | 11.561–11.676 s |
| One pair overlapping live Glimmer, decode | 22.738 s | 22.557 s |
| Same pair, wall | 26.357 s | 26.167 s |

The sequence was off, on, on, off, on, off, off, on. Glimmer processed a live request during both of the last two launches. I kept that pair and repeated it in the original order once the service was quiet. “Quiet” means there were no Glimmer progress lines during that process. The host still ran CPU tests. Earlier exploratory runs and all ten timed launches are in the data.

For each matched replay the generated token IDs and accepted draft counts agreed with the pinned worker, including 453 accepted drafts per 768 measured IDs. The number of proposals varied. The first profiled pair offered 555 and 553. There is no claim of identical internal execution. **The quiet mean saving was 48 ms wall-clock, about 0.4%.** The ranges overlap. The release keeps the measured Qwen4 binary `d71f9a59…`.

[All replays and audit counters](raw/router.json) · [GPU summaries](raw/router-trace.json) · [Trace reader](../../../tools/tiercel/router_trace.py) · [Experimental patch](lab/router.patch) · [Audit kernel](lab/check.hip)

## Repeat the checks

Use a checkout with full history. From its root, recalculate the recorded results with the standard library. The second command runs new scripted requests after you install `terminal/requirements.txt`. Neither command needs weights.

~~~bash
study=docs/bench-results/2026-12-26-strix-api
python3 -ISB "$study/verify.py"
python3 -IB tools/tiercel/api_check.py
~~~

**Flash-Next.** Follow the [pinned build](../../SKEPTIKAL_TECHIE.md#build-from-source) and point `DRAFT` at the tuned Q4_0 selector pack from the [two-pass guide](../../SKEPTIKAL_TECHIE.md#flash-next-t2). Run the tests on an idle GPU. To reproduce the negative control use only the single substitution recorded under `control_change` in [flash-ring.json](raw/flash-ring.json) in a disposable copy of the extracted source tree. Relink the test executable. The simulated image check must then fail in both modes.

~~~bash
cmake --build build-flash/out --target dflash2_q4_parity dflash2_ring_test -j 3
build-flash/out/dflash2_q4_parity
STRATA_DF2_RING_LOG=1 build-flash/out/dflash2_ring_test "$DRAFT"
STRATA_DF2_RING_LOG=0 build-flash/out/dflash2_ring_test "$DRAFT"
~~~

For the text check, install the terminal dependencies, including `regex`. Run `python3 -IB "$study/lab/qwen_inputs.py" "$PACK" --flash shorter` with the Flash-Next pack, then repeat with `longer`. The script checks each prompt against the saved token hash and prints seven worker commands. Use the same R2.2 `start.py --check` settings for both executables. Launch each directly with the printed environment and the settings below, using fresh state, spill, rank and manifest files. Wait for `READY` and for each `DONE` before sending the next command. Use `QUIT` after the seventh.

- Set context to 8,192, prefill to 1,024, expert cache to 512 (resolved to 655), conversation cache to 768 MiB, VRAM reserve to 8,192 MiB and conversation spill to zero. Retain two passes, tiled heads, `--spec 8` and DFlash-2 confidence 0.35. MemoryHigh/MemoryMax were 42/60 GiB for the longer group and 54/64 GiB for the shorter groups. Each test scope had zero swap allowance.
- For tracing set `STRATA_SPEC_TRACE` to a fresh filename. Fixed controls also set `STRATA_SPEC_FIXED=1`. For the no-drafter control keep the required spec width, remove `--draft`, `--draft-model`, `--draft-fallback`, `--draft-conf` and `--mtp-draft-vocab` with their values, and set `--suffix-draft 0`. Confirm zero proposed tokens.
- Hash the 32 IDs from `T` records as little-endian uint32 values. Cross-check prompt reuse against `RESUME`, `REUSED` and `DONE`. The verifier checks the recorded comparisons. A new run can choose different draft windows.

**Glimmer.** Use the [R5 trace recipe](../2026-12-22-glimmer-r5-gfx1151/README.md) only to create `code8192.in` and `code65536.in`. I regenerated both and compared them byte for byte with the input to the native measurements. For the capture use the native R5.3 executable and the same INT4 model and assistant. Run one request per process.

~~~bash
# EXE is the absolute path to the native R5.3 worker.
for size in 8192 65536; do
    out="$PWD/native-$size"
    mkdir "$out"
    rocprofv3 --kernel-trace --output-format csv --stats -d "$out" -- \
      "$EXE" --serve --ctx 131072 --min-free-mib 32768 \
      --model "$WEIGHTS/INT4" --dflash-model "$WEIGHTS/INT4-assistant" \
      < "code$size.in" > "$out/worker.log"
    python3 tools/tiercel/glimmer_trace.py --native "$(find "$out" -name '*_kernel_trace.csv')" \
      --exe "$EXE" --request "code$size.in" > "$out/summary.json"
done
~~~

**Qwen4.** Use an isolated copy of `483ec223d` and apply [router.patch](lab/router.patch). The patch includes the changes by Alon-W from [#10818](https://github.com/Niko1221/Strata/pull/10818) at `241eb861c`, adapted to keep our existing HIP planner. The production engine ignores this file. Build the patched copy in Release mode with Ninja and the Qwen4 options from [build-pinned.sh](../../../tools/tiercel/build-pinned.sh). The pinned script itself extracts an unmodified source tree, so use the CMake invocation from it directly.

1. From this report's checkout, run `python3 -IB "$study/lab/qwen_inputs.py" "$PACK" > requests.in`. The [input builder](lab/qwen_inputs.py) checks all seven prompt hashes against the saved data. They include the opening think tag.
2. Resolve the matching R2.2 Qwen4 configuration with `start.py --check`. The packaged launcher strips inherited tuning flags. Use the resulting worker arguments and environment for a private worker, substituting the patched executable, a fresh state directory and 8,192 context. Set `STRATA_EVICT_VRAM_PAGE_CACHE=1`. Keep `STRATA_HALO_Q4_ROUTE_PLAN=1`. Set `STRATA_ROUTER_FUSED` to 0 or 1 before each launch. Wait for `READY`, send one line at a time, wait for `DONE` before the next, then send `QUIT`. Hash generated IDs as little-endian uint32 values. Exclude the first request from speed results.
3. For stage timings only, set `STRATA_VERIFY_PROFILE=1` and `STRATA_DECODE_TIMING=1`. For GPU tracing use a separate launch with `rocprofv3 --kernel-trace --output-format csv --stats` and just the first two requests. Pass the separate and fused CSVs in that order to `python3 tools/tiercel/router_trace.py`.
4. For the audit run `python3 "$study/lab/build_audit.py" "$PATCHED_SOURCE" "$NINJA_BUILD" "$NEW_DIRECTORY"` on the same trusted build. Run the separate `strata` it produces with fusion and stage counters enabled. Use the last `halo-router-audit` record per width. The counter names follow the order in [router.json](raw/router.json). The audit executes both implementations and is deliberately excluded from timing comparisons.

The [audit builder](lab/build_audit.py) reproduced the instrumented verifier source byte for byte. The dispatch summaries use the measured runs. No new coding score, answer quality comparison, multi-slot result or long-context Qwen4 speed claim follows from these checks.

## Upstream work

We stayed on the v0.2.34 fork. Credit to [wang-yp-whu for Responses order](https://github.com/Niko1221/Strata/pull/11613), [ivemake for the unsupported-video case](https://github.com/Niko1221/Strata/pull/11461), [router0mail](https://github.com/Niko1221/Strata/pull/11537) and [petzlux](https://github.com/Niko1221/Strata/pull/11603) for the Glimmer cold flag, [i-Vladimir-i for DFlash-2 image matching](https://github.com/Niko1221/Strata/pull/10884) and Alon-W for the router experiment. These are selective adaptations for this fork.
