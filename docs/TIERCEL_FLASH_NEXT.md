# Tiercel Flash-Next on Strata v0.2.33

17 December 2026 · [Current package and setup](SKEPTIKAL_TECHIE.md#flash-next-t2) · [Measured results](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-v0.2.33-2026-12-17)

The new [engine build](https://github.com/LeoStehlik/skeptikal-strata/tree/b4bd0fcae4d0f794a1887889ebec1cac7da0a0e9) runs two passes with the same Fateev adapter, DFlash2 window eight and draft confidence 0.35. The 24 focused tests and both reference probes passed. [Three serving changes](SKEPTIKAL_TECHIE.md#agent-turns) apply to this profile and Qwen4. Use a separate spill directory when upgrading. The package is text-only. Tiercel also has the optional vision files.

On the live service, the test called a mock dispatch tool with a string, a number and a Boolean. After the tool returned, the server reused **5,915 of 5,962 tokens**. Reading the remaining 47 and answering `38` took **1.0225 s**. That is one successful follow-up. We only ran the enabled versus disabled comparison on Qwen4.

We also found a difference in the old download. It set `STRATA_GDN_CHUNKED=1` even though Tiercel cleared the setting. The new archive leaves it unset to match the tested service.

## Previous v0.2.32 baseline

Skeptikal Techie (Leo) · 15 December 2026 · Linux x86-64 · Ryzen AI Max+ 395 · Radeon 8060S (`gfx1151`)

Branch `tiercel/flash-next-0.2.32` starts at [v0.2.32, 5b5df5c20](https://github.com/Niko1221/Strata/tree/5b5df5c206da229f3b68069034b8f85d7eff482b). Both executables identify as `strata 0.1.81`. The [Skeptikal Techie v0.2.32 release](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.32-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md) packages the two-pass executable at `40a9f8be2`. The baseline remains a source build. The [v0.2.27 guide](TIERCEL_FLASH_NEXT_0.2.27.md) records the previous artifacts and adapter checksums.

## Eight upstream changes

| PR | Reviewed head | Effect on Tiercel |
| --- | --- | --- |
| [#8740](https://github.com/Niko1221/Strata/pull/8740) | `b1ace7758d` | Keeps the integrated GPU memory limit when the native pack prices individual expert slots. Automatic sizing accounts for 2,560 MiB of late allocations by default and retains the release’s expert count bound. An explicit slot count bypasses auto sizing. |
| [#9095](https://github.com/Niko1221/Strata/pull/9095) | `6815642615` | Shares a redundant activation buffer during two-pass prefill and verification. Three-pass single-coda runs keep their separate first-pass buffer. |
| [#9583](https://github.com/Niko1221/Strata/pull/9583) | `b340effa6f` | Compiles long-context selection on Wave32 HIP. Opt in with `STRATA_SELECT_LONG=1`. The default threshold is 65,536 cells. |
| [#9686](https://github.com/Niko1221/Strata/pull/9686) | `dee27396e5` | Already in the release. Set `STRATA_HIP_MMVQ_IL=1` to test the alternative HIP quantized matrix kernel. |
| [#9798](https://github.com/Niko1221/Strata/pull/9798) | `339a659707` | Reads whole layers on eligible cold starts. Unsupported region reads fall back to individual blobs. The gain depends on the source layout and I/O path. |
| [#9703](https://github.com/Niko1221/Strata/pull/9703) | `9578053416` | Stages metadata before evicting cached conversations. Includes prerequisite [#9486](https://github.com/Niko1221/Strata/pull/9486) at `c421bea5d7`. |
| [#8512](https://github.com/Niko1221/Strata/pull/8512) | `a60be6d0a9` | Adds a SHA-256 deployment manifest, persistent prefix lookup and streaming NVMe reads. Persistence requires `--conversation-spill-persist` and an enabled SSD tier. |
| [#9521](https://github.com/Niko1221/Strata/pull/9521) | `c92e2bbcda` | Replaces the old #7346 backport. With `STRATA_SPILL_STREAM=1`, eligible snapshots that cannot park in RAM can stream directly to SSD. |

## Local changes retained

- The HIP port uses hipBLAS for the adapter’s FP32 multiplies and reads the [6dd1db3 weights and JSON](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/6dd1db3e9e66ae80e29cfc816f604cc0960e0cec). The adapter identity, pass count and LoopCD settings separate saved sessions. Disk lookup and direct spill preserve the pass key.
- The [four Control presets](LOOPED_ADAPTER.md#select-a-pass-count-by-api-model-id-on-tiercel) retain serialized switching and strip loop flags on the one-pass presets. The three December 11 backports retain tool schemas for prefix reuse (#7546), protect shared roots (#3517) and discard superseded tails (#7858).
- With all slots pinned, the newest shared prefix and any borrowed entry stay protected. Older pinned entries remain eligible for eviction after unpinned entries (#7382).
- GCC 15.2 Release exposed a failure during deque growth when injecting an allocation failure. The two metadata vectors now use nonthrowing moves for the entries, preserving ownership of K/V buffers. Failure tests check the old entries, their order, counters and the retry payload.

## Reproduce the build

Use ROCm 7.14.1, CMake, Ninja, a C++20 compiler and development libraries for OpenSSL and liburing. Set `ROCM_PATH` to the SDK root and `LD_LIBRARY_PATH` to the matching HIP runtime. The [previous guide](TIERCEL_FLASH_NEXT_0.2.27.md#runtime-and-weights) pins the Halo runtime used for these tests. The build script checks for both NVMe feature definitions. For an unpacked liburing development package pass `-DSTRATA_URING_INCLUDE=...` and `-DSTRATA_URING_LIBRARY=.../liburing.a` after the build directory.

```sh
tools/tiercel/build-hip.sh baseline build-baseline
tools/tiercel/build-hip.sh loop build-loop
tools/tiercel/adapter-parity.sh build-loop /path/to/ckpt_final.safetensors
```

The baseline compiles the loop out. Use the loop executable with `--loop-adapter PATH --loop-passes 2` for the coding preset. Use the matching Control checkout and give this build a separate spill root. Keep the existing binaries, configuration and spill directory intact for rollback.

## Evidence and limits

- Both builds exercise `--version` and `--help`. The latter crashed on the original release format string because the literal percent in the deterministic decoding note was unescaped. The build script checks the displayed text.
- CPU CTest passed 220 cases and skipped three (`io_priority_test`, `expert_parity`, `pool_test`). Targeted HIP CTest passed 23 baseline and 24 loop tests, including async snapshot races on the single GPU. The two-card scenario is untested.
- With the regular HIP scorer, the long-context selection tests matched for all 172 synthetic cases at each of two top-k launch configurations, up to 524,288 cells. **Leave `STRATA_SCORES_DX` unset.** Forcing `STRATA_SCORES_DX=1` on gfx1151 produced small FP32 differences in all 35 score cases. The 137 top-k fixtures use independent inputs and passed. This does not establish that the differing scores preserve chosen IDs on a real model. To reproduce, run `STRATA_SCORES_DX=1 STRATA_TOPK_MULTI=1 build-loop/hip_select_long_parity`.
- Cache publication exercised 5,592 cases in each build, including 80 injected allocation failures. The looped SSD suite checks direct writes, a restart with matching stock and looped prompts, and a different deployment manifest.
- The stock HIP copy test charged 145,492 KiB to the first copy. A separate raw HIP probe measured 145,480 KiB on first stream creation. The test now creates an independent stream as the engine does before restore, then measures the first conversation stream and event with an empty pool. That cost 24 KiB. The original 16 MiB bound stays in place.
- The adapter probes use fixed inputs with one and sixteen rows. Both the mixer output (4,177,920 bytes) and all 210 two-pass and 350 three-pass LoRA hooks (98,355,200 bytes) matched v0.2.27 byte for byte. The script pins both SHA-256 digests.
- The 28 added Control tests and 80 configuration snapshots passed. The host suite hit timeouts during the first parallel run. Rerunning with `npm run test -- --test-concurrency=5` passed 2,686 with 150 skips. Four Python Terminal failures reproduced on unmodified v0.2.32 on this host, covering simulated CUDA drafting, HIP package discovery, custom Inkling drafting and an installer source assertion. A fifth tools test expects distinct machine code in /bin/ls and /bin/cat. Tiercel supplies identical binaries. The same check identifies the code difference between the two Flash-Next executables and matches an extracted copy of the loop engine.

## Live verification on 16 December

The two-pass build loaded all 210 adapter hooks, used the tuned DFlash2 selector and filled 22,931 expert slots on a restart in 96.9 s. An authenticated arithmetic check returned 1,141. The host wrote 1.60 GiB to swap across that restart interval. Other processes were running, so this observation cannot attribute memory growth to an engine.

The [Qwen4 comparison and machine-level measurements](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-gfx1151-2026-12-16) explain the subsequent switch to Qwen4 for interactive use. Flash-Next T2 remains our coding option. A matched full-model performance rerun for Flash-Next on v0.2.32 is outstanding. The earlier coding scores belong to the configurations recorded in the [coding comparison](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff).
