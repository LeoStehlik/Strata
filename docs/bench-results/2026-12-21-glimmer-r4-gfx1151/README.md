# Glimmer R4 on Strix Halo · fitting another conversation in memory

**21 December 2026 · Skeptikal Strata source candidate for the Radeon 8060S.** On a fixed 640 MiB cache, three 8,192-token conversations gave us **zero full returns out of six on R3 and all six on R4**. At a configured 262,144 tokens, the session itself needed **1.46 GB instead of 3.86 GB**. The weight files stayed the same.

This is a Glimmer-only change against the [R3 release](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3). We retained the Strata server, prompt format, sampler, image path and existing mixed-precision profile. We brought in [Francesco Moca’s Glimmer extension for Gufo v0.1.1](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/e88cc56961804482520df82a85ec7bebe83a6dea) and ported two changes from its runner into our own decoder. The [Gufo experiment log](https://github.com/franzmoca/muse-glimmer-gufo-extension/blob/v0.1.1/docs/models/muse-glimmer-1.5-30b/EXPERIMENTS.md) gives the original E numbers. All measurements below are ours.

## The cache result

| Allocation in bytes | R3 mixed | R4 mixed | Reduction |
| --- | ---: | ---: | ---: |
| Session configured for 262,144 tokens | 3,860,856,832 | 1,461,714,944 | 62.1% |
| Session configured for 131,072 tokens | 2,116,026,368 | 916,455,424 | 56.7% |
| One parked 8,192-token prompt | 256,824,576 | 181,851,392 | 29.2% |
| One parked 65,536-token prompt | 1,020,417,280 | 420,631,808 | 58.8% |
| One parked 96,682-token prompt | 1,435,157,416 | 550,323,752 | 61.7% |

`state_bytes` is the model’s session allocation. `cache_bytes` is memory charged to Strata for parked snapshots. The two measurements exclude weights and other runtime allocations. Do not add them up as a whole-machine RAM estimate.

Previously the global cache expanded the model’s four-bit keys and values to FP16. Gufo E18 retains their codes and group parameters. The 13 global layers now need 320 bytes per position per layer instead of 1,024, across two KV heads. The 39 sliding layers and the draft state stay in FP16. The mixed worker keeps up to 384 extra rows of history so it can move the precision boundary on a follow-up. The fixed cost of these windows explains the smaller percentage saving at 8K.

To make a capacity difference observable, we chose a budget between the sizes of three old and three new snapshots. We sent **ORANGE, PURPLE, YELLOW** in that order three times, using independent prompts of exactly 8,192 tokens, on one serving slot with GDSF and four parking slots. The first visits were cold. Identical replies on all nine requests gave 27 matching output IDs. All included the right project name.

| Six revisits combined | [R3](raw/pressure-r3.json) | [R4](raw/pressure-r4.json) |
| --- | ---: | ---: |
| Snapshots retained at the end | 2 | 3 |
| Evictions over the full rotation | 7 | 0 |
| Tokens read again | 49,152 | 0 |
| Time to first generated token, summed | 48.0426 s | 0.0299 s |
| Time through end of generation, summed | 48.5438 s | 0.5286 s |

**We also moved each build across its own cutoff.** At a fixed prompt length, divide the combined byte count of the three snapshots by 1,048,576 and round up. We tested the predicted budget and one MiB less in four independent processes. We held the model, prompts, slots and eviction policy constant.

| Worker | Three snapshots | Last miss | First full hit |
| --- | ---: | --- | --- |
| R3 | 770,473,728 bytes | [734 MiB, 0/6](raw/pressure-r3-734.json) | [735 MiB, 6/6](raw/pressure-r3-735.json) |
| R4 | 545,554,176 bytes | [520 MiB, 0/6](raw/pressure-r4-520.json) | [521 MiB, 6/6](raw/pressure-r4-521.json) |

At either cutoff all six revisits changed together because a two-entry cache evicted the next project on each turn. The byte difference equals 13 layers × 704 bytes × 8,192 positions × three prompts. The fixed-size part of each snapshot stayed the same. A larger budget can hold all three on R3 as well. Serial exact returns give no general estimate for Discord, unrelated users, growing prompts or concurrent generation.

## Reading the same source code

One Ryzen AI Max+ 395 with 128 GB, Linux x86-64, HIP gfx1151 and ROCm 7.14.1. We kept the normal services resident, ran one GPU test worker at a time and monitored for service activity, swap growth, memory pressure and heat. Repository checks also ran on the CPU. Each measurement used a new process, a short warm-up, one fresh read, one immediate repeat, an unrelated uncached question and a return. Within each length we ran **R3, R4, R4, R3**. Other tests ran between processes.

The input comes from [one frozen Strata revision](https://github.com/LeoStehlik/skeptikal-strata/tree/da0bdd2502ae83270b1314d207655244cebfbfae). Both builds used the same target and assistant, a 2,048-token chunk, one slot, 2 GiB conversation cache, greedy sampling, lookup off and a 128-token cap. Context was set to 262,144 for 8K and 131,072 otherwise. Read time includes the worker’s checkpoint save and excludes loading and generation. Rates are total tokens divided by total time, with two fresh reads per build.

| Fresh tokens | R3 read time | R4 read time | R3 tok/s | R4 tok/s | Change | Output IDs per answer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 8.291 s | 8.364 s | 988.00 | 979.41 | -0.87% | 128 |
| 65,536 | 77.210 s | 76.071 s | 848.80 | 861.51 | +1.50% | 109 |
| 96,682 | 126.699 s | 122.448 s | 763.08 | 789.58 | +3.47% | 108 |

| Prompt | R3 decode tok/s | R4 decode tok/s | R3 parked return | R4 parked return |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 50.18 | 50.27 | 8.60 ms | 6.90 ms |
| 65,536 | 29.09 | 30.20 | 35.75 ms | 22.75 ms |
| 96,682 | 28.48 | 29.92 | 49.25 ms | 31.05 ms |

Decode uses the generation phase of the two cold requests. Return time is the mean to the first generated token after the unrelated request. The [raw records](raw) include every timing, output count, prompt hash and sequence digest. R4 took 0.073 seconds longer to read 8K. It saved 1.14 seconds at 65,536 tokens and 4.25 seconds at 96,682. Small timing differences with two samples have low confidence. All cold answers, immediate repeats and parked returns matched by ID within each source length. This checks reproducibility, independent of how useful the answers were.

## What changed in the kernels

Five parts of the old prefill patch conflicted with the new model code, two in attention and three in packed GEMM. We kept our gfx1151 projection and mixed-activation paths, adapted the tail patch and retained Gufo’s packed global loader. CMake unpacks a revision-specific, SHA-256-checked archive and applies each patch with zero fuzz. The unchanged extract, the native prefill build, wave without tail pruning, the optional long-segment build and the complete candidate each passed their available native tests (11, 11, 12, 12 and 12).

The new long merge uses one wave per query head for 64 or more partials. Each lane handles four components. Only the maximum reduces across lanes. The denominator and each component accumulate in the original order. This path separates quantisation from the large merge. The smaller path can keep Gufo’s fused operation. We also clear empty partials before prefetch, share tile loads and skip unit rescaling.

We built the pre-wave kernel from the same upgraded sources as a second implementation for testing. **455 paired cases and 108,126,208 FP32 attention values matched byte for byte.** These are intermediate values. The test includes packed and FP16 layouts, tied scores, empty segments, ring wrap, dispatch boundaries and positions up to the end of a 262,144-token context. At 262K we exercised only the attention kernel.

| Packed global attention | Reference | Wave | Less time |
| --- | ---: | ---: | ---: |
| 1 row at 96,682 | 494.3 µs | 340.2 µs | 31.2% |
| 8 rows at 96,682 | 1,025.8 µs | 860.1 µs | 16.2% |
| 16 rows at 96,682 | 1,731.8 µs | 1,626.3 µs | 6.1% |
| 2,048 rows at 65,536 | 83,948.5 µs | 77,171.7 µs | 8.1% |

Each time is a mean of ten HIP event measurements with alternating order. [All 15 shapes](raw/wave.json) include both short and long cases. The reference is Gufo 0.1.1 plus our earlier patches before this wave patch. These timings isolate one attention call. The [mixed](raw/isa-mixed.json) and [native](raw/isa-native.json) executable audits covered 53 and 48 kernels across seven images each, with no reported register spills, private segment allocations, dynamic stacks or explicit scratch instructions.

### A faster option we held back

Gufo E14 groups long global attention into 1,024 keys instead of 256 beyond 8,192. [One 65,536-token experiment](raw/gufo-64k.json) reached 38.22 tok/s during generation. The greedy reply had 110 tokens and a different hash from the 109-token control. Changing the reduction grouping changes floating-point order. The test establishes different output without grading which answer was better. We preserved the 256-key groups in the packaged profile and left `STRATA_MUSE_LONG_SEGMENTS=ON` as a separate build experiment.

## Numerical checks

[Gufo #5](https://github.com/franzmoca/muse-glimmer-gufo-extension/pull/5) guards nearly constant KV groups, non-finite draft scores and invalid packed weight parameters. We added an independent HIP check where a single position and a zero gate should yield half the input value. Removing the guard from a disposable build caused the case to fail on the magnitude of the result. Both layouts passed with the guard present.

| Check | Result and scope |
| --- | --- |
| [Intermediate builds](raw/intermediate.json) | Six prompts and 672 output IDs matched at each development stage. |
| [Native output scores](raw/numerics.json) | All 357,827,008 FP32 scores matched across R3 and R4 at 16 prefill widths between 16 and 2,048. This counts repeated inputs. |
| Verification widths | On 64 positions, all 12,931,072 scores per implementation matched across releases. Widths 1, 2, 5, 13 and 16, with and without the assistant, agreed on GPU. |
| CPU versus GPU | Both revisions agreed on the top token at 55 of 64 positions. The same nine disagreements were present in R3. |
| Tail pruning | At 2,048 plus 127, 128, 129, 1,993 or 2,048 more tokens, full and pruned score and cache digests matched within each build. Packed cache bytes differ across builds by design. |
| Direct answers | Mixed matched all 24 R3 mixed sequences (78 generated IDs). Native matched all 24 R3 native sequences (79 IDs). Each scored 14/24. |
| Restored extensions | Eight per worker matched a fresh read of the entire extended prompt. Reuse ranges from a full hit to a deliberate cold restart at the 511-to-512 boundary in mixed mode. |

The [R3 mixed versus native differences](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3/docs/bench-results/2026-12-20-glimmer-split-gfx1151/precision) still matter. The comparisons above hold precision fixed. They do not establish higher reasoning accuracy, bit parity across precision choices or a fix for any individual chat response.

## Decoding and editing

The decoder now reads verified logits in place and retains only the last committed row. With a full 16-row batch that removes up to 15 copies of an 808,192-byte row. We check the cursor, token history, terminal tokens, rejection and penalties. No separate end-to-end speed claim is assigned to this change.

`--prompt-lookup` tries to draft text already present in the request. With DFlash-2 or sampling it needs an exact 24-token match, otherwise 12. Proposals stop at control IDs and always go through target verification. A fresh index is built for each request. The worker skips constrained headers and images. `dflash2=0` disables speculation for that request. The lookup counters are included in the total draft counters.

On a direct file rewrite we measured 192.20 → 212.99 tok/s for generation with lookup off and on. There were 1,440 accepted lookup tokens out of 1,440 offers over the four lookup-enabled edit requests. Unrelated code measured 47.42 → 47.47 tok/s and prose measured 23.30 → 23.31 tok/s. All four runs used the same six prompts and settings with lookup off, on, on and off, including greedy and seeded sampling. All 1,600 generated IDs per run matched. The file edit has a 512-token generation cap, so treat this as throughput evidence. We measured a complete write separately below.

A separate decode-stop test interrupted a request, changed the requested edit and switched between the two cached branches. The four completed responses matched across [lookup off](raw/check-branch-base.json), [lookup on](raw/check-branch-on.json) and [lookup without the assistant](raw/check-branch-solo.json), 1,536 IDs per configuration. An in-flight batch can pass the stop point. We sent STOP at 64 and observed 64, 64 and 76 emitted tokens respectively. We excluded that partial response from comparisons.

### Does the gain survive OpenCode?

We launched the same OpenCode 2.3.2 client in an isolated environment for each trial, with a new workspace and configuration, an authenticated connection to the mixed worker, a 131,072-token context, DFlash-2, xhigh reasoning and temperature zero. The timing covers the client run after the server is ready. Each trial read `inventory.py` and wrote `renamed.py`. We compared bytes, including whitespace and the final newline, and checked that the original file was unchanged with no extra files. [Exact prompt](opencode/prompt.txt) · [Short lines](opencode/short.txt) · [Long lines](opencode/long.txt).

| File | Order | Lookup off | Lookup on | Lookup accepted/offered in write with lookup on | Correct files |
| --- | --- | ---: | ---: | ---: | ---: |
| 109 lines | Off, on, on, off | 31.786 s mean | 31.660 s mean | 0/0 both times | 4/4 |
| 39 lines, longer docstrings | On, off | 29.761 s | 30.512 s | 44/180 | 2/2 |

The [second short-line pair](raw/oc2-on.json) exposed the difference. Comparing tokenized file text with the intended output, the longest exact run fell from 415 to 10 when we used the numbered text returned by the read tool. That is below the 24-token minimum. A separate 656-token request accepted 47 of 57 proposals, which would make an aggregate count misleading. [Longer lines](raw/longlines-on.json) raised the longest numbered match to 35 tokens. They also changed the file content. The write now used lookup, but the client took longer on this single pair. We left the feature **off by default**.

### Serving checks

Each worker matched a separate target-only process on 576 generated IDs across six greedy and seeded cases. A second check confirmed that cancelling during prefill left the parked prompt usable. The [13 mixed](raw/http-mixed.json) and [16 native](raw/http-native.json) authenticated requests covered streaming, forced and automatic tool calls, the Messages API, long conversations and native-only image inputs. These were isolated test servers. No production chats entered the benchmark.

The mixed worker read two 19,090-token prompts, then returned to each with every prompt token cached. First visible content took 7.211 s and 4.846 s on those returns. A follow-up used 19,090 cached tokens out of 19,120 and generated 1,034 tokens including reasoning before finishing. First visible text took 27.677 s. A restored prompt can still require substantial generation.

## Reproduce the checks

For offline verification use Python 3 from the repository root. Add `--package` only from the extracted dual-worker archive. This also verifies both packaged executables against the recorded SHA-256 values and checks model revision, reduction grouping and profile metadata.

```bash
python3 -ISB tools/tiercel/glimmer_report.py
```

For new measurements use the [Glimmer build guide](../../MUSE_GLIMMER.md) in a checkout with the full Git history, the official weights and the assistant. Set `WEIGHTS` to their parent and `R3_MIXED` to the mixed binary from the R3 archive. Keep the GPU idle. The full model diagnostics require substantial available RAM. Use a new output directory and do not run the workers concurrently.

```bash
set -euo pipefail
proof=docs/bench-results/2026-12-21-glimmer-r4-gfx1151
mixed=build-glimmer/strata-muse-glimmer-a4-lab
native=build-glimmer/strata-muse-glimmer
bin=build-glimmer/src/muse_glimmer
measurements=$(mktemp -d)
models=(--model "$WEIGHTS/INT4" --draft "$WEIGHTS/INT4-assistant")
replay=(python tools/tiercel/glimmer_replay_check.py "${models[@]}")
git cat-file -e da0bdd2502ae83270b1314d207655244cebfbfae^{commit}
cmake --build build-glimmer --parallel 4 --target \
  strata-muse-glimmer-a4-lab muse_wave_test muse_numerics muse_prefill_scores
ctest --test-dir build-glimmer --no-tests=error --output-on-failure
"$bin/muse_wave_test" --bench
OMP_NUM_THREADS=3 "$bin/muse_numerics" "$WEIGHTS/INT4" "$WEIGHTS/INT4-assistant" \
  "$proof/inputs/decode.ids"
"$bin/muse_prefill_scores" "$WEIGHTS/INT4" "$WEIGHTS/INT4-assistant" \
  "$proof/inputs/prefill.ids" --check-tail
"${replay[@]}" --suite pressure --exe "$R3_MIXED" --out "$measurements/pressure-r3.json"
"${replay[@]}" --suite pressure --exe "$mixed" --out "$measurements/pressure-r4.json" \
  --reference "$measurements/pressure-r3.json"
for trial in r3-735 r4-520 r4-521 r3-734; do
  exe=$mixed
  if [[ $trial == r3-* ]]; then exe=$R3_MIXED; fi
  "${replay[@]}" --suite pressure --pressure-mib "${trial#*-}" --exe "$exe" \
    --reference "$measurements/pressure-r3.json" --out "$measurements/pressure-$trial.json"
done
for n in 8192 65536 96682; do
  ctx=131072
  if [[ $n == 8192 ]]; then ctx=262144; fi
  ref=()
  for trial in a-r3 b-r4 c-r4 d-r3; do
    exe=$mixed
    if [[ $trial == *-r3 ]]; then exe=$R3_MIXED; fi
    "${replay[@]}" --suite source --size "$n" --context "$ctx" --exe "$exe" \
      --out "$measurements/src-$n-$trial.json" "${ref[@]}"
    ref=(--reference "$measurements/src-$n-a-r3.json")
  done
done
for suite in lookup branch; do
  "${replay[@]}" --suite "$suite" --exe "$mixed" --out "$measurements/$suite-off.json"
  "${replay[@]}" --suite "$suite" --exe "$mixed" --prompt-lookup \
    --reference "$measurements/$suite-off.json" --out "$measurements/$suite-on.json"
done
for mode in direct resume; do
  python tools/tiercel/glimmer_a4_check.py "${models[@]}" --exe "$mixed" --profile all \
    --mode "$mode" --out "$measurements/mixed-$mode.json"
  python tools/tiercel/glimmer_a4_check.py "${models[@]}" --exe "$native" \
    --mode "$mode" --out "$measurements/native-$mode.json"
done
```

For the second edit pair repeat the two lookup invocations in reverse order with new output names. For the no-assistant branch case omit `--draft` and retain `--prompt-lookup`. To repeat the OpenCode test, put a single fixture in a new directory as `inventory.py`, start a clean client with the [recorded request settings](raw/oc2-on.json) and supply `opencode/prompt.txt`. Compare the output to the original with only `process_item_08` replaced by `calculate`.

### How to read the evidence

[Worker identities](raw/workers.json) are SHA-256 digests of linked executables. R3 was rebuilt with the score-digest diagnostic added to the separate test program only. Both rebuilt R3 workers matched the downloaded release. Both R4 executables matched across two separate builds. [Build switches and CTest cases](raw/configurations.json) record the actual combinations. The [score inputs](inputs) are integer token IDs. Digests of ID sequences use little-endian uint32, FP32 scores use native little-endian bytes. The 64-token input comes from the built-in code, maths and prose prompts joined by spaces. The 256-token input is the half-open slice 500–756 of the 8,192-token source prompt. Numeric probes use native activations. Repeated inputs are intentional controls.

The direct-answer fixtures force an answer header. The API and OpenCode trials use the normal reasoning path. The earlier blind review and coding scores belong to other builds. No blind review, large-scale accuracy study, live Discord timing or long-duration memory soak was run for R4.
