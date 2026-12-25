# Qwen R2 on the Radeon 8060S

These measurements and archive checks cover the original R2 pair. [Qwen4 R2.1](STRIX_MAINTENANCE.md) keeps the measured Qwen4 executable and updates the server. Flash-Next remains on R2.

Skeptikal Strata on Linux, AMD Strix Halo gfx1151, 40 compute units, 128 GB shared memory, ROCm 7.14.1. The base is Strata v0.2.34. The [build guide](SKEPTIKAL_TECHIE.md#what-changed-in-qwen-r2) lists the separate controls for the two Qwen profiles.

We fixed the Flash-Next two-pass adapter and checked all 210 pairs of factors on the GPU. The layouts tied on twelve short prompts. For Qwen4 the two projections saved 38.7% at 4,096 rows. In a [test through the package](#repeat-through-the-qwen4-package), the full set of 15 requests went from 200.72 to 192.81 seconds on average, saving 3.9%. The [direct worker run](#qwen4-source-reads) used a different memory setting and saved 5.5%. [Download the Qwen R2 packages](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2). The original v0.2.34 release predates these changes.

## Flash-Next head order

A value head in the adapter has to affect the same recurrent state as that head in the base model. The adapter numbers three values for each of 16 keys in turn. The model stores the first value of every key, then the second set of 16, then the third. The old loader left the two orders different. Head 1 therefore reached slot 1 when it belonged in slot 16. Of the 48 indices, only 0 and 47 map to themselves.

The loader moves only the affected rows or columns of the small LoRA factors. An independent comparison against the real two-pass adapter checked 17,918,976 floats in 210 pairs per layout. Tiling changed the expected 90 pairs. The other 120 stayed identical. Loading with no override agreed with explicit tiled order. The legacy setting reproduced the original factors.

The legacy adapter fingerprint is `99fbc90ba0393e75`. Tiling gives `6b816b73b255246a` with the same files. We saved a legacy session, rejected it with the corrected loader and restored it under the legacy setting. A second process restored the corrected session and reused 61 tokens. The one-pass control matched for 34 generated IDs. In a 34-token two-pass probe the corrected build began with a space, so it reached the cap one digit earlier. Both builds gave the same complete squares. A separate 72-token probe also diverged between the old build and the new build in legacy mode after 39 matching IDs. The legacy control reproduces the layout, with no promise of identical transcripts across builds.

The [upstream layout description](https://github.com/Niko1221/Strata/blob/v0.2.37/docs/LOOPED_ADAPTER.md#gdn-value-head-order) and the [five-factor unit test](../engine/src/kernels/loop_adapter_test.cpp) specify the mapping. The adapter file itself needs no conversion. Do not mix the two session formats.

For one earlier check we simulated the recurrent block at layer 16 on three 12-row inputs, using NumPy seeds 0, 17 and 1214. With the same GGUF base weights on both sides, the median relative L2 distance to the key-major reference fell from 3.291% to about 1 × 10⁻¹⁵. Against the higher-precision base weights, 1.37% remained. This compares a layer to a reference calculation. It leaves the model's task accuracy an open question.

On the same pinned binary the legacy and tiled layouts both got 9 of 12 [short questions](bench-results/2026-12-22-qwen-r2-gfx1151/checks.json) right. Every output matched, 52 generated IDs per layout. The questions closed the thinking block in the input and capped each answer at 20 tokens. We normalised case, spacing and backticks before exact comparison.

Both missed the cache hit count for A B C D A with one active and two parked sessions, the effect of regrouping partial updates to the same primary key, and the number of Sunday openings in a 17-month calendar. The result gives no evidence that earlier coding scores went up or down. Longer tasks need a separate comparison.

## Decode measurements

The [multi-workgroup selector](https://github.com/Niko1221/Strata/pull/9583) was already present. The two profiles now enable it for decode windows reaching 65,536 cells on Qwen4 and 131,072 on Flash-Next. We backported [Wave32 attention](https://github.com/Niko1221/Strata/pull/9519) for INT8 KV on HIP. Switching it off restores the previous path, including Flash-Next's LANECELL preference.

The table reports median GPU event times in microseconds with automatic workgroup counts on the pinned builds. Top-k selection uses 4 queries at 131,072 cells. Attention uses 4 queries over a selected width of 2,051. For each selector arm we measured 10 alternating samples of 20 calls. For attention we measured two processes in each arm, with 10 samples per process and 40 calls per sample. We reversed the process order between models. The repetitions reduce timing noise. Each measurement still covers a single GPU operation.

| Test | Control µs | Candidate µs | Time saved |
|---|---:|---:|---:|
| Qwen4 long selection | 55.194 | 31.590 | 42.8% |
| Flash-Next long selection | 56.673 | 31.132 | 45.1% |
| Qwen4 attention | 124.537 | 94.504 | 24.1% |
| Flash-Next attention | 109.902 | 106.037 | 3.5% |

With eight queries the default selector can cost more. The Qwen4 median at 65,536 rose from 39.64 to 46.84 µs. At 131,072 it rose from 55.97 to 56.44 µs. A separate 16-workgroup run improved the eight-query medians at both lengths on both models. See the [complete grid](bench-results/2026-12-22-qwen-r2-gfx1151/gpu.json) for all measurements. One query width cannot stand in for mixed traffic.

### Selecting the workgroup count

The four-query Flash-Next timing above uses the automatic count as a reference. The Flash-Next profile instead sets `STRATA_TOPK_MULTI_N=16`. That setting took 32.828 µs against its own 54.370 µs control at four queries, saving 39.6%. At eight queries the new pair took 38.597 against 63.496 µs, a 39.2% saving. Automatic sizing saved 17.5% at eight. A trace of a saved 131K return showed eight queries in 144 of 192 observed top-k output launches on Flash-Next. The other launches had one, three or four. Qwen4 used one, three or five. It keeps automatic sizing because the advantage of 16 at 131K was small and reversed at 262K on that mix.

| Selection, 131K | Regular selector | Automatic, 32 workgroups | Fixed, 16 workgroups |
|---|---:|---:|---:|
| Qwen4 mix | 52.58 µs | 34.18 µs | 33.33 µs |
| Flash-Next mix | 57.79 µs | 49.76 µs | 40.36 µs |

These are estimates weighted by observed query counts. For each width multiply its median time by its launch count, sum and divide by the total launches. The expanded [width sweep](bench-results/2026-12-22-qwen-r2-gfx1151/windows.json) ran the same pinned GPU libraries with test drivers covering one to ten queries, selection lengths 65,536, 131,072 and 262,144, and attention widths 600 and 2,051. We tested fixed selector group counts 32, 16, 24, 20, 12 and 18, then reversed that order. Each group count contributes 20 samples per size and query count. The pooled control has 120. Attention used the same two-process-per-arm schedule as the original grid.

For Qwen4 we recorded launches on a cold 4K read followed by a 131K restore. A host counter and a ROCprofiler kernel trace agreed on all 1,744 selected launches and their grid sizes. The counter records direct launches and matching graph nodes on replay, excluding captures. On Flash-Next the ROCprofiler run stopped progressing during restore. We stopped that process and used the host counter alone. It recorded Wave32 and multi-workgroup top-k calls during a 131K return. The Flash-Next counts refer to calls submitted through HIP. Timing comes from separate device-event tests.

We repeated the 131K restore with the pinned Flash-Next binary and the final 16-group setting. The counter recorded 320 Wave32 attention and 192 top-k output calls. All 192 used a global X size of 4,096 instead of 8,192, with 256 lanes per block. The distribution of query counts and all 33 generated IDs were unchanged.

## Prefill measurements

The original four-column injection from [#10533](https://github.com/Niko1221/Strata/pull/10533) stays on in both timed paths. The only change is the 256-column down projection. It maps 8,192 BF16 inputs to 256 FP32 outputs. The two projections are timed together. There is no fused change to the reduction order.

The fast path follows the order of the tested rocBLAS implementation. Each successive group of 64 output columns starts 128 input features later and wraps at 8,192. Two adjacent workgroups share one stripe of weights. The last partial tile keeps all lanes at the barriers and discards writes past the last row. The [implementation](../engine/src/prefill/halo_down.inc) limits the path to one device family, library version, stride and three row counts.

The weight check covered both HC reads in each of 40 Qwen4 layers. We expanded Q8_0 blocks with their stored FP16 scales, rounded to BF16 and used fixed synthetic inputs. Each row count uses a distinct xorshift32 stream seeded with 4,913 plus the row count. The 80 weight pairs produced 191,547,200 FP32 values across the three shapes. Every bit matched. For timing we used pairs 0, 1, 38, 39, 40, 41, 78 and 79. Each pair gets 12 warm-up calls and ten alternating comparisons with five calls per event. The reported medians exclude first-use verification.

Continuous verification in the model covered a separate 272,343,040 down-projection values in 320 calls. This check compares real activations to the active library before consumption. The fixed-weight count above includes the four-column outputs, so the two totals measure different work.

| Rows | Exact injection + library down (ms) | Exact injection + exact down (ms) | Time saved | Independent repeat |
|---|---:|---:|---:|---:|
| 1,024 | 1.0168 | 0.8291 | 18.5% | 16.3% |
| 4,089 | 4.4981 | 2.7865 | 38.1% | 38.5% |
| 4,096 | 4.4627 | 2.7365 | 38.7% | 38.5% |

Each row compares the medians of 80 measurements per arm. The repeat used the same weight pairs with a clean build of the checked-in harness. The control already uses the exact four-column injection. This percentage applies only to the pair, which runs twice per layer. Attention, expert routing, other projections and the remaining parts of the request take additional time.

The injection safeguards from #10533 include device and library checks, aligned reads, capture handling and explicit HIP failure handling. Its focused parity check covered 403,584 FP32 results over 114 trials. Each kernel has separate switches and verification state. With default verification the first use of each eligible down shape runs outside capture. An arithmetic mismatch disables the affected kernel and recomputes through the normal path before consumption. HIP errors such as a failed launch are reported to the caller.

For the negative tests we compiled two lab binaries from private copies of the translation unit. Each flipped bit zero of FP32 output zero after the reduction, using the other projection unchanged. Both tests used 4,089 rows on the first eligible call. The down projection flagged one difference in 1,046,784 values. Injection flagged one in 16,356. Each worker disabled only the perturbed path. The other projection still ran and passed its checks. All 144 generated IDs over eight requests matched the clean control in each run. The two test mutations are absent from the source build and packages.

## Full worker returns

We replayed the same saved requests at 4,096, 65,536, 131,072 and 260,096 tokens. All four policies used the same worker within each model. We disabled both decode switches for the control, enabled each separately and enabled both together. The main four-way comparison used automatic workgroup counts. A fifth Flash-Next run used the pinned release binary and 16 workgroups. All five configurations returned the same 132 generated token IDs, including the final return with 260,100 tokens reused. Flash-Next kept corrected head order throughout. The Qwen4 run with both switches also enabled the new down path. The prefixes were already saved, so use the cold runs below for projection timing.

Qwen4 also changed the last question after each restore, so the four lengths produced eight responses. Every variant returned the same 156 IDs. The packaged Qwen4 launcher and the previous worker also matched those answers. On each edited branch the response was “PINE 813”. A stale continuation of the number sequence would have failed the check.

In separate cold trials Flash-Next at 131,072 matched across policies on the initial answer and the next turn, which reused 131,075 tokens. The input was a synthetic warehouse log. The workers used direct storage reads for expert weights with reduced expert-cache capacity so other services could stay up. These Flash-Next timings cannot predict latency on a dedicated machine. Several early runs stopped at the lab memory guard. We moved two large temporary states out of shared memory, verified their hashes and repeated the affected jobs. The four baseline Flash-Next returns span two processes, using the same build and flags, with the first two completed before the earlier interruption.

## Qwen4 source reads

Four processes ran in A1, B1, B2, A2 order on the pinned Qwen4 binary. A kept the library down projection and the previous selection and attention paths. B enabled all three changes. Both kept exact four-column injection. Each process saw 12 cold prompts containing excerpts from our prefill source and three returns to long prefixes. The first cold prompt of each process had 1,031 tokens. We verified zero reused tokens on each cold prompt.

The table reports median engine prefill time at each length. A positive saving means the candidate took less time. Prompt throughput divides the input length by that median. The tasks read a ticket number or continued a short number sequence. They do not measure free-form reasoning or sustained decode speed.

| Source tokens | Samples per setting | Control seconds | Candidate seconds | Time saved | Candidate tok/s |
|---:|---:|---:|---:|---:|---:|
| 1,031 | 2 | 0.868 | 0.852 | +1.8% | 1,210 |
| 4,096 | 12 | 2.640 | 2.492 | +5.6% | 1,644 |
| 8,192 | 4 | 5.008 | 4.730 | +5.6% | 1,732 |
| 65,536 | 4 | 40.557 | 38.061 | +6.2% | 1,722 |
| 131,072 | 2 | 84.104 | 79.586 | +5.4% | 1,647 |

For each run, the 12 cold prompts totalled 304,135 tokens. The mean sum of their prefill times went from 191.857 to 181.056 seconds (5.6% less), equivalent to 1,585 and 1,680 prompt tokens/s. This average weights long prompts more heavily. The full sequence took 196.285 and 185.451 seconds on average, saving 10.834 seconds (5.5%). All 15 answers were correct and all 240 generated IDs per run matched across the four runs.

| Run | Cold prefill total (s) | All 15 requests (s) | Peak GPU temperature (°C) |
|---|---:|---:|---:|
| A1 | 191.364 | 195.796 | 81 |
| B1 | 181.319 | 185.716 | 86 |
| B2 | 180.793 | 185.185 | 86 |
| A2 | 192.349 | 196.773 | 84 |

Elapsed time sums each native request from sending GEN through receiving DONE. It includes serialisation, the three follow-ups and generation. It excludes process startup, model loading and pauses between requests. These comparisons used one test worker at a time with the regular Glimmer and ACE Music processes still resident. The Qwen4 lab worker used the VRAM page-cache eviction hint while loading the weights. The recorded timings apply to this box and this prompt mix. Each model process verifies eligible shapes the first time they appear. There are only two first reads per arm.

The first 1,031-token read took 43 ms longer in the first pair and 75 ms less in the reverse pair. The sign changed. We cannot infer a short-read benefit from two pairs.

## Repeat through the Qwen4 package

A second four-process run used the actual packaged `start.py --stdio` launcher. It strips the lab page-cache hint. A used `--no-attn-v3 --no-select-long --hc-down library`. B used package defaults. The process order, hardware, model files, prompt IDs and requested output caps were the same as in the direct run. The two sets of results are kept separate.

| Source tokens | Samples per setting | Control seconds | Candidate seconds | Time saved | Candidate tok/s |
|---:|---:|---:|---:|---:|---:|
| 1,031 | 2 | 0.992 | 0.868 | +12.5% | 1,188 |
| 4,096 | 12 | 2.722 | 2.622 | +3.7% | 1,562 |
| 8,192 | 4 | 5.113 | 4.929 | +3.6% | 1,662 |
| 65,536 | 4 | 41.294 | 39.604 | +4.1% | 1,655 |
| 131,072 | 2 | 85.696 | 82.446 | +3.8% | 1,590 |

Mean prefill over the same 304,135 cold tokens went from 196.282 to 188.409 s (4.0% saved). Mean time for all 15 requests went from 200.716 to 192.814 s, saving 7.902 seconds per run (3.9%). All 240 generated token IDs in each run matched the direct controls. These are native worker timings. There was no HTTP or OpenClaw layer.

| Run | Cold prefill total (s) | All 15 requests (s) | Peak GPU temperature (°C) |
|---|---:|---:|---:|
| A1 | 195.909 | 200.347 | 85 |
| B1 | 188.357 | 192.757 | 84 |
| B2 | 188.462 | 192.871 | 84 |
| A2 | 196.655 | 201.085 | 84 |

Both Qwen4 candidate processes verified all three down shapes with zero mismatches. The older four-column kernel also passed its checks. With both packages and direct controls included, the verifier checks eight processes and 120 requests. It derives the expected answer tokens from the question as well as comparing the hashes. No process lost a projection to fallback. The two candidate package runs measured 0 MiB of swap growth. The two control runs saw 6 and 3 MiB. Available RAM stayed above 37 GiB in all four package runs. These are brief measurements on one machine.

## Evidence and offline verification

Run the [offline verifier](../tools/tiercel/qwen_r2_report.py) against the checked-in records with Python 3.10 or later. No weights or GPU are needed. Optionally add `--archives DIR` to check the archive digests, each internal checksum, both packaged recipes and the actual worker hashes.

```bash
python3 tools/tiercel/qwen_r2_report.py
python3 tools/tiercel/test_qwen_r2_report.py
python3 tools/tiercel/test_release.py
```

The [evidence index](bench-results/2026-12-22-qwen-r2-gfx1151/README.md) explains the six records. The engine is pinned at `027fa4393` and Control at `0eff505cf`. The two executable SHA-256 prefixes are `d71f9a5952a5` for Qwen4 and `bd978cd973f1` for Flash-Next. A shared version string cannot identify these builds.

The timed builds were local candidates. For publication we applied the Qwen changes to the public branch, leaving unreleased Glimmer work separate. Both freshly compiled executables matched the measured workers byte for byte. Each passed its hardware tests again, eight for Qwen4 and 26 for Flash-Next. In `gpu.json`, `archive` identifies the public download and `benchmark_archive` identifies the earlier local package. Only the documentation, source pins in BUILD.json and the internal checksum list changed. The source fixture for the replay is the same `prefill.cpp` file from the public history.

## Reproducing the checks

Use the [pinned build commands](SKEPTIKAL_TECHIE.md#build-from-source) first. Run the tests on an idle GPU. These checks use the device runtime in the build environment. A skipped GPU test does not qualify a new runtime.

```bash
tools/tiercel/adapter-parity.sh build-flash/out "$ADAPTER"
tools/tiercel/hc-pair.sh build-qwen4/out "$Q8_BACKBONE" >hc-results.txt
for b in build-qwen4/out build-flash/out
do
    unset STRATA_TOPK_MULTI STRATA_SCORES_DX STRATA_HALO_Q4 STRATA_ATTN_LANECELL STRATA_SELECT_WMMA STRATA_TOPK_MULTI_N
    export STRATA_SELECT_LONG=1
    if [[ $b == build-flash/out ]]; then
        export STRATA_ATTN_LANECELL=1 STRATA_SELECT_WMMA=1
        modes=(0 1 1 0)
    else
        export STRATA_HALO_Q4=1
        modes=(1 0 0 1)
    fi
    "$b/hip_select_long_parity" --bench
    STRATA_TOPK_MULTI_N=16 "$b/hip_select_long_parity" --bench
    for v3 in "${modes[@]}"
    do
        STRATA_ATTN_V3="$v3" "$b/hip_attn_v3_parity" --int8-windows --bench
    done
done
ctest --test-dir build-qwen4/out --output-on-failure -V -R '^hip_halo_(inject|down)_(parity|verify)$'
```

Set `Q8_BACKBONE` to the Q8_0 backbone GGUF. The pair test needs Python with NumPy and the ROCm development libraries. It reads the 80 projection pairs and compares the library alone, the current exact injection with the library down projection (arm 1) and the two exact kernels together (arm 2). A `check` line gives rows, pair index, arm and the number of differing values in each projection. An `ms` line gives rows, index within the eight timed pairs, trial, arm and milliseconds per pair. Compare median times for arms 1 and 2 at the same row count.

Set `ADAPTER` to the Fateev safetensors file with its JSON alongside. Run the controls with the same profile settings in each pair. The selection tool prints query count, context cells, trial, multi-workgroup flag and microseconds. The attention tool prints query count, selected width, trial and microseconds. The selection benchmark checks that the scratch buffer really changed. Both tools compare outputs before timing. The packaged launcher discards inherited engine switches. Use its explicit command-line options for whole requests.

### Repeat the source prompt or the two-pass probes

The [input generator](../tools/tiercel/qwen_r2_inputs.py) checks every tokenized request against its recorded SHA-256 before writing any commands. Use a source checkout with history through `4b1474617` and Python 3.10 or later. Set `TOKENIZER` to the matching directory with `vocab.json`, `merges.txt` and `token_type.json`. Set `ARCHIVE` to the extracted model package and use its absolute `args` paths from the [install guide](SKEPTIKAL_TECHIE.md). Run one worker at a time.

```bash
python3 tools/tiercel/qwen_r2_inputs.py q4 "$TOKENIZER" >source.in
run_source() {
    local label=$1
    shift
    python3 "$ARCHIVE/start.py" "${args[@]}" --stdio --state-dir "$PWD/state-$label" "$@" \
        <source.in >"$label.log" 2>"$label.err"
}
run_source A1 --no-select-long --no-attn-v3 --hc-down library
run_source B1
run_source B2
run_source A2 --no-select-long --no-attn-v3 --hc-down library
```

All four runs keep exact four-column injection. `T` lines record output token IDs. Each `DONE` line gives the generated count, prompt length, prefill milliseconds and decode milliseconds before the other counters. Check that the source prompts used no cached tokens. The three follow-ups use the same recorded first-turn answer in every run.

For Flash-Next, switch to its package, paths and tokenizer. Generate inputs with `python3 tools/tiercel/qwen_r2_inputs.py flash "$TOKENIZER" >flash.in`. Run the same `--stdio` command with fresh state directories, once with `--loop-vhead-order asis` and once with `--loop-vhead-order tiled`. Redirect `flash.in` to both workers. The input requests two passes, closes the thinking block and limits each response to 20 tokens. The generator reproduces the prompts. Expert residency and available memory will affect hardware timings.

### Repeat the long-context returns

Use the 262,144-token profile. The [input generator](../tools/tiercel/qwen_r2_inputs.py) can also prepare four named sessions and return to them in order. Pick an unused directory without spaces and allow 10 GiB of disk space per model. The first run creates a state for each prefix by extending the previous one. In Flash-Next keep tiled order for all these runs. Use the same `args` array as above and a separate state directory per process.

```bash
family=q4  # or flash with the corresponding package, tokenizer and model
sessions="$PWD/$family-saved"
python3 tools/tiercel/qwen_r2_inputs.py "$family" "$TOKENIZER" --prepare-contexts "$sessions" >prepare.in
python3 "$ARCHIVE/start.py" "${args[@]}" --stdio --state-dir "$PWD/$family-seed" \
    --no-select-long --no-attn-v3 <prepare.in >prepare.log 2>prepare.err
grep -E '^(SAVED|RESTORED|SERR)' prepare.log
python3 tools/tiercel/qwen_r2_inputs.py "$family" "$TOKENIZER" --replay-contexts "$sessions" >returns.in
run_returns() {
    local label=$1
    shift
    python3 "$ARCHIVE/start.py" "${args[@]}" --stdio --state-dir "$PWD/$family-$label" "$@" \
        <returns.in >"$family-$label.log" 2>"$family-$label.err"
}
run_returns control --no-select-long --no-attn-v3
run_returns selection --no-attn-v3
run_returns attention --no-select-long
run_returns both
```

Check for four successful saves, no session errors, and the same recorded seed outputs before comparing the four returns. The script uses the reference answer when assembling the next input. A divergent seed changes the restored state and invalidates the comparison. The Qwen4 sequence includes a second request editing the suffix at each length. These measurements exercise switch behaviour on a controlled prefix. They do not measure throughput under concurrent load.
