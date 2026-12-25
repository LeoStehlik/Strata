# Muse Glimmer 1.5 R5 on Strix Halo

**Historical experiment.** Use the [R5.1 checkout](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1) to reproduce the mixed worker. R5.2 retired that build target.

**On the same 96,682-token input, the mixed worker saved 2.41 seconds on the cold read.** The R4 mean was 122.07 seconds. R5 took 119.67 seconds. Both generated at 29.97 tokens per second on that request. The practical gain is a shorter wait for a long new prompt.

This is a local Linux candidate for the Radeon 8060S (gfx1151), based on Skeptikal Strata v0.2.34 and [Gufo 0.1.1](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/e88cc56961804482520df82a85ec7bebe83a6dea). [Build instructions](../../MUSE_GLIMMER.md#build-from-source) · [R4 baseline](../2026-12-21-glimmer-r4-gfx1151/README.md) · [Measurements](raw) · [Offline verifier](../../../tools/tiercel/glimmer_r5_report.py)

## What changes

If a long prompt has 2,048 new rows, each attention workgroup needs many of the same keys and values. R4 unpacked the four-bit global cache repeatedly as different groups read those tiles. R5 expands each eligible tile once per layer and prefill batch. It can reuse the space for partial reductions because the short and long paths cannot run at the same time within that batch. The stored cache, prompt checkpoints and memory allocation stay the same.

The [staging patch](../../../engine/src/muse_glimmer/gfx1151-stage.patch) requires the global packed layout, two KV heads, 1,024 to 2,048 new rows, a contiguous logical prefix in the ring and enough aligned space for both arrays. A missing or short buffer, a window or ring wrap, a smaller batch or an out-of-range position leaves the prior path in use. The original FP32 add, multiply, saturation, half conversion and attention summation order are preserved. The 39 sliding-window layers keep their usual half-precision cache.

The [mixed encoder](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1/engine/src/muse_glimmer/a4/split.hip.hpp) uses a pair of 16-bit integers per lane to find the positive and negative extrema in a single reduction. Its inputs are signed bytes, so their magnitude divided by 130 cannot raise the original minimum step above one. The final division and rounding still happen in the original order. Both nibbles come from the same rounded integer. Protected channels fetch their high nibble with one wave shuffle. The matrix multiplication itself is unchanged.

This is why the integer precision label needs a qualifier. The mixed worker uses real AMD INT4 matrix instructions on eligible projection tiles, with 32 of 256 activation channels given an extra nibble. The native worker uses eight-bit activations with the same four-bit weights. Both use the native path for the prompt tail and generation. Global attention unpacks four-bit storage into FP16 values for multiplication with FP32 accumulation.

## Prompt processing

| Precision | Prompt tokens | R4 tok/s | R5 tok/s | Throughput change | Mean cold read | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 8,192 | 993.42 | 1,005.94 | +1.26% | 8.246 → 8.144 s | 50.52 → 50.61 |
| Mixed | 65,536 | 862.65 | 881.80 | +2.22% | 75.971 → 74.321 s | 30.21 → 30.21 |
| Mixed | 96,682 | 792.01 | 807.94 | +2.01% | 122.072 → 119.665 s | 29.97 → 29.97 |
| Native | 8,192 | 743.03 | 745.45 | +0.33% | 11.025 → 10.989 s | 55.56 → 55.48 |
| Native | 65,536 | 643.57 | 651.31 | +1.20% | 101.832 → 100.622 s | 31.11 → 31.09 |

For each main comparison we loaded four fresh workers in R4, R5, R5, R4 order. We gave each a short warm-up, then an uncached read of [a fixed source revision](https://github.com/LeoStehlik/skeptikal-strata/tree/da0bdd2502ae83270b1314d207655244cebfbfae), a repeat, a different request and a parked return. The main rate divides the total fresh tokens by the total prompt-processing time. It excludes worker startup, calibration, answer generation and client-visible delays. Each clock is from the worker. The 8K runs used a 262,144-token context. The 64K and 96,682-token runs used 131,072. DFlash-2 was enabled, prompt lookup was off, temperature was zero and the global reduction stayed at 256 keys. The service had one slot.

**8K needed a second look.** During an initial run a build overlapped part of the series. One R5 read fell to 896.36 tok/s. That entire series is under `raw/exploratory-8192-*`. It averaged 988.87 tok/s on R4 and 949.34 on R5. The overlap is a possible explanation. The clean series above isolated the GPU jobs and included all four workers. A separate R5, R4, R4, R5 run made six uncached reads in each process, limiting each answer to 16 tokens. Across 12 reads per build, throughput went from 1,032.03 to 1,042.41 tok/s (+1.01%). Individual reads ranged from 1,001.03 to 1,040.42 on R4 and from 1,011.53 to 1,052.63 on R5.

**Which change helps?** With just KV staging, two 65,536-token reads per build went from 76.392 to 75.266 seconds (+1.50% throughput). With just the encoder, a separate pair went from 76.137 to 75.618 seconds (+0.69%). Each comparison has its own R4 controls. The gains cannot simply be added.

## Reading to the end of the context

Both builds returned **6/6 in order**, twice each from cold and again on every parked return. R4 took 474.71 and 472.56 seconds. R5 took 460.15 and 459.77 seconds. The average fell from **473.63 to 459.96 seconds** (13.67 seconds saved). Throughput went from 550.33 to 566.69 tok/s (+2.97%). Each answer was only 18 tokens including the stop token.

All four returns reused 260,656 tokens. Each snapshot occupied 1,233,111,488 bytes (1176.0 MiB). Parked returns took 68.1 to 72.4 ms to the first generated token at the worker. That clock excludes time in a client, API queue or reasoning display.

The [retrieval harness](../../../tools/tiercel/glimmer_replay_check.py) embeds six fictitious six-digit observatory records at 1%, 20%, 40%, 60%, 80% and 98% of a 260,656-token prompt. The text between them comes from the same pinned source tree. The final question permutes the station names. Each number must appear in the requested position. We issue a different request before returning to the long conversation. This exercises the 262,144-token profile in isolation. It says little about a day's worth of changing tool definitions, compactions or Discord traffic.

## Where the GPU spends its time

The GPU traces show where a future change in arithmetic might matter. The percentages are shares of summed GPU kernel time for one uncached source prefill per row. The global column includes the new tile conversion and any fallback work. The rest includes W4A8 layers, activations, normalisation and the final prompt rows. These percentages exclude calibration, client time and gaps between GPU kernels.

| Build | Prompt tokens | INT4 matrix products | Activation encoding | Global attention | Sliding attention |
| --- | ---: | ---: | ---: | ---: | ---: |
| R4 | 8,192 | 76.43% | 3.29% | 3.17% | 4.52% |
| R5 | 8,192 | 77.11% | 2.69% | 2.93% | 4.55% |
| R4 | 65,536 | 65.01% | 2.82% | 19.63% | 4.26% |
| R5 | 65,536 | 66.26% | 2.34% | 18.62% | 4.36% |

Of 13 global layers, 12 use the staging kernel on each eligible batch in this trace. The last layer computes just 32 queries and the final native batch has 256 rows. Both take the original path. That gives 48 staging calls at 8,192 tokens and 384 at 65,536.

The [trace reader](../../../tools/tiercel/glimmer_trace.py) checks for one calibration, the expected prompt batches, the native tail and a single non-overlapping queue. The [summaries](raw) record call counts and nanoseconds by kernel. Profiling adds overhead. Use the independent timing runs above for speed comparisons.

## How we checked the maths

The [attention test](../../../engine/src/muse_glimmer/wave_test.cpp) builds an extra copy of the exact R4 HIP code captured immediately before the staging patch. The existing pre-Wave32 comparison runs separately. The [encoder test](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1/engine/src/muse_glimmer/a4/split_test.hip.cpp) compiles both implementations and decodes the resulting packed values independently on the CPU. Short inputs check every group. The larger cases check every output word against R4 and independently decode a sample.

| Check | Result |
| --- | --- |
| R4 attention vs R5 | 469 paired cases, 190,971,904 finite FP32 outputs bit-identical, including a one-word-short buffer, a wrapped ring and the last batch at 262,144 |
| R4 vs R5 activation encoder | 18 cases, 20,604,588 identical 32-bit words. Includes selected and unselected channels, signed byte extremes and rounding ties |
| Median attention kernel time, 2,048 rows ending at 65,536 | 74.283 to 69.732 ms, ten paired calls including staging |
| Median encoder time, 2,048 rows by 78 groups | 0.787 to 0.674 ms, 12 paired samples of four calls per sample |
| ROCm audit of both linked workers | 55 mixed and 50 native kernels, zero spills, private scratch or dynamic stacks |

The kernel timings are for individual operations. They cannot be applied to a full prompt. The audit checks linked HIP images with [this script](../../../tools/tiercel/glimmer_kernel_audit.py). It does not measure total RAM use.

We also ran two deliberately broken kernels in separate test builds. Flipping one bit in the expanded key made the attention test fail. Flipping one bit in the low activation nibble made the encoder test fail. Neither modified object is in the workers.

We compared R5 mixed against R4 mixed and R5 native against R4 native on eight fixed 8,192-token inputs, four source and four prose. Each file supplies 256 positions with 202,048 FP32 scores per position. All score digests agreed across revisions, covering 413,794,304 scores per precision. [R4 score hashes](raw/logits-r4.json) · [R5 score hashes](raw/logits-r5.json). Mixed and native still made different top choices at 93 of the 2,048 positions on each revision. They agreed at all 1,253 positions where the native top token had probability above 0.8. These are agreements between two computations. The test does not grade the answers.

The [numerical controls](raw/numerics.json) match R4 for verification widths 1, 2, 5, 13 and 16 with the assistant on and off, 16 prefill comparisons and five tail cases at 127, 128, 129, 1,993 and 2,048 rows. Each implementation matched its own R4 result. The CPU and GPU controls still agree on the top token at only 55 of 64 positions. The direct answer suite still scores 14/24 for each worker. We have no evidence of improved reasoning from this change.

## Service and cache

Each R5 worker matched all 24 of its R4 direct outputs and eight restored suffixes. DFlash-2 matched 576 generated IDs from a target-only worker per precision across code, maths and prose with greedy and fixed-seed sampling. Cancellation and branch changes passed. Three 8,192-token prompts fit in 640 MiB and all six returns hit.

The isolated HTTP workers used bearer authentication, xhigh reasoning and 262,144 tokens of context. [Mixed](raw/http-mixed.json) passed 13 requests and [native](raw/http-native.json) passed 16, including an image change and a return to the original. The follow-up reused **19,090 of 19,120 tokens** on both. It still took 25.11 seconds on mixed and 24.32 on native to show text, and each response counted 1,034 generated tokens including reasoning. A cache hit saves reading time. Visible replies also depend on how much the model generates before the first displayed word.

## A separate experiment for later

[Alexey Fateev's implementation](https://github.com/alesha-pro/Strata/blob/bf172658fe448c9697a03ee63ec41270eeee2924/engine/src/glimmer15/glimmer/kernels/attn_int8.cu) has signed 8-bit query/key products and unsigned-by-signed 8-bit probability/value products. The [dispatch](https://github.com/alesha-pro/Strata/blob/bf172658fe448c9697a03ee63ec41270eeee2924/engine/src/glimmer15/glimmer/target/target_engine.cu#L85-L100) can use that path for large and small batches. It would require different arithmetic on our GPU. R5 keeps the existing attention arithmetic and Meta checkpoints.

In the R5 trace the complete global attention path accounted for 0.244 of 8.331 seconds of kernel time at 8,192 tokens and 13.894 of 74.632 seconds at 65,536. Halving that entire path would save about 0.12 and 6.95 seconds of GPU time respectively if the rest stayed unchanged. An INT8 product affects only some of that work and adds scaling and conversion costs. This estimate helps choose test lengths. We did not run INT8 attention.

His [single RTX 3090 results](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata) inspired the length and six records in our probe. We used different data, model files, questions and hardware. A useful AMD test would first hold weights, context, prompt tokens, projections and DFlash settings fixed, change one attention product at a time, then measure score drift and accepted draft tokens alongside elapsed time. The [GSQ-RCO quants](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) would add another variable.

## Reproduce

From the repository root, follow the [build guide](../../MUSE_GLIMMER.md#build-from-source). These commands assume Bash, a full Git checkout containing the fixture commits, the documented Python dependencies, ROCm on PATH, two unmodified model directories under `$WEIGHTS` and an empty output directory. We used one Ryzen AI Max+ 395 with 128 GB of unified memory, ROCm 7.14.1 and Linux x86-64. The normal services were resident and idle. An isolated worker handled each GPU job. No Discord messages or model weights are in the evidence.

~~~bash
export OMP_NUM_THREADS=3
python tools/tiercel/glimmer_weights.py "$WEIGHTS" --draft
for rev in r4 r5; do
    dir="$PWD/build-$rev"
    opt=OFF
    if [[ $rev == r5 ]]; then opt=ON; fi
    BUILD_DIR="$dir" bash tools/tiercel/build-glimmer.sh \
        -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_GFX1151_WAVE=ON \
        -DSTRATA_MUSE_GFX1151_TAIL=ON -DSTRATA_MUSE_A4_LAB=ON \
        -DSTRATA_MUSE_GFX1151_STAGE="$opt" -DSTRATA_MUSE_GFX1151_SPLIT="$opt" \
        -DSTRATA_MUSE_LONG_SEGMENTS=OFF
    cmake --build "$dir" --parallel 4 --target strata-muse-glimmer-a4-lab \
        muse_a4_compare muse_prefill_scores muse_numerics
    sha256sum "$dir"/strata-muse-glimmer{,-a4-lab}
done
build-r5/src/muse_glimmer/muse_stage_test --bench
build-r5/src/muse_glimmer/a4/muse_split_test --bench
python tools/tiercel/glimmer_report.py
~~~

For the main timings each invocation writes a new output file. Use the same frozen inputs and a new process for each call. The JSON files store hashes of tokens, elapsed times and cache counters.

~~~bash
replay() {
    local revision=$1 mode=$2 suite=$3 size=$4 context=$5 output=$6
    shift 6
    local exe="$PWD/build-$revision/strata-muse-glimmer"
    if [[ $mode == mixed ]]; then exe="$exe-a4-lab"; fi
    python tools/tiercel/glimmer_replay_check.py --model "$WEIGHTS/INT4" \
        --draft "$WEIGHTS/INT4-assistant" --exe "$exe" --suite "$suite" \
        --size "$size" --context "$context" --out "$output" "$@"
}
for size in 8192 65536 96682; do
    ctx=131072
    if [[ $size == 8192 ]]; then ctx=262144; fi
    replay r4 mixed source "$size" "$ctx" "$size-a.json"
    replay r5 mixed source "$size" "$ctx" "$size-b.json" --reference "$size-a.json"
    replay r5 mixed source "$size" "$ctx" "$size-c.json" --reference "$size-a.json"
    replay r4 mixed source "$size" "$ctx" "$size-d.json" --reference "$size-a.json"
done
replay r4 mixed retrieval 260656 262144 six-r4.json
replay r5 mixed retrieval 260656 262144 six-r5.json --reference six-r4.json
replay r5 mixed retrieval 260656 262144 six-r5-repeat.json --reference six-r4.json
replay r4 mixed retrieval 260656 262144 six-r4-repeat.json --reference six-r4.json
replay r5 mixed pressure 8192 131072 rotation.json
replay r5 mixed branch 8192 131072 branch.json
~~~

For the extra 8K batch, replace `source` with `source-series` and reverse the build order. For the native 8K and 64K checks replace `mixed` with `native`. For the two single-change checks at 64K, turn on just one of STAGE or SPLIT in a separate build directory, then run the same four-worker sequence with that candidate. Follow the [earlier sweep instructions](../2026-12-20-glimmer-split-gfx1151/sweep/README.md) to create the same eight source and WikiText-2 inputs. The comparison program takes the source files first, followed by prose, in ascending order.

~~~bash
for rev in r4 r5; do
    "build-$rev/muse_a4_compare" "$WEIGHTS/INT4" "$WEIGHTS/INT4-assistant" all \
        "$scratch"/inputs/tail-{src,prose}{0..3}.ids > "$rev-logits.ndjson"
done
cmp r4-logits.ndjson r5-logits.ndjson
~~~

To profile just the prefill, regenerate the prompt IDs from the checkout. The GPU profile counts only kernel calls during the prompt. The helper sorts the events by timestamp, discards worker startup and 512-token calibration, checks the batch sizes and rejects overlapping intervals. Keep each CSV paired with the executable and prompt that produced it.

~~~bash
export WEIGHTS
PYTHONPATH=tools/tiercel python - <<'PY'
from pathlib import Path
import os
from glimmer_check import ChatTemplate, ROOT, g
from glimmer_a4_check import encode
from glimmer_prefill_check import source_prompt
model = Path(os.environ["WEIGHTS"]) / "INT4"
tok = g.tokenizer(model)
template = ChatTemplate(model / "chat_template.jinja")
for size in (8192, 65536):
    ids = source_prompt(ROOT, size, lambda s: encode(tok, template, s),
                        lambda s: tok.encode(s, parse_special=False))
    text = "GEN 0 prefill=1 cache_prompt=0 " + ",".join(map(str, ids))
    Path(f"code{size}.in").write_text(text + "\n")
PY
for rev in r4 r5; do
    exe="$PWD/build-$rev/strata-muse-glimmer-a4-lab"
    for size in 8192 65536; do
        out="$PWD/profile-$rev-$size"
        mkdir "$out"
        rocprofv3 --kernel-trace --output-format csv --stats -d "$out" -- \
          "$exe" --a4-profile all --serve --ctx 131072 --min-free-mib 32768 \
          --model "$WEIGHTS/INT4" --dflash-model "$WEIGHTS/INT4-assistant" < "code$size.in"
        python tools/tiercel/glimmer_trace.py "$(find "$out" -name '*_kernel_trace.csv')" \
          --exe "$exe" --request "code$size.in" > "trace-$rev-$size.json"
    done
done
~~~

## Worker identity

Both workers use the same [checkpoint manifest](../../../tools/tiercel/glimmer_weights.json). Turning both options off and recompiling produced the original R4 binaries byte for byte. Switching the same build directory to R5 reproduced the two R5 workers. These are the SHA-256 digests of the binaries used here. The labels apply to the Glimmer build only.

| Build | SHA-256 |
| --- | --- |
| R4 mixed | `9a84774275d36ba8145172774e8b5b522900d7de444fc4d29ca6f3f4cb4765b1` |
| R5 mixed | `3f6789f7f641da516bd29ceb923b461996c5282ba0f403aa087c6a30a68d1c01` |
| R4 native | `f276ca8d15ccf5a4ccb81d77724cbfc9cf3b9a864b1f7b873c5210cdaddc743f` |
| R5 native | `6bd448028c0390f40f7aa8a0514758ad1d42964c5b5d02669cad0ae947aa3791` |
| Only KV staging, mixed | `8060ce5f957cb220ed12cbf2c95bf5ed1c1b5e8732f7c97e61cd9319148c4481` |
| Only activation encoding, mixed | `415756c72fd0ec410eb5e3f97237cb64ea0178039a8bdd754d99195ca25fefaa` |
