# Faster Glimmer prefill on Strix Halo with wave32 attention

**Historical experiment.** Use the [R3 checkout](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3) to reproduce the mixed worker. R5.2 retired that build target.

20 December 2026 · Skeptikal Strata · local experiment on a single AMD gfx1151

**Reading 65,536 tokens of Strata source took 77.60 seconds on the new worker, down from 108.88 on R2.** That saves 31.27 seconds of GPU prompt work. Two reads per build. Every input token was fresh.

Most of the gain comes from using fewer bits for most activations early in the prompt. That can change the answer. The new attention schedule saved another 1.58 seconds at 64K against the previous split worker. It kept the same generated tokens on 58 paired requests. Only that last comparison uses the same activation precision on both sides.

**Release update.** [R3](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3) ships this text experiment and a native companion. The [answer comparison](../precision/README.md) covers both. The normal source build without extra flags still reproduces R2. The [earlier precision checks](../README.md#what-happened-to-the-answers) and [232 layer and prompt comparisons](../sweep/README.md) explain the trade-off.

## What the three workers measured

| Uncached prompt | Reads on R2 / split / split + wave | R2 tok/s | Split tok/s | Split + wave tok/s | R2 seconds | Split + wave seconds | Time saved vs R2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8,192 source, first request after loading | 2 / 2 / 1 | 717.39 | 967.14 | 973.53 | 11.419 | 8.415 | 3.004 s |
| 8,192 source, worker warm | 3 / 3 / 3 | 710.14 | 1,006.28 | 1,013.08 | 11.536 | 8.086 | 3.450 s |
| 8,137 synthetic retrieval | 6 / 6 / 3 | 710.60 | 1,004.06 | 1,017.49 | 11.451 | 7.997 | 3.454 s |
| 32,768 source | 2 / 2 / 2 | 660.89 | 932.37 | 944.52 | 49.581 | 34.694 | 14.887 s |
| 65,536 source | 2 / 2 / 2 | 601.93 | 827.63 | 844.50 | 108.876 | 77.604 | 31.272 s |

Rates and times are separate arithmetic means. At 64K, throughput rose 40.3% and elapsed prefill fell 28.7%. The first request excludes model loading. It took 3.32 seconds to start the new worker, including 862 ms for one calibration. The two R2 processes took 2.37 and 2.41 seconds. Prompt timing includes preparing a checkpoint. It excludes decoding, the network, agent activity and any user interface.

[Earlier timing records](../speed/) · [New first pass](speed.json) · [Uncached repeats](warmed.json) · [Parked conversations](replay.json) · [GPU checks and rebuilds](checks.txt)

All three workers used the same Muse Glimmer 1.5 30B INT4 weights, FP16 KV state, DFlash-2 assistant, 2,048-token chunks and a single serving slot. We used the default 131,072-token context in the speed run. The idle Qwen worker stayed resident. No model was answering other requests during these timings.

The two earlier configurations ran in separate processes in split, R2, R2, split order. The new result comes from **one** additional process. We ran the 21-request prefill set, four tool-selection prompts, a short warm-up, three uncached source repeats, the longer source repeats and the cache checks. The two 64K reads measured 846.46 and 842.53 tok/s. The three warm 8K reads measured 1,012.57, 1,013.22 and 1,013.44 tok/s, all with zero reuse. The process had warmed up even though its prompt cache was cleared. The small differences between split schedules at 8K need more independent starts before we can call them repeatable.

## What changed in attention

An AMD wave consists of 32 lanes here. On a full attention tile we know precisely which lane holds each half of a head. The [HIP patch](../../../../engine/src/muse_glimmer/gfx1151-wave.patch) makes three changes.

* Use a fixed exchange between the two 16-lane rows and a byte permutation to interleave the two halves of each pair of weights.
* Load two of the eight value fragments early. Leave the other six until after the running maximum has been reduced, which shortens the time they occupy registers.
* If every lane's computed decay is exactly one, leave the prior value accumulators alone. Otherwise apply the ordinary rescaling. Key masks and partial tiles retain their original arithmetic.

The [paired test](../../../../engine/src/muse_glimmer/wave_test.cpp) compiled the R2 attention source into the same program under a different entry point. It sent identical data to both kernels and filled the output buffers with different initial bytes. Across **17 cases, 45,289,472 FP32 values matched byte for byte**. Cases cover partial tiles, a wrapped key cache, ties, signed zero, sliding windows and full attention through position 65,535. The test rejects non-finite reference values. These counts describe intermediate attention outputs.

| First query position | Window | R2 median | Wave median | Less time | Faster pairs |
|---:|---:|---:|---:|---:|---:|
| 0 | 2,048 | 1.3971 ms | 1.3894 ms | 0.55% | 6/10 |
| 6,144 | 2,048 | 2.6275 ms | 2.5278 ms | 3.80% | 10/10 |
| 6,144 | Full | 8.3655 ms | 7.9570 ms | 4.88% | 9/10 |
| 32,768 | Full | 43.4826 ms | 39.4320 ms | 9.32% | 10/10 |
| 63,488 | Full | 88.1215 ms | 82.9107 ms | 5.91% | 10/10 |

Each [timing pair](attention.tsv) covers a 2,048-row attention launch on the same buffers using HIP events. We reversed execution order on alternate pairs. The 9.32% observation applies to one shape in one kernel. The first tile showed little difference.

The [mixed executable](../isa/wave-split.json) contains 44 HIP kernel entries in seven images. The [native executable with the same attention schedule](../isa/wave-regular.json) contains 39. The audit found zero register spills, private segment bytes or explicit scratch instructions in either executable. A clean rebuild reproduced both binaries. Disabling the wave option reproduced the two earlier builds. Disabling all three options reproduced the published R2 worker byte for byte.

## Which answers matched?

The split worker before and after the attention change produced matching hashes for **1,727 generated token IDs in 58 paired requests**. That is 21 prefill and cache probes, five more uncached source reads and 32 requests across eight parked conversation tests. All eight extensions matched a fresh run of the same worker. These checks cover the precision boundary moving as a prompt grows. They exclude the unpaired warm-up and the separate tool trials.

Against **R2**, the split arithmetic changed all three source answer sequences. In the [earlier sampled test](../tasks/), R2 finished 15 of 24 questions correctly and split finished 14. Five grades changed. All missed answers hit the generation cap. We did not repeat that suite for wave. The 58 matching requests exercise different inputs and do not establish reasoning parity.

With native 8-bit activations and only the [final-layer change](../README.md#a-smaller-option-that-kept-native-arithmetic), all 4,031 generated token IDs matched R2. A separate native end-to-end run with both that change and wave attention stopped when available host memory fell to 39,873 MiB, below the lab floor of 40,700 MiB. A smaller retry stopped when swap reached 2,194 MiB against a 2,192 MiB cap. These are limits on the experiment. Neither run completed or enters the tables. The native combination still needs a full model comparison before deployment.

## Two-turn tool calls

Four synthetic inventories asked Glimmer to choose between `read_file` and `read_test`, supply an opaque six-digit key including the leading zero, then return a short code. The [runner](../../../../tools/tiercel/glimmer_tool_check.py) checks the parsed call and supplies a fixed result only when the name and argument match. It uses the native template and ATEM parser. It runs no real tool and never contacts Discord or an HTTP gateway.

| Initial tokens | Fresh tokens on return | R2 two turns | Split + wave two turns | Correct steps, each build |
|---:|---:|---:|---:|---:|
| 1,934 | 75 | 39.758 s | 43.466 s | 2/2 |
| 4,654 | 73 | 24.894 s | 19.139 s | 2/2 |
| 8,494 | 74 | 27.072 s | 19.817 s | 2/2 |
| 8,494 | 74 | 28.127 s | 14.702 s | 2/2 |

[R2](tools-r2.json) and [split + wave](tools-split.json) each scored 8/8 and reused the entire original input on all four returns. The first pair was slower on the new build. Both runs used a 16,384-token context, maximum reasoning effort, seed 1717, temperature 1, top-p 0.95, top-k 64 and a 4,096-token generation limit per request.

Across the four selections, prefill fell from 33.301 to 23.775 seconds. Across all eight requests, elapsed time fell from 119.852 to 97.124 seconds, excluding loading. The workers generated 3,352 and 3,039 tokens respectively, so prefill alone cannot explain the difference. This small exercise gives no general decode or agent speed estimate.

The [pilot](pilot.json) exposed a mistake in the test. The worker reports `eos` at the terminal token, while the frontend signals `stop` to the parser. Passing `eos` straight through threw away four complete calls. We fixed the harness, repeated the selections and confirmed all four output digests matched the pilot. Only the corrected runs are scored. A missing terminal token, cancellation or output limit still prevents a partial call from earning credit.

## Check the results

From a checkout with the original benchmark revision in its history, the offline report uses Python's standard library. The [tests](../../../../tools/tiercel/test_glimmer_wave.py) also exercise bad keys, interrupted calls, mismatched outputs, incomplete reuse and wrongly paired timings.

```bash
python3 tools/tiercel/glimmer_a4_report.py
python3 -m unittest discover -s tools/tiercel -p 'test_glimmer*.py'
```

For a hardware run, use an idle Linux gfx1151 host with ROCm, `WEIGHTS` and the Python dependencies described in the [previous report](../README.md#reproduce). Use new directories and file names. The commands below run the stages separately so that each can be repeated or skipped. The recorded speed and replay stages shared one process, as described above.

```bash
set -eu
export OMP_NUM_THREADS=3
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BUILD_DIR=build-r2 bash tools/tiercel/build-glimmer.sh
BUILD_DIR=build-wave bash tools/tiercel/build-glimmer.sh \
  -DSTRATA_MUSE_GFX1151_TAIL=ON -DSTRATA_MUSE_GFX1151_WAVE=ON \
  -DSTRATA_MUSE_A4_LAB=ON
cmake --build build-wave --parallel 4 --target strata-muse-glimmer-a4-lab muse_wave_test
build-wave/src/muse_glimmer/muse_wave_test --bench > attention.tsv
stock=build-r2/strata-muse-glimmer
fast=build-wave/strata-muse-glimmer-a4-lab
python3 tools/tiercel/glimmer_kernel_audit.py "$fast" --expect 44 --out wave-isa.json --check
models=(--model "$WEIGHTS/INT4" --draft "$WEIGHTS/INT4-assistant")
run=(python3 tools/tiercel/glimmer_a4_check.py "${models[@]}" --exe "$fast" --profile all)
"${run[@]}" --mode prefill --long code-32k --long code-64k --out wave-speed.json
"${run[@]}" --mode warmed-source --out wave-warmed.json
"${run[@]}" --mode resume --out wave-replay.json
tools=(python3 tools/tiercel/glimmer_tool_check.py "${models[@]}")
"${tools[@]}" --exe "$stock" --out tools-r2.json
"${tools[@]}" --exe "$fast" --profile all --out tools-split.json
```

In these commands `STRATA_MUSE_GFX1151_TAIL` cuts unused final-layer work, `STRATA_MUSE_GFX1151_WAVE` changes attention scheduling and `STRATA_MUSE_A4_LAB` makes the alternate projection target available. The lab executable requires an explicit precision profile in this runner. The regular executable in `build-wave` still uses native activations.
