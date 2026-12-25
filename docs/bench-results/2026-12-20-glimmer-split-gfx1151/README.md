# A thousand uncached prompt tokens a second on Glimmer

**Historical experiment.** Use the [R3 checkout](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3) to reproduce the mixed worker. R5.2 retired that build target.

20 December 2026 · Skeptikal Strata on AMD Strix Halo · research behind the R3 preview

**The [latest experiment with wave32 attention](wave/README.md) read 8,192 fresh source tokens at 1,013 tok/s in a warmed process.** The first request after loading reached 974 tok/s. Two 65,536-token reads averaged 77.6 seconds against 108.9 seconds for R2. That report includes the GPU timings and tool calls.

[R3](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3) includes the wave32 mixed worker and a native alternative. See the [precision comparison](precision/README.md) and [blind code review](review/README.md).

This page covers the preceding experiment. It compares activation precision and answers with R2 and explains how to reproduce the scores. Using the original attention schedule, the split worker averaged 1,006 tok/s on uncached 8K source repeats and 967 tok/s on the first request after loading.

Those gains involved a precision change. In a separate, small, fixed-seed exercise, R2 produced 15 correct answers and the fast worker produced 14. They solved different subsets. Keep the [R2 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r2) as the reference. The split-activation worker is a separate, optional text experiment. The ordinary build still reproduced R2 byte for byte.

## How fast was the split worker with the original attention schedule?

| Prompt and worker state | Reads per build | R2 tok/s | Split tok/s | Throughput gain | R2 seconds | Split seconds |
|---|---:|---:|---:|---:|---:|---:|
| 8,192 source, first request after load | 2 | 717.39 | 967.14 | 34.8% | 11.419 | 8.470 |
| 8,192 source, warmed process, prompt cache cleared | 3 | 710.14 | 1,006.28 | 41.7% | 11.536 | 8.141 |
| 8,137 synthetic, cache cleared | 6 | 710.60 | 1,004.06 | 41.3% | 11.451 | 8.104 |
| 32,768 source, uncached | 2 | 660.89 | 932.37 | 41.1% | 49.581 | 35.145 |
| 65,536 source, uncached | 2 | 601.93 | 827.63 | 37.5% | 108.876 | 79.185 |

These are arithmetic means of the individual rates and times. The 64K time saving is 29.69 seconds, or 27.3% less time. The 37.5% figure measures throughput. Worker prompt time includes preparing the checkpoint. It excludes process startup, decoding, the network and any agent tools. These measurements do not predict Discord latency.

The [speed records](speed/) contain the worker identity, prompt hash, fresh and reused counts, timings and answer hash. The four complete passes ran split, R2, R2, split, with other experiments between them. The 8K source request came first in each process. The long source reads followed three synthetic cold reads. The warmed source series came after the sampled questions, with the cache cleared each time. It used the same input IDs and generation settings. The extra short pass in `split-recheck.json` is outside the paired means. During that pass the first source read reached 971.21 tok/s. A separate interrupted launch hit the experiment's swap guard before returning measurements. We repeated it with the same worker and inputs. We did not tune the OS or GPU clocks.

On this box, setup took 2.39 seconds for R2 and 3.29 seconds for split in the paired runs. About 0.85 seconds of the latter went to calibration. The split tables and staging buffers add 1,568,936,448 bytes (1.46 GiB). The timing runs used one local Glimmer process, one slot and no competing inference requests. An idle Qwen worker remained resident throughout this comparison.

## What changed inside the GPU?

The [model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) already stores its matrix weights at four bits. The normal worker quantizes activations to eight bits. A first experiment squeezed every input into four bits. It cleared 1,000 tok/s but changed the top prediction at 64 of 256 positions on a short source extract. That result sent us looking for where the extra bits mattered.

We took the idea of inspecting the compiler output and scheduling transfers around tensor work from [Alex Fateev's CUDA experiments](https://github.com/alesha-pro/Strata/blob/3ab42c3f42caae9b621348fddaffc254471c1150/engine/src/glimmer15/glimmer/kernels/linear_prefill.cuh). The HIP implementation extends [Francesco Moca's Glimmer kernels for Gufo](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf). It uses the 32-lane matrix instructions available on gfx1151.

1. Calibrate once using [512 fixed public tokens](scores/calibration-ids.json). In each group of 256 channels, rank the energy outside a signed four-bit range. Save 32 channel indices and a compact copy of the corresponding weight codes. No user prompt trains this table.
2. During prefill, choose a sign and a per-group quantization step by testing reconstruction error. Give every channel a signed low nibble. The selected 32 also get a signed high nibble. The hardware first multiplies the small correction, shifts its integer sum left by four, then adds the low products. The original weights, group scales and offsets stay in place.
3. Stage 64 inputs at once. Three register slots and shared memory overlap the next transfers with the current matrix operations. The integer products in a group can be accumulated in a different order before applying the floating-point scales. The [earlier](scores/previous-layout.jsonl) and [current](scores/source.jsonl) schedules produced identical score hashes across 3,584 positions and 202,048 vocabulary entries each. That is 724,140,032 score values from two **split** schedules.
4. Keep the final layer, the last 256–383 prompt tokens, the assistant, output projection and token generation on their normal arithmetic. Use native activations throughout below 512 tokens. Deep layers and generated answers can still differ because they consume the earlier mixed state.

The [linked images](isa/) show 44 HIP kernel entries in the experimental binary. All have zero recorded register spills, private segment bytes and explicit scratch instructions. The R2 inventory has 39 entries and includes 28 vector register spills in the vision kernel. Vision is off in these text tests, so those spills cannot explain the text speedup.

## What happened to the answers?

| Test | R2 | Split | Paired observation |
|---|---:|---:|---|
| 24 direct, greedy answers | 14 correct | 14 correct | 21 complete token sequences matched, two grades changed |
| Same tasks, native generation | 15 correct | 14 correct | Five grades changed, nine vs ten ran out of tokens without an answer |
| Eight parked prompt extensions | — | 8/8 | Every continuation matched a cold run of **split** |

Six tasks at four lengths cover record matching, ordered updates, boundary arithmetic, selective summation, choosing an operation by name and tracing a function. Native generation used DFlash-2, seed 1717, temperature 1, top-k 64, top-p 0.95 and a cap of 4,096 generated tokens. These questions are small diagnostics. They cannot establish general coding or reasoning ability. The direct-answer set forces an answer header, uses greedy decoding and has a 48-token cap. Its older R2 JSON predates the sampling metadata fields. We checked the tokenized questions and answer keys for both sets. [Task results](tasks/)

On native generation, the two runs produced 65,374 and 59,765 tokens, respectively. Their wall times include different amounts of generated work. We use only the matched prefill measurements to claim a speedup. All answers that reached visible text in this native sample graded correctly. All three source lengths produced different token sequences between builds. Reading them back, both workers located `engine/src/muse_glimmer/main.cpp` and described resuming at the restored position. Most source answers reached the 96-token cap. The three-token synthetic retrieval response matched exactly.

| Fixed continuation, last 256 positions per excerpt | Top choice matched | Matched when reference probability > 0.8 | Mean KL, nats | Relative perplexity change |
|---|---:|---:|---:|---:|
| 14 code and documentation excerpts | 3,359 / 3,584 | 2,161 / 2,162 | 0.03126 | +0.485% |
| 32 WikiText-2 raw test excerpts | 7,560 / 8,192 | 3,479 / 3,483 | 0.03761 | +0.776% |

The [comparison program](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3/engine/src/muse_glimmer/a4/compare.cpp) reads the same tokens twice with the same loaded weights. It resets the KV state between paths and compares each complete vocabulary distribution to native W4A8. The 256 scored positions are in the protected end of the prompt. Any change there reflects the earlier prefix or a change in the split. For perplexity we score the 255 known next tokens per excerpt and exponentiate the difference of the mean negative log likelihoods. This is a sampled suffix test. It excludes unprotected positions and does not give whole-corpus perplexity. The comparison program uses the native path in the same process, while the timed A/B used separate binaries.

### What about the 64 changed predictions?

We saved the [original screening rows](scores/initial-screen.txt) and [repeated the comparison](scores/screen.jsonl) on the first 512 tokens of the source prompt. Both trials have the same reference hash for the last 256 positions. A position counts as confident when the reference assigns its first choice a probability above 0.8.

| 512-token input | Top choices changed | Confident choices changed |
|---|---:|---:|
| Initial four-bit activation experiment | 64 / 256 | 10 / 148 |
| Split, 32 protected channels and the final 256 tokens at native precision | 21 / 256 | 0 / 148 |

These are predictions at fixed positions, each conditioned on the original input. The first worker converted the whole prompt. The replacement also protects the final 256 tokens, so the improvement includes both changes. On the first 2,048 tokens of that source, split changed 23 of the 256 predictions and 2 of 182 confident choices. That second excerpt is a useful warning against generalising from 148/148.

The [native split control](scores/native-split.jsonl) divided the forward pass at the same boundaries and left the activation precision alone. All five vocabulary-score hashes matched the corresponding uninterrupted pass (1,280 positions in total). The inputs were 512, 768, 2,048, 8,192 and 8,192 tokens.

The initial rows are historical output of an abandoned prototype. The columns are mode, prompt tokens, elapsed seconds, tokens per second, matching choices, positions, matching confident choices, confident positions, mean KL, median KL, 95th-percentile KL, mean and maximum reference-logit loss, exact match flag and score SHA-256. The initial prototype is outside the build. Its screening timings include extra logits and do not enter the prefill table.

### Would a different precision split improve the answers?

We tried [22 layer and projection choices and seven ways to split a prompt](sweep/README.md). On the eight longer inputs, increasing the native suffix from 256 to 2,048 tokens improved agreement by one choice out of 2,048, lost one confident match and took 739 ms more per diagnostic. Keeping the rest of the model at native precision and changing only the gate and up projections reduced average KL divergence in a separate short-input test. That option needs a fresh task comparison.

### Cache behaviour

Moving the precision boundary can invalidate a previously exact suffix. The worker parks up to 384 extra rows of sliding and draft history, then rewinds to the old boundary if a longer input crosses it. Some old tokens must be read again. An extension across 511 to 512 tokens starts over. A 7,631-token prompt extended to 8,384 reused 7,296 and read 1,088. [Eight cold comparisons](speed/replay.json) include a conversation switch, ring wrap, and extensions on both sides of the boundary. The 42- and 82-token continuations of the 32K and 64K prompts retained their full prefixes. This was a single-slot test.

## A smaller option that kept native arithmetic

With `STRATA_MUSE_GFX1151_TAIL=ON` alone, the worker still writes prefix keys and values in the final layer but skips unused final hidden states when only the last logits are requested. The patch also shortens register lifetimes and simplifies projection lookup. [Four matched first requests](exact/) averaged 713.54 to 726.55 tok/s on 8K source. A single 64K pair took 108.36 vs 105.26 seconds. This comparison used its own R2 control.

This path matched the saved R2 logits and KV hashes across 16 widths (357,827,008 score values), passed five second-chunk checks and reproduced all 4,031 generated token IDs in the 20-request reference suite. All 11 dedicated CTests passed. These checks cover the sampled shapes and requests only.

## Reproduce

Use the [Glimmer prerequisites](../../MUSE_GLIMMER.md) and a checkout that includes `08dfee0867ac` and `da0bdd2502ae`. The latter pins the source prompt, so edits to this report cannot change the measured input. The test machine was a Ryzen AI Max+ 395 with Radeon 8060S, 128 GB unified memory, Linux x86-64, ROCm 7.14.1. Use the [pinned weights and assistant](../../../tools/tiercel/glimmer_weights.json). Default worker context was 131,072, chunk size 2,048, FP16 KV storage with the model's existing rounding on full layers, four parked slots and 4,096 MiB of conversation cache.

The offline check needs Python only. It also reads the [R2 reference](../2026-12-20-glimmer-prefill-gfx1151/).

```bash
python3 tools/tiercel/glimmer_a4_report.py
python3 -m unittest discover -s tools/tiercel -p 'test_glimmer*.py'
```

On an idle gfx1151 host, supply `WEIGHTS` and `ROCM_PATH`. Use new build and output directories. Nothing here changes the active service.

```bash
set -eu
export OMP_NUM_THREADS=3
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
BUILD_DIR=build-r2 bash tools/tiercel/build-glimmer.sh
BUILD_DIR=build-split bash tools/tiercel/build-glimmer.sh \
  -DSTRATA_MUSE_GFX1151_TAIL=ON -DSTRATA_MUSE_A4_LAB=ON
cmake --build build-split --parallel 4 --target \
  strata-muse-glimmer-a4-lab muse_a4_compare muse_prefill_scores

stock=build-r2/strata-muse-glimmer
exact=build-split/strata-muse-glimmer
lab=build-split/strata-muse-glimmer-a4-lab
python3 tools/tiercel/glimmer_kernel_audit.py "$lab" --expect 44 --check --out inventory.json
check=(python3 tools/tiercel/glimmer_a4_check.py --model "$WEIGHTS/INT4" --draft "$WEIGHTS/INT4-assistant")
read_case() {
  local name=$1
  shift
  "${check[@]}" "$@" --mode prefill --long code-32k --long code-64k --out "$name.json"
}
read_case split-a --exe "$lab" --profile all
read_case r2-a --exe "$stock"
read_case r2-b --exe "$stock"
read_case split-b --exe "$lab" --profile all
"${check[@]}" --exe "$lab" --profile all --mode resume --out replay.json
for mode in direct native warmed-source; do
  "${check[@]}" --exe "$stock" --mode "$mode" --out "r2-$mode.json"
  "${check[@]}" --exe "$lab" --profile all --mode "$mode" --out "split-$mode.json"
done

base=docs/bench-results/2026-12-20-glimmer-prefill-gfx1151
build-split/src/muse_glimmer/muse_prefill_scores \
  "$WEIGHTS/INT4" "$WEIGHTS/INT4-assistant" "$base/python.ids" --check-tail > scores.tsv
cmp scores.tsv "$base/r2.tsv"
"${check[@]}" --mode fixtures --out inputs
compare=(build-split/muse_a4_compare "$WEIGHTS/INT4" "$WEIGHTS/INT4-assistant")
"${compare[@]}" all inputs/probe-*.ids > source.jsonl
"${compare[@]}" all inputs/screen-512.ids inputs/screen-2048.ids > screen.jsonl
```

To reproduce the prose inputs, fetch the [pinned test parquet](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet) as `test.parquet`. In a separate Python environment with DuckDB 1.5.0, concatenate the text column in file order with no additional separators. The data stays local.

```python
from pathlib import Path
import duckdb
import hashlib

raw = Path("test.parquet")
if hashlib.sha256(raw.read_bytes()).hexdigest() != "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91":
    raise ValueError("unexpected WikiText-2 split")
rows = duckdb.read_parquet(str(raw)).fetchall()
Path("test.txt").write_bytes("".join(row[0] for row in rows).encode("utf-8"))
```

Back in the Glimmer environment, add `--wiki-text test.txt` to the fixtures command and pass `inputs/wiki-*.ids` to the comparison program. The [manifest](scores/inputs.json) carries hashes and offsets. With the additional WikiText inputs, the native split control is

```bash
"${compare[@]}" control inputs/screen-512.ids inputs/probe-cpp.ids inputs/screen-2048.ids \
  inputs/control-code.ids inputs/control-prose.ids > native-split.jsonl
```

The recorded native tests ran in six-question blocks with the same worker for the last three blocks. The warmed-worker repeat followed the last block. The independent `warmed-source` command uses a short warm-up instead. Rates depend on machine state. To match by input across runs, join on the prompt or prefix digest.
