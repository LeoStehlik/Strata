# Glimmer 1.5 R2 prefill on one Strix Halo

20 December 2026 · Skeptikal Strata v0.2.34 · [Download R2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r2) · [Install or rebuild](../../MUSE_GLIMMER.md)

The first run gave me a reason to keep going. Two packed loads went through scratch memory in the original HIP kernel. Getting those values back into registers and simplifying the projection lookup took us from 533.6 to 612.7 tokens per second in the three-way comparison below. **The second pass reached 708.5 tok/s on the same input.** I then gave both workers 8,192 tokens of actual Strata source as the first request after loading. R2 averaged **717.6 tok/s**.

I care most about what happens when the agent opens a large source tree. At 65,536 tokens, reading the prompt took 108 seconds instead of 139. That saves **31 seconds** before the agent writes its first token. The result is from one pair at that length.

## Cold prompts

| Source input | First preview | R2 | Prompt time | Gain | Matched pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 tokens | 542.25 tok/s | 717.63 tok/s | 15.107 → 11.415 s | 32.34% | 2 |
| 32,768 tokens | 506.24 tok/s | 665.54 tok/s | 64.728 → 49.235 s | 31.47% | 1 |
| 65,536 tokens | 471.39 tok/s | 606.66 tok/s | 139.027 → 108.028 s | 28.70% | 1 |

Every timed cold request processed the entire prompt with zero reused tokens. The worker timer includes saving its checkpoint. It excludes loading weights, generating tokens and waiting in a queue. The numbers describe this machine, these inputs and the indicated load. They do not measure Discord response time, intelligence, decoding speed or concurrent throughput.

- For the 8,192-token source prompt, the order was [preview](start-preview-1.json), [R2](start-r2-1.json), [R2](start-r2-2.json), [preview](start-preview-2.json). Each process served the source prompt immediately after reporting ready. The two R2 reads measured 719.11 and 716.15 tok/s. All four responses and their exact repeats produced the same 96 token IDs.
- The [32K preview](code-32k-preview.json) and [32K R2](code-32k-r2.json) read one 158-token warm-up first. So did the [64K preview](code-64k-preview.json) and [64K R2](code-64k-r2.json). Each worker read the source, repeated it, switched to an unrelated 2,965-token request, restored the parked source prompt and followed two branches of 42 and 82 tokens. Both branches reused the full prefix. The sequences matched for 255 and 261 generated IDs across six requests at each size, including warm-up.
- The source text comes from the same [fixed Strata revision](https://github.com/LeoStehlik/skeptikal-strata/tree/da0bdd2502ae83270b1314d207655244cebfbfae) in both builds. A token-level cut holds the input length constant. The template date is fixed to 19 December to match the first preview.

## While compiling and testing Strata

I [replayed the five workloads](mixed-load.json) using the release test script while the same machine was also building software and running regression tests. All 66 requests matched the earlier prompt digests, output IDs, finish reasons and reuse counts. The first 8,192-token source prompt measured **639.02 tok/s**. The 32K and 64K source reads measured **604.04** and **514.32 tok/s**. Each source length had one additional R2 run. The background work varied and there was no paired control under this load. I kept these timings out of the comparison above.

## Three builds on the original synthetic prompt

| Worker | Six reads | Mean seconds | First large read per process | Later cold reads |
| --- | ---: | ---: | ---: | ---: |
| [Preview 1](cold-preview-1.json) · [2](cold-preview-2.json) | 533.61 tok/s | 15.249 | 528.60 tok/s | 536.14 tok/s |
| [Vector 1](cold-vector-1.json) · [2](cold-vector-2.json) | 612.68 tok/s | 13.281 | 605.04 tok/s | 616.57 tok/s |
| [R2 1](cold-r2-1.json) · [2](cold-r2-2.json) | **708.53 tok/s** | **11.484** | **698.11 tok/s** | **713.85 tok/s** |

I ran preview, vector, R2, R2, vector, preview. Each process started with a 158-token request. Each of three pairs began by clearing the cache, reading 8,137 fresh tokens, then immediately replaying the same prompt. All 18 repeats reused all 8,137 tokens. Rates use total fresh tokens divided by total prompt time. The vector build was an intermediate experiment. The R2 improvement was 15.64% over that build and 32.78% over the release. The [first preview's 531.39 tok/s](../2026-12-19-glimmer-gfx1151/README.md) came from an earlier single run.

R2's first full synthetic reads were **698.61** and **697.62**. The four subsequent reads ranged from 713.55 to 714.07 with an empty prompt cache. A cold prompt can run on a worker that is already warm. The separate 8,192-token source test above uses no preliminary request.

## What changes on a tool turn

With the 8,137-token prefix resident, I added 14 different suffix lengths three times each. The middle pass ran in reverse order. All 42 additions retained the prefix. These are medians for the prompt stage in milliseconds. The [preview](suffix-preview.json) and [R2](suffix-r2.json) runs contain all 14 lengths.

| Fresh tokens | Preview | R2 |
| ---: | ---: | ---: |
| 16 | 82.65 | 81.94 |
| 17 | 229.09 | 95.77 |
| 42 | 237.38 | 116.42 |
| 64 | 244.87 | 125.74 |
| 65 | 243.72 | 189.73 |
| 256 | 509.14 | 378.45 |

Through 16 rows the original small-batch path still runs. For 17 to 64 fresh tokens, R2 processes tiles of 32 or 64 instead of padding every batch to 128. A fully cached repeat has very little prompt work to accelerate. The model still needs to generate its answer.

## How it works

The original code comes from [Francesco Moca's MIT-licensed Glimmer extension for Gufo](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf). CMake verifies the pinned archive before applying [our HIP patch](../../../engine/src/muse_glimmer/gfx1151-prefill.patch) in the build tree. No model conversion is needed.

1. The matrix kernel reads ahead two 32-column stages, expands packed weights once in shared memory and reuses them across waves. The six packed GEMM variants reported [zero scratch use](kernels.txt).
2. The paired gate and up projections meet before the activated output is written. The quantizer retains the row-wide maximum. Full-width residual normalization uses vector transfers and keeps the original reduction order.
3. Prefill attention advances the physical tile index as it walks the ring, checks masks at boundary tiles and issues the value loads earlier. Short decode, KV precision, drafter, cache policy and sampling stay the same.

I used one Ryzen AI Max+ 395 with 128 GB unified RAM and Radeon 8060S (gfx1151), Linux x86-64, ROCm 7.14.1, the [pinned Meta INT4 weights and assistant](../../../tools/tiercel/glimmer_weights.json), 131,072 context, 2,048-token chunks, FP16 KV, a 4,096 MiB prompt cache, four parked slots and one serving slot. During the timed comparisons a separate service instance was resident and idle. The timing tests used direct answers at temperature zero. The public text server keeps xhigh reasoning enabled.

## How I checked the answers

- [Component comparisons](projection-tests.txt) matched 254,981,949 FP32 projection outputs, 91,513,344 fused quantized activations with scales and sums, 60,669,952 attention values, 32 quantizer cases and 48 residual cases.
- The [preview](preview.tsv) and [R2](r2.tsv) GPU probes matched at all 16 batch widths from 16 to 2,048. Each line contains width, number of FP32 scores, SHA-256 of those scores, and SHA-256 of the entire initialized attention cache after the forward pass. We compared the last min(width, 256) rows over a 202,048-token vocabulary. **357,827,008** counts intermediate scores. The probe also rejects non-finite scores.
- The [R2 native suite](native.json) matched all **4,031 generated token IDs** from the [original worker](../2026-12-19-glimmer-gfx1151/native.json) across 20 requests. That includes greedy and seeded temperature 0.8 runs for code, maths and prose, changes to the first message, parked returns, stopping during prefill and continuing after the stop. Each of the two draft modes accounts for 2,004 IDs from the six generation cases. Those also matched a separate [R2 process without the assistant loaded](target-only.json).
- [11 loopback requests](http.json) checked streaming, tools, Messages and changing images. [Eight text requests](provider.json) passed through the authenticated model provider after deployment. The tool calls used synthetic replies. No chat messages or user content were involved.

These comparisons cover the tested inputs. They cannot establish identical outputs on every prompt or on other compilers and GPUs.

## Repeat the checks

From the checkout or extracted archive, run `python3 tools/tiercel/glimmer_report.py`. In the archive add `--package` to verify the executable itself. The verifier recalculates rates and checks the recorded input, output and cache digests. The SHA-256 of the measured R2 worker is `d26a64c974983523ff6b5f08aefe4436cc825e70c48c5458c71d26eeacb7e282`.

For your own measurements, follow [the source build guide](../../MUSE_GLIMMER.md#build-from-source) and install the pinned weights. Use a full clone for the code workloads, or point `--repo` at a clone containing the fixed source revision. Each invocation starts an isolated worker and refuses to overwrite a result. Stop competing GPU workloads first. To compare both binaries run the script with `--exe` pointing to each one. The order and repetition counts are above.

~~~bash
python tools/tiercel/glimmer_prefill_check.py --model "$WEIGHTS/INT4" \
  --draft "$WEIGHTS/INT4-assistant" --case cold --out cold.json
~~~

Cases are `cold`, `start`, `suffix`, `code-32k` and `code-64k`. The two longer cases include the conversation switch. To compare the GPU score and state digests, use the same ROCm toolchain and the following commands in the source checkout. The R2 and control binaries build in separate directories. To test switching in one directory, reconfigure with the build option off and then on. Extraction refreshes timestamps so Ninja rebuilds affected objects in both directions.

~~~bash
data=docs/bench-results/2026-12-20-glimmer-prefill-gfx1151
for mode in ON OFF; do
  dir=build-scores-$mode
  BUILD_DIR="$PWD/$dir" bash tools/tiercel/build-glimmer.sh -DSTRATA_MUSE_GFX1151_PREFILL="$mode"
  cmake --build "$dir" --target muse_prefill_scores
  "$dir/src/muse_glimmer/muse_prefill_scores" "$WEIGHTS/INT4" "$WEIGHTS/INT4-assistant" \
    "$data/python.ids" > "$dir/scores.tsv"
done
cmp build-scores-ON/scores.tsv build-scores-OFF/scores.tsv
cmp build-scores-ON/scores.tsv "$data/r2.tsv"
~~~
