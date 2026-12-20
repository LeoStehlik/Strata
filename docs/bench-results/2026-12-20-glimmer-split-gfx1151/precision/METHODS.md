# How to repeat the Glimmer precision checks

These are local measurements on Tiercel, a single Ryzen AI Max+ 395 with Radeon 8060S (gfx1151), Linux and ROCm 7.14.1. The input pair is Meta’s INT4 Muse Glimmer 1.5 30B model and its matching DFlash-2 assistant. The tests launch an isolated worker with no listening socket. The production worker stays resident and idle. The guard stops the lab process on serving traffic, memory pressure or temperature limits.

## Which changes are under test?

| Binary SHA-256 prefix | Arithmetic | Role |
| --- | --- | --- |
| `d26a64c97498` | R2 native INT4 weights with INT8 activations | Published reference |
| `bd3cc35e2e78` | Same native precision with wave32 attention and final-layer work pruning | Check which speed gains preserve R2’s predictions |
| `aad5a173eec8` with `all` | Same weights with a mixed-precision prompt prefix and both scheduling changes | Byte-identical to the executable selected by Tiercel’s Glimmer service |
| `91e01b8e4ca3` | Earlier mixed-precision implementation before wave32 attention | Previous short-answer and native-generation controls |

The fast path compresses the early part of a long prompt, retaining extra bits on 32 calibrated channels out of each 256. The input tail of 256–383 tokens, final layer, assistant and generated tokens retain native arithmetic. The already-processed prefix still affects later predictions. [Source and arithmetic](../README.md) · [Mixed worker](all-direct.json) · [Native worker](wave-direct.json) · [Live service](service.json)

## How we read the evidence

The 20-request check compares code, prose and maths generations, then exercises two long documents, cancellation, a changed prefix, restoration and continuation. The 21-request check uses source at 8,192, 32,768 and 65,536 tokens, a synthetic retrieval case, repeats, switches and branches. The assertion includes the prompt digest, generation digest, generated length, finish reason, fresh token count and reused token count. Token totals include repeated answers. The cancellation generates zero tokens. A matching token digest establishes the sampled sequence, and says nothing about whether that answer is correct.

The 24 direct prompts request an immediate answer with greedy decoding and up to 48 generated tokens. These questions use exactly the same token IDs and answer keys as the [earlier diagnostic](../tasks/). We also examine the two items on which the prior runs changed direct grades. In `sum-1` the accepted entries for batch F are 31 and 93. The question excludes 220 rejected units and a different batch. In `tool-name-1` the state is B and the count is 17. Below 18 the policy requires `inspect_bin`. The latter tests a written function name. Real parsing and tool results are covered by a [different test](../wave/README.md).

The paired generation check uses the native xhigh template. DFlash-2 is enabled with temperature 1, top-k 64, top-p 0.95 and seed 1717. The test allows 8,192 generated tokens for each of the two prompts. It compares the digest of the leading tokens with the previous complete generation or the 4,096-token cutoff. Only the final visible answer earns credit. A cap, missing final answer or unfinished output counts as a failure. The template date is fixed at 19 December to preserve the input. The tests use worker pipes. The HTTP frontend may insert an extra pass when it reserves space for the final answer. These two examples were selected because the direct-answer grade changed and cannot estimate general model accuracy.


## Ask it ten times

Would a different answer have appeared anyway? We tested each worker with two synthetic questions. We chose the questions **because** the short-answer grade had changed. This is a repeatability check, so do not project its scores onto other questions or full xhigh chat.

Each trial started a fresh process, with DFlash-2 enabled and prompt caching disabled for every request. Each process answered both questions greedily, then both with temperature 1, top-k 64, top-p 0.95 and a fixed seed. We varied the seed from 1717 to 1726 and used the same seed on both workers in each pair. The first pair ran native then mixed, the second mixed then native, and so on. We discarded interrupted attempts when the live service became busy. No timing figures from this run enter the throughput tables.

| Worker | Decoding | Question | Visible answers | Correct |
| --- | --- | --- | --- | ---: |
| Native | Greedy | `sum-1` | `124` × 10 | 10/10 |
| Native | Sampled | `sum-1` | `124` × 5, `62` × 4, `93` × 1 | 5/10 |
| Native | Greedy | `tool-name-1` | `scan_rack` × 10 | 0/10 |
| Native | Sampled | `tool-name-1` | `scan_rack` × 5, `inspect_bin` × 5 | 5/10 |
| Mixed | Greedy | `sum-1` | `62` × 10 | 0/10 |
| Mixed | Sampled | `sum-1` | `62` × 7, `93` × 2, `31` × 1 | 0/10 |
| Mixed | Greedy | `tool-name-1` | `inspect_bin` × 10 | 10/10 |
| Mixed | Sampled | `tool-name-1` | `inspect_bin` × 5, `scan_rack` × 5 | 5/10 |

All **40 greedy sequences** matched the original direct output of their own worker, including the errors. The choice of worker consistently changed the predictions on these questions. With sampling enabled we saw different answers within a single worker as the seed changed. Both mechanisms matter. The earlier xhigh examples use a different template and a much larger token budget.

[All 20 trial files, 80 generations](repeat/) · [Direct native control](wave-direct.json) · [Direct mixed control](all-direct.json) · [Native xhigh](wave-budget.json) · [Mixed xhigh](all-budget.json)

## Reproduction

Run from the root of the extracted R3 archive in the Python environment described in the [installation guide](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3/docs/MUSE_GLIMMER.md). Set `WEIGHTS` to the directory containing the target and assistant. Run one worker at a time with the HTTP server stopped. The report checker works without a GPU, weights or third-party packages.

```bash
python3 tools/tiercel/glimmer_report.py --package
mkdir trials
models=(--model "$WEIGHTS/INT4" --draft "$WEIGHTS/INT4-assistant")
native=bin/strata-muse-glimmer-native
mixed=bin/strata-muse-glimmer
for i in {1..10}; do
  order=(native mixed)
  if ((i % 2 == 0)); then order=(mixed native); fi
  for mode in "${order[@]}"; do
    python tools/tiercel/glimmer_repeat.py "${models[@]}" --exe "${!mode}" \
      --precision "$mode" --trial "$i" --out "trials/$mode-$i.json"
  done
done
```

For the 24 short-answer questions use `glimmer_a4_check.py`. To repeat the two xhigh prompts use `glimmer_repeat.py --xhigh`. The latter saves only a digest of the final visible text, grades, token counts, token digests and run metadata. A source build calls the mixed executable `build-glimmer/strata-muse-glimmer-a4-lab` and the native executable `build-glimmer/strata-muse-glimmer`.

```bash
python tools/tiercel/glimmer_a4_check.py "${models[@]}" --exe "$native" \
  --mode direct --out trials/native-direct.json
python tools/tiercel/glimmer_a4_check.py "${models[@]}" --exe "$mixed" \
  --profile all --mode direct --out trials/mixed-direct.json
for mode in native mixed; do
  python tools/tiercel/glimmer_repeat.py "${models[@]}" --exe "${!mode}" \
    --precision "$mode" --xhigh --out "trials/$mode-xhigh.json"
done
```

See [the wave32 comparison](../wave/README.md) for the frozen source inputs and long-prompt runs. A Git checkout with the recorded source revision is required for those inputs.
