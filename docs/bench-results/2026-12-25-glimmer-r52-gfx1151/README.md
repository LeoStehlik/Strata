# Why Glimmer R5.2 uses native precision

On the same 72 questions with answers we could compute, native got **60 right** and mixed got **53 right** when we forced an immediate answer. With the usual xhigh reasoning both got **72/72**. We chose the native worker even though reading a long prompt takes longer.

The [R5.2 Linux preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.2) contains one executable. A clean rebuild after removing the mixed kernels matched the R5.1 native executable byte for byte. The INT4 model files, native W4A8 projections, staged global attention, 256-key reductions, DFlash-2 and R5.1 server remain. Ordinary RAM prefix reuse stays on. Experimental edit checkpoints are excluded.

## One invoice

In `invoice-03`, CEDAR had two posted shipments of 78 and 56 units, a posted credit of 17 and a void shipment of 55. Another account had a shipment of 30. The answer was 78 + 56 − 17 = **117**. Native answered 117 immediately. Mixed answered 99. With reasoning both answered 117.

## What changed across the pairs

We tested the two [R5.1 workers](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1) on an AMD Ryzen AI Max+ 395 with a Radeon 8060S (gfx1151), 128 GB. The only intended difference within each pair was the worker. Mixed used four-bit activations for part of the prompt, with extra precision for selected channels. Both workers used eight-bit activations for the prompt tail and generation. Reading earlier tokens differently can change the state the model uses to predict its next token.

| Task | Immediate native | Immediate mixed | xhigh native | xhigh mixed |
| --- | ---: | ---: | ---: | ---: |
| Latest confirmed revision | 12 | 11 | 12 | 12 |
| Billable units | 9 | 7 | 12 | 12 |
| Follow three assignments | 12 | 12 | 12 | 12 |
| Apply dispatch rules | 12 | 12 | 12 | 12 |
| Choose an eligible job | 9 | 7 | 12 | 12 |
| Process ordered changes | 6 | 4 | 12 | 12 |
| **Total** | **60/72** | **53/72** | **72/72** | **72/72** |

Both immediate answers were correct on 51 questions. Only native was correct on nine and only mixed on two. Both missed ten. Generated token sequences matched on 57 immediate pairs and three xhigh pairs. Equal scores can include different sequences.

Each family has twelve variants. Each question includes two simulated tool results inserted into the prompt, with unrelated notes between the relevant records. No client chose a tool or searched a conversation. This test cannot establish why a particular chat went badly, predict performance on other tasks or estimate a general accuracy change.

## Controls

* The [generator and replay](replay.py) fixes the random seed, date, template, question order and expected answer. The same renderer uses xhigh for both formats.
* **Immediate** appends the three tokens that start a final answer before decoding, giving 1,225–2,125 input tokens. It allows up to 48 generated tokens. This deliberately bypasses reasoning. It is a diagnostic, separate from the server’s normal chat behaviour.
* **xhigh** lets the worker decide when to answer. Inputs contain 1,222–2,122 tokens with a 4,096-token generation limit.
* All requests use the same INT4 weights and assistant, DFlash-2, temperature zero and no prompt cache. A correct answer must end normally and match the expected value exactly after trimming whitespace. Every measured response ended normally.
* The original runs used three batches of 24 questions per worker for immediate answers. For xhigh the runs used three batches of two and three of 22. The replay uses one worker per invocation and checks every prompt is fresh. Each row gives the prompt and generated token SHA-256 values over little-endian 32-bit unsigned IDs, lengths, finish reason, expected value and final answer.

[Immediate native](direct-native.json) · [Immediate mixed](direct-mixed.json) · [xhigh native](xhigh-native.json) · [xhigh mixed](xhigh-mixed.json)

## What it costs

These are the earlier [R5 measurements](../2026-12-22-glimmer-r5-gfx1151/README.md) on source prompts, with two uncached reads after warm-up per worker. The comparison excludes loading weights and generating an answer. We have no new throughput claim for R5.2.

| Fresh tokens | Native tok/s | Mixed tok/s | Native seconds | Mixed seconds | Extra seconds for native |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 745.45 | 1,005.94 | 10.989 | 8.144 | 2.845 |
| 65,536 | 651.31 | 881.80 | 100.622 | 74.321 | 26.301 |

## One long follow-up

Separately, the [optional HTTP test](../../MUSE_GLIMMER.md#optional-long-follow-up) asks the model to rename the active project from ORANGE to RUBY. On 25 December the 19,120-token follow-up failed at the original 1,536-token output limit. We repeated it on new workers, holding the date, chat messages, model, assistant, xhigh and greedy decoding fixed.

| Worker | Input tokens reused | Output limit | Generated tokens | Final answer |
| --- | ---: | ---: | ---: | --- |
| R5.1 native | 19,090 | 1,536 | 1,035 | ORANGE |
| R5.2 | 0 | 1,536 | 1,035 | ORANGE |
| R5.2 | 19,090 | 1,536 | 1,035 | ORANGE |
| R5.2 | 0 | 4,096 | 3,082 | RUBY |

Cold controls sent the complete follow-up as the first request. Warm controls first sent both original documents, then returned to the first one before asking for the rename. The server ended reasoning at 1,024 and 3,072 tokens respectively to leave room for an answer. One higher limit changed this result. We kept the original limit and assertion in the test. The result shows why we check the final answer even on a cache hit.

## Reproduce the comparison

From the unpacked R5.2 directory run the offline check with standard Python. It reads the saved results, recomputes scores and paired outcomes, checks input and result digests and verifies the worker. It does not load model weights.

```bash
sha256sum --quiet --check SHA256SUMS
python3 -ISB tools/tiercel/glimmer_report.py --package
```

For a new replay, follow the [installation and weights guide](../../MUSE_GLIMMER.md#install-the-linux-binary) first. Use the same activated environment and `WEIGHTS` directory. Run on an idle box with enough memory for the model. Omit `--out` to check just the rendered inputs with the tokenizer. Pick a fresh output filename for each GPU run.

```bash
replay="$PWD/docs/bench-results/2026-12-25-glimmer-r52-gfx1151/replay.py"
python -B "$replay" --weights "$WEIGHTS" --mode direct
python -B "$replay" --weights "$WEIGHTS" --mode direct --out direct-check.json
python -B "$replay" --weights "$WEIGHTS" --mode xhigh --out xhigh-check.json
```

To reproduce the mixed control, keep the absolute `replay` path above, change directory to a **separate unpacked R5.1** and repeat the two GPU commands with `--profile mixed`. Each full run checks the executable digest and compares its outcome with the recorded one. Use `--case invoice-03` for one question. The one-question run skips the full-set comparison.
