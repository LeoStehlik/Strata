# What changes when Glimmer reads a prompt at lower precision?

20 December 2026 · Skeptikal Strata · Tiercel · Radeon 8060S, gfx1151

Both R3 workers and R2 use the same INT4 weights supplied by Meta. R2 uses eight-bit activations. One candidate retains that precision and speeds up attention and the final layer. The R3 mixed worker uses both changes plus lower precision for most activation channels in the early part of long prompts. The end of the prompt and generation use native arithmetic. The model still relies on the earlier state, so rounding there can change which answer it chooses and how long it takes.

## What matched R2?

The eight-bit activation candidate matched all 4,839 generated token IDs in 65 requests. Each request also matched R2’s input digest, fresh and reused token counts, generation length and finish reason. The tests included 41 distinct tokenized prompts, repeated prompts, short capped generations and a deliberate cancellation. The comparison covers the sequences sampled by these tests. R2 itself gave wrong answers on some prompts.

| Candidate with native activations | Requests matched | Generated token IDs matched |
| --- | ---: | ---: |
| [Generation, cancellation and cache checks](wave-native-20.json) | 20/20 | 4,031 |
| [Long reads and follow-ups](wave-speed.json) | 21/21 | 729 |
| [Immediate answers](wave-direct.json) | 24/24 | 79 |

With the deployed mixed-precision worker the [immediate answers](all-direct.json) matched R2 on 21/24 sequences. Both scored 14/24. Two grades flipped in opposite directions and one answer changed from 5 to 6 when the correct value was 12. The fast worker reproduced all 24 sequences of the earlier mixed-precision version before wave32 attention was added. On the first uncached 8K, 32K and 64K source reads its generated sequences differed from R2 at every size. The source responses had a 96-token cap and no accuracy grade.

## Two prompts that changed grades

I chose the two cases where the faster worker and R2 got different grades under immediate, greedy answers. On the first, the accepted entries were 31 and 93. On the second, the log said the system was in state B with a count of 17. The policy directed it to inspect the bin below 18. The question asks for the operation name in text.

| Task | Expected | R2 immediate | Fast immediate | Native precision with xhigh | Fast with xhigh |
| --- | --- | --- | --- | --- | --- |
| Sum accepted units | 124 | 124 | 62 | 124 in 27.62 s | 124 in 85.75 s |
| Choose operation | `inspect_bin` | `scan_rack` | `inspect_bin` | `inspect_bin` in 174.92 s | `inspect_bin` in 99.39 s |

Both xhigh columns use the new attention and final-layer schedule. All four final answers matched the expected text. The mixed worker saved 0.46 s reading the first prompt and finished 58.13 s later. On the second prompt it saved 0.58 s reading and finished 75.53 s earlier. These wall times cover prompt reading and generation inside the isolated worker. The two examples show that an improvement in prompt throughput alone cannot predict time to a correct answer.

| Xhigh request | Native tokens | Fast tokens | Native prefill | Fast prefill |
| --- | ---: | ---: | ---: | ---: |
| Sum accepted units | 2,397 | 4,785 | 2.514 s | 2.056 s |
| Choose operation | 6,879 | 6,485 | 2.510 s | 1.934 s |

The faster prefill also changed the sequence that DFlash-2 had to predict. The model accepts a variable fraction of the draft tokens. On the sum, the mixed worker generated nearly twice as many tokens and accepted a smaller fraction of the assistant’s proposals. On the operation question the generated lengths were similar, but the mixed worker accepted a larger fraction of proposals and generated tokens more quickly. These are associations in the two runs. The tests did not hold the generated sequence fixed.

| Xhigh request | Native draft tokens accepted | Fast draft tokens accepted | Native decode | Fast decode |
| --- | ---: | ---: | ---: | ---: |
| Sum accepted units | 2,098 / 3,880 (54.1%) | 3,765 / 10,081 (37.3%) | 95.46 tok/s | 57.17 tok/s |
| Choose operation | 4,762 / 17,280 (27.6%) | 5,309 / 11,347 (46.8%) | 39.90 tok/s | 66.54 tok/s |

The earlier native 24-question run gave R2 15 correct and the previous split worker 14. Three questions went from correct to a cutoff, two from a cutoff to correct. Every visible answer on those native runs was correct. The limits prevented nine and ten answers respectively. We repeated the two selected prompts with 8,192 generated tokens available. All four runs matched their earlier token prefix through the first 4,096 tokens or the earlier end of sequence. All three of those earlier cutoffs became correct answers. The other questions still have their original scores. [Native candidate](wave-budget.json) · [Deployed binary](all-budget.json) · [Original fixtures and scores](../tasks/)

## What happened on ten repeats?

We turned sampling off and repeated both short questions ten times on each worker. All 40 greedy sequences matched that worker’s earlier answer. The native worker answered 124 ten times, and the mixed worker answered 62 ten times. The mixed worker picked the correct operation all ten times. The native worker missed it all ten times. With sampling enabled and ten different seeds, each worker gave several answers. [Per-question counts and rerun commands](METHODS.md#ask-it-ten-times)

## Source prompt timings

| Fresh source tokens | R2 control | Native precision with scheduling changes | Deployed mixed precision, earlier measurements |
| ---: | ---: | ---: | ---: |
| 8,192 | 11.366 s | 11.019 s | 8.415 s |
| 32,768 | 49.575 s | 47.587 s | 34.694 s |
| 65,536 | 108.874 s | 103.431 s | 77.604 s |

The R2 control and the native candidate each ran once per length in this session with the production Glimmer worker resident and idle. The native candidate ran first. All 21 input and output comparisons matched the new control. The scheduling changes raised prefill throughput 3.15%, 4.18% and 5.26% respectively. At 64K they saved 5.44 seconds. The paired measurements give a useful estimate, with limited evidence about run-to-run variation. [R2 control](stock-speed.json) · [Native candidate](wave-speed.json)

The earlier mixed column uses one first read at 8K and two reads at each larger size. Qwen was idle in memory during the earlier benchmarks. The corresponding earlier 64K R2 mean was 108.876 s. The 31.27 s saved on the mixed build came with changed predictions. All three columns use uncached input with matching token hashes, include preparing the checkpoint and exclude generation. [Earlier timed runs](../wave/README.md) · [Deployment evidence](service.json)

## What happened on the running service?

The [mixed worker on Tiercel](service.json) answered an 8,134-token prompt correctly twice, with **zero cached tokens** on both calls. A follow-up test hit the cache immediately before a forced close of the reasoning response, then missed after it. In a separate tool conversation the repeat reused all 4,654 prompt tokens, and the result turn reused 4,654 of 4,727. Check the cached input on actual requests before assuming a repeat is free. The speed comparison above always uses fresh input.

## Scope

The tests run directly against the executables in separate local processes. I kept the live worker available. The model weights, assistant and production picker configuration stayed fixed. The seed, prompt content, length allowance and spelling of a question all matter. Two deliberately selected cases at one seed cannot establish general quality parity. The [blind OpenCode review](../review/README.md) is a separate, single-run check of a real repository task. [Methods and repeat trials](METHODS.md) · [Paired checks](comparisons.json) · [Original wave32 study](../wave/README.md)
