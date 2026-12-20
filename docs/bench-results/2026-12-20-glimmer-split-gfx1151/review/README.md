# Glimmer’s second blind review of WrenLore [PR 189](https://github.com/wrenlore/wrenlore/compare/06d6b7c...4ab6c33)

**20 December 2026 · OpenCode 2.3.2 · Skeptikal Strata on AMD Strix Halo gfx1151**

Glimmer recommended **Do not merge** after **12m41s**. It identified **one of the four original findings** by inspection and independently reproduced an additional bug in two option operations. The preview also voted to block and reproduced that extra bug. Both runs missed both database deadlocks and the weakness of the candidate's tests.

[Final answer in Glimmer’s own words](verdict.md) · [Original prompt](prompt.txt) · [Frozen rubric](rubric.md) · [Side-by-side measurements](comparison.json) · [Independent replay results](control-results/reviewer-4ab6c33.json)

## What the answer got right

A view save can finish after someone archives the whole collection. Glimmer correctly explained that the archive can happen after the request checks permissions and loads its context but before the transaction obtains the collection lock. The transaction verifies the row exists and omits the archive flag. It explicitly marked this as inferred. Its own probe paused earlier, during a property update. The page check stopped that attempt. I confirmed the narrower window separately with a view save. Glimmer overstated one consequence. A view save increments the view revision. It does not itself increment the collection schema revision.

Glimmer also devised a test for a renamed or archived option whose parent property has just been archived. It initially paused too early, before the parent check. Moving the pause to a later lookup exposed both stale writes. The reviewer restored its test file and reran all six supplied PR tests successfully. [Tool evidence](evidence.json)

## Independent checks after the review

I tested clean Git archives outside the reviewer. Each run used PostgreSQL 18 with pgvector, an isolated database and the frozen test helper. The reviewer's three temporary cases have distinct descriptive names in the replay so a shared original test title cannot mix the results up. Their executable bodies were preserved. The other three checks use the later regression suite from [63a5313](https://github.com/wrenlore/wrenlore/blob/63a5313/apps/server/src/core/collection/collection.integration.spec.ts) with instrumentation to record which database operation blocked and the result of each writer. The base has no first collection lock in these paths, so the observer takes the writer PID on its first locking repository call. The same test files ran against each revision. The model never saw these checks or the later commits.

| Concurrent operations | Base 06d6b7c | Candidate 4ab6c33 | Later fix 3974dda | Glimmer's finding |
| --- | --- | --- | --- | --- |
| View save and cell insert | Both succeed | Deadlock | Both succeed | Missed |
| Option rename and cell insert | Deadlock | Deadlock | Both succeed | Missed |
| View save after collection archive | Incorrectly allowed | Incorrectly allowed | Rejected | Correctly inferred |
| Option rename after parent archive | Incorrectly allowed | Incorrectly allowed | Rejected | Reproduced |
| Option archive after parent archive | Incorrectly allowed | Incorrectly allowed | Rejected | Reproduced |
| Earlier pause before parent check | Rejected | Rejected | Rejected | Successful control |

[Base](control-results/06d6b7c.json) · [Candidate](control-results/4ab6c33.json) · [Fix](control-results/3974dda.json) · [Option probes on base](control-results/reviewer-06d6b7c.json) · [Option probes on candidate](control-results/reviewer-4ab6c33.json) · [Option probes after fix](control-results/reviewer-3974dda.json)

The **view-save deadlock** is the regression demonstrated here. The option deadlock already occurred on the base in this replay. The blocked SQL in the option writer was the explicit update to the parent property's revision, before it appended the event. This refines the earlier description of how the cycle formed. Both deadlocks on the candidate returned PostgreSQL code 40P01.

The fourth rubric item concerns the race tests themselves. With the candidate’s two race tests copied to the base revision, archive-first passed. View-first failed on the missing references field even though the archive was rejected. Both pause before the transactional check. The model accepted the six passing tests as evidence for the race fix and missed this limitation. [Negative control](control-results/base-racetest.json)

## The numbers

Both used the original 321-byte prompt. OpenCode and the helper matched their frozen SHA-256 digests. Both started with a fully uncached 7,499-token review prompt. The earlier baseline is the **19 December preview**, not R2. The live experimental worker used the all profile for mixed-precision prompt processing with INT4 weights, DFlash-2 and xhigh reasoning. The context limit was 131,072. Temperature was 0.2, top-p 0.95 and top-k 20. Each run sampled its own tool sequence.

| Measure | Preview | Mixed precision |
| --- | ---: | ---: |
| Decision | Block | Block |
| Original findings | 0/4 | 1/4 inferred |
| Wall time | 21m14.32s | 12m41.34s |
| Review calls / tool operations | 65 / 74 | 43 / 47 |
| Review tokens generated | 25,485 | 15,533 |
| Reasoning tokens included | 14,667 | 9,096 |
| Fresh review input | 126,287 | 109,734 |
| Cached review input | 3,866,369 | 2,830,336 |
| Reused share of cumulative input | 96.84% | 96.27% |
| Longest review prompt | 110,776 | 96,682 |
| Cold opening prefill | 536.2 tok/s | 1,015.3 tok/s |
| Cold opening prefill time | 13.99 s | 7.39 s |
| Review prefill, weighted by time | 414.03 tok/s | 646.01 tok/s |
| Review decode, weighted by time | 37.56 tok/s | 38.37 tok/s |
| Median first streamed delta | 2.31 s | 3.37 s |
| All calls, including auxiliary work | 67 | 45 |
| All generated tokens | 27,713 | 17,559 |

**Where the 512.98 seconds went.** The review loop saved 135.16 s of prefill and 273.68 s of decode. The remaining 104.15 s comes from the difference in time outside those two review phases, including auxiliary inference and tool overhead. Figures round individually. A simple estimate at the preview's average decode rate puts 15,533 generated tokens at 413.52 s. Actual decode took 404.78 s. Fewer generated tokens therefore account for about 265 of the 274 seconds saved on review generation under that assumption. The same calculation for reading 109,734 fresh input tokens at the earlier run's prefill rate gives 265.04 s. The measured 169.87 s puts the difference at 95.18 s for that volume. About 39.98 s of the prefill saving is explained by the lower input count at the old rate. These are arithmetic estimates. Context length, generated text, tool outputs and speculative acceptance can all change the effective rates.

| Review time saved | Estimated from fewer tokens at the old rate | Associated with the different effective rate | Total |
| --- | ---: | ---: | ---: |
| Prompt processing | 39.98 s | 95.18 s | 135.16 s |
| Generation | 264.94 s | 8.74 s | 273.68 s |

The 104.15 s outside the main review phases includes work done by the model on other requests. Across the entire session, the two runs spent 172.25 s and 111.23 s respectively on auxiliary inference. That accounts for about 61 s of the residual. HTTP requests overlapped in the queue, so their wall durations cannot simply be summed.

**Conclusion.** This run took 40.3% less wall time. One sampled review per build cannot isolate the kernel's contribution or establish unchanged quality. To measure that contribution, replay identical tokenized prompts at matched cached-prefix lengths on R2 and the mixed build, alternate build order and fix output length. To assess review quality, use multiple fresh blind sessions and score their actual findings.

## Integrity and accounting

The clock ran from 20:03:15.808 to 20:15:57.144 UTC. Both containers used Docker network mode none. There were three Git commits and no remote. The only configured model was Glimmer. All 153 host samples observed one Glimmer GPU worker with no other GPU workers or picker connections. The disposable checkout ended clean.

All 45 streams reported HTTP 200 and completed. A single connection-reset warning appeared in the client log. The server and client totals agree for fresh, cached and generated tokens. Of the 45 calls, 43 matched completed OpenCode review steps one for one. The session title used 799 generated tokens. A separate background request used 60,154 input and 1,227 generated tokens. It had the same 19,660-token limit used by the preview's compaction. OpenCode recorded no committed compaction message in this run. Its role remains unconfirmed. The subsequent review request reused 60,160 of 63,238 tokens. The background work counts toward wall time and session totals. It is excluded from the review-only rates.

[Environment](isolation.json) · [Live worker](review-start.json) · [Client counters](measurements.json) · [Matched worker counters](telemetry.json) · [Full comparison](comparison.json)
