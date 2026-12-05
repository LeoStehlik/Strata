# Qwen4 Titus T2 on Tiercel, 5 December 2026

The corrected Strata build passed **8 of 14** hidden checks on the frozen coding task. The original port passed **1 of 14** with the same seed schedule. The corrected run produced a patch after 53m55s and timed out at one hour. All six remaining failures exercised sqlite-utils’ legacy upsert implementation. Existing regression tests passed 157/157. The HIP adapter and the published PyTorch adapter selected the same next token on 10/10 test prefixes when run on the same backbone. The strict whole-model numerical check still fails. The paired Talus backend with the same frontend passed **1 of 14**.

The original Qwen4 T2 OpenCode attempt on the sqlite-utils bulk-upsert ticket reached the one-hour deadline with no patch. Its five 24,576-token generations accounted for 46m20s. Talus T2 completed the ticket on the same machine and GGUF in 21m54s. Neither historical run recorded a seed. We investigated the gap on the 128 GB Ryzen AI Max+ 395 using Strata v0.2.27, two passes, UD-Q4_K_XL, and the released alesha-v3 checkpoint.

## What changed

* The native recurrent entry now preserves the learned per-stream normalization when it matches the previous pass to the anchor. An extra RMS division had been inherited from the compact AMD kernel and was present in the independent Talus port. The HIP test now calls the published PyTorch implementation on both normal and quiet streams.
* The HTTP server now encodes the standard Qwen4 conversation one protocol segment at a time. Previously, a tool result ending in a newline could merge with a template newline under BPE. All nine recorded OpenCode requests now match both the official Qwen tokenizer and Titus’s chat helper, across 113,330 aggregate input IDs. Custom templates retain their own instructions.
* On the original 20.9K-token request, a cold four-way replay crossed the old and corrected kernel with the old and corrected input IDs. The first-token argmax was the same in all four arms. With native seed 17, temperature 0.2, top-p 0.95 and top-k 20, independently changing either the kernel or the encoding changed the 256-token continuation. The streams shared four to 28 initial generated tokens, depending on the other setting.
* Active Titus passes round inputs and outputs at the same five adapter boundaries as the serving plugin. Inside each operator the learned updates run in FP32.
* The sampler now applies temperature and min-p before top-k/top-p. Across 2,944 seeded GPU draws from reference-filtered distributions, the corrected sampler chose the expected token every time. The old order chose a different token in 261 of 1,920 draws on the default kernel across fifteen cases. The controls use the same native RNG for both distributions.
* A genuine tool-start token inside reasoning now opens a tool call. Ordinary tokens spelling the same markup remain reasoning text. The regression covers incremental arguments and multiple functions per frame.
* The frozen client sends a total limit of 32,768 and supplies no independent thinking budget. The released vLLM request protocol passes an unset budget through to its sampler. Strata previously injected a thinking close and wrap-up at 24,576, reserving 8,192 for the answer. The Titus-specific default now follows the reference. Explicit client budgets and the administrator’s `answer_room` setting remain available.

For the serving protocol we inspected the Linux amd64 image `docker.io/vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`. Its Qwen4 streaming parser was run directly. Its OpenAI request protocol passes `thinking_token_budget=None` to the sampler when the client omits the field.

A cold native replay reproduced the terminal call and recorded its output IDs. We reconstructed the exact 85,240-token input to the last FP32 turn from the independent session history, verified its hash against the native wire, and appended the 13,073 reasoning IDs preceding the call. From that cold 98,313-token prefix the FP32 engine generated 58 IDs. The first was the tool opener (rank 1, probability 0.607 before temperature or filtering). The result contained the original 179 bytes, the real tool closer and EOS, with no thinking closer. With the preceding reasoning supplied, the original parser delivered zero calls and the corrected parser delivered `read`. The replay records what this cold continuation emitted. The archive retains the historical text and count, so its original token IDs cannot be directly inspected.

## Which reference was used

The GPU operator probe loads the released checkpoint and runs the actual PyTorch adapter named by the model card. The full-model CPU reference reads the identical GGUF weights, runs the Transformers decoder and calls Titus's four-stream entry and four active mixers. The independent computation covers the stock path, the repeated core, the coda and all 248,320 output logits. On two short inputs we also ran the original FP8 weights with BF16 activations on CPU. This uses different arithmetic from the published H100 serving setup. [Pinned model card](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/blob/7b08957d6bf36562a825e3c248285c37f6c361b6/README.md) · [Titus implementation](https://github.com/jasontitus/loopedqwen/tree/33bc0dacf2509f761767db10661c7701b78a5907/vllm_looped_qwen38) · [Local reference and build instructions](QWEN4_TITUS_GGUF_HIP.md)

Across ten fixed input prefixes the corrected T2 engine and same-GGUF FP32 reference agreed on eight next-token argmaxes. Stock agreed on seven. A six-position teacher-forced check agreed at all six positions for a 182-token coding prompt and a 511-token OpenCode excerpt. On the 2,057-token archived prompt, the reference ranked the six native choices 9th, 1st, 5th, 1st, 2nd and 2nd. Native and FP32 diverge already in the first traversal of the base model. At layer 11 their router-input relative L2 distance was 0.0540 on 254 prompt positions. Substituting Talus for Strata gave 0.0574. Layer 11 precedes the adapter.

On the eight input prefixes shared with the archived Talus logit probes, the observed native Strata BF16 adapter and Talus each matched the independent FP32 GGUF next-token choice 7/8 times. Mean total variation from that reference was 0.0312 for Strata and 0.0358 for Talus. This comparison checks the recorded input IDs and all 248,320 logits. The eight prefixes are a small sample, and the historical Talus probe used fewer resident experts.

The author’s H100 scorecard reports 29/60 LiveCodeBench v6 problems solved by both stock and pure-recurrence T2, with 40/60 at T3. The advertised 18.33-point gain belongs to T3. Here the success criterion for T2 is faithful execution and a usable OpenCode run. [Author’s per-arm scorecard](https://github.com/jasontitus/loopedqwen/blob/33bc0dacf2509f761767db10661c7701b78a5907/runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md)

## Frozen coding trial

Each arm used a fresh checkout of sqlite-utils at 8c3da23, the same prompt (SHA-256 `6e4740e01cdea0e9f5968f444bf33f85160cd2067a2ee9266661420fcba97d87`), OpenCode 2.3.2 and a network-isolated test container. The hidden grader checked the produced diff after the agent exited or its one-hour limit expired. An independent probe counted the SQL writes needed for 200 mixed-shape rows. This distinguishes a correct patch at timeout from a completed agent session. [Frozen task and grading harness](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff)

In the new Strata arms, the first native request used seed 1701 and the first task prompt used seed 1702. Subsequent requests advanced the seed by one. All 10,240 experts were resident, model and suffix drafters were off, KV was int8, and prefill chunks held 4,096 tokens. All arms used the frozen benchmark’s temperature of 0.2 and the same output limits. After the models take different tool actions, the same request ordinal no longer represents the same input.


| Seeded OpenCode arm | Hidden acceptance | Wall time | Recorded output tokens | Writes for 200 rows | Session outcome |
|---|---:|---:|---:|---:|---|
| Stock Qwen4, adapter unloaded | 14/14 | 60m 00s | 125,730 | 2 | Timed out |
| Qwen4 T2, original port | 1/14 | 60m 00s | 90,932 | — | Timed out |
| Qwen4 T2, FP32 entry and prompt fixes | 1/14 | 41m 55s | 64,992 | — | Agent exited |
| Qwen4 T2, corrected Strata build | 8/14 | 60m 00s | 90,498 | 200 | Timed out |
| Qwen4 T2, Talus backend with the same frontend | 1/14 | 60m 00s | 118,020 | — | Timed out |

Historical comparison on the same ticket and machine used unrecorded seeds. Qwen3.8 Flash-Next T2 scored 14/14 in 10m39s with 16,822 output tokens and 200 writes. Talus Qwen4 stock scored 14/14 in 20m37s with 52,090 output tokens and two writes. Talus T2 scored 14/14 in 21m54s with 39,266 output tokens and 200 writes. The original unseeded Strata T2 run scored 1/14 at the deadline. The workload has multiple valid solutions. The grader measures correctness, the SQL probe measures how each solution handles a batch, and OpenCode's exit status describes the session lifecycle.

Each score is one trajectory. The new runs had exclusive access to the inference GPU. Some numerical diagnostics and builds shared the host CPU during parts of the stock and development trials. The one-hour deadline applies to wall time. Use these timings as observations from the trials.

## Precision at the five trained operators

The published vLLM model uses BF16 hidden states. At each active entry or mixer the author converts its inputs to FP32, evaluates the gated update, then returns the result in the input dtype. The port now reproduces those conversions and the author's order of operations when combining the three learned gate terms. T2 traverses base layers 0–11 once, 12–27 twice and 28–39 once. It has four independently stored streams and no active LoRA projections for this checkpoint. The startup line gives the actual coda depth, boundary precision and sampling order.

We ran the native model three ways over the same inputs and GPU backbone. The first used the HIP adapter. The second copied each active operator's inputs and result to a host process, checked them against the original PyTorch, and returned the unchanged native result. The third substituted the original PyTorch result at that same point in the model. The same test covers prefill and token generation.

| Adapter activation dtype | Next-token agreement with real PyTorch substituted | Identical six-token continuations | Unchanged-logit controls |
|---|---:|---:|---:|
| FP32 | 9/10 | 7/10 | 10/10 |
| BF16 | 10/10 | 8/10 | 10/10 |

With BF16, 244 of 182,149,120 compared activation elements differed across 440 effective operator calls. The largest absolute difference was 0.00390625. The 2,057-token case still had total-variation distance 0.1297 between full next-token distributions after substituting PyTorch. The two independent FP32 reductions can straddle a BF16 rounding midpoint, and differences can propagate through expert selection. These results establish agreement at the tested operators and quantify the remaining predictive differences. The CPU PyTorch backend, Tiercel GGUF, and the original Hopper FP8 deployment use different arithmetic.

## Reasoning and tool calls

The server now uses the generated token IDs to distinguish an actual tool delimiter from ordinary BPE pieces that spell the same text. In the serving image's Qwen4 grammar, a real tool-start token can end reasoning and begin a tool call even when the model omitted a separate thinking-end token. A string quoting that syntax in reasoning stays text. The strict offline Qwen checkpoint decoder separately requires a closed thinking block. The relevant comparison for OpenCode is the streaming server.

The 41m55s FP32 run ended with 54,628 reasoning characters, a complete `read` frame at the end, and no visible answer or new tool invocation. Its original output IDs were unavailable. Replaying those exact bytes with a genuine tool delimiter produced one `read` call in both the corrected HTTP parser and the unmodified vLLM streaming grammar. Encoding them all as ordinary BPE produced zero calls in both. The old parser delivered zero calls in both encodings. The HTTP regression also checks ordinary text inside a real parameter, keeping names and streamed JSON arguments usable in OpenCode. [HTTP coverage](../terminal/serve/test_qwen4_serve_e2e.py)

Across the FP32 trial's 24 issued main-task requests, the corrected input IDs matched the Qwen reference up to 85,240 tokens. Stock Qwen4 also reached the 24,576-token reasoning ceiling twice with the adapter completely unloaded. Reaching that ceiling and losing a tool call are distinct observations.

## Reproduction and limits

The frozen agent requested high reasoning, temperature 0.2, top-k 20 and top-p 0.95. The published vLLM sampler applies temperature and min-p before top-k/top-p. The original GGUF engine applied temperature afterward. This changes which tokens are eligible to sample even with identical logits. The new GGUF HIP behavior applies to an active Titus pass. The original Strata rule remains available with `STRATA_TITUS_VLLM_SAMPLING=0`. Set `STRATA_TITUS_ACTIVATION_DTYPE=float32` to reproduce the unrounded activation control. The underlying RNG, bounded top-k implementation and device precision are specific to Strata. [Titus engine playbook](https://github.com/jasontitus/loopedqwen/blob/33bc0dacf2509f761767db10661c7701b78a5907/docs/QWEN4_ENGINE_OPTIMIZATIONS.md)

We supplied the real input lengths and all logits to the repository's strict Q4 comparison. Against the independent FP32 GGUF forward, both final T2 and stock matched 7/9 short-prefix argmaxes. Their mean KL divergences were 0.0457 and 0.0448 respectively; the threshold is 0.0005. At the one 2,057-token prefix, final T2 matched the argmax with KL 0.898. Stock differed on the argmax with KL 0.552. Both exceed the 0.002 long-prefix threshold. A separate original-FP8-weights CPU check on two short prompts agreed with Strata T2's top choice on both. An H100 replay would be needed to measure direct parity to the published FP8 serving hardware. [Build and verification commands](QWEN4_TITUS_GGUF_HIP.md) · [Numeric receipts](../engine/tools/titus_gguf/gfx1151-reference-results.json)

### What the coding traces establish

The original port and the corrected Strata build each used 60 minutes and produced about 91,000 recorded output tokens. The original left the tracked checkout unchanged. The corrected build edited the implementation at 53m55s. Its modern upsert path handled the tested mixed-column cases. All six remaining failures were on the optional legacy upsert path. The probe counted 200 SQL writes for 200 mixed-shape rows.

The corrected build used two entire 32,768-token answers without issuing a tool call on either. OpenCode continued afterward. Two earlier turns naturally closed their reasoning and issued tool calls after 7,806 and 12,635 reasoning IDs. Repeated 16-token windows made up 0.9% and 1.8% of those reasoning bodies. No historical 24,576-token cutoff was injected in this run.

In a separate conditional test we gave the engines 30,961 identical IDs, including 9,216 tokens from a recorded repetitive passage. Across the next 512 tokens, every 16-token window in each continuation already appeared in the supplied reasoning. This held for Strata FP32, Strata with BF16 adapter boundaries, and Talus at temperature 0.2. With the FP32 Strata arm at temperature 1.0, all 512 windows still repeated. The first 128 IDs in each arm matched the corresponding re-encoded historical continuation. This identifies a shared failure mode once the history contains the repetition. It does not identify which first decision led the original model into it.

The final CPU cross-check ran the full quantized model again using BF16 residuals. Native T2 matched its next-token choice on the coding prompt and on the 2,057-token excerpt. It diverged on the 255-token excerpt. Their respective total variation distances were 0.00155, 0.313 and 0.271. The FP32 compatibility fixture still produced exactly the previously recorded stock and T2 file hashes.

### Regression coverage

The numerical fixtures cover 72 checks per precision, three GPU sampler dispatch paths, and an old/new binary comparison on the Qwen3.8 Flash-Next adapter. Flash-Next's outputs were byte-identical across the two binaries (SHA-256 `6d0ffc3758df799b7b131b1e8e133b4c7168cf76b02327714110984c263b890e`). The focused Qwen4 HTTP tests include streaming, tool markup as ordinary data and protocol tokens, and the settings for an explicit thinking budget. The repository-wide check has two pre-existing failing groups on this machine: four UI/packaging tests in py-tests and the keep-symbols test in py-tools. We reproduced those failures on the baseline checkout.

We also ran the original Titus PyTorch operators on Tiercel’s Radeon 8060S using ROCm PyTorch 2.9.1+rocm7.2.1.gitff65f5bc. Both precision modes passed all 72 operator checks. In BF16, 34,037,431 of 34,037,760 active output elements matched the native HIP port exactly. The largest absolute difference was 0.0078125. In FP32 the largest absolute difference was 2.38e-07. This comparison uses the same GPU for both implementations. The full-model substitution and coding results are reported separately above.

### Paired Talus run

The Talus two-pass engine used the same corrected Strata HTTP server, starting prompt IDs, seed schedule and time limit as the corrected Strata engine. It passed 1/14 hidden checks and 157/157 existing regression checks. The run recorded no source edit. The earlier 14/14 Talus run used an unrecorded seed and a different frontend. A single trial per configuration measures the agents’ output on this ticket and cannot establish average coding performance.

| Talus T2 engine log | Initial task prompt | Output tokens on finished requests | Time generating | Weighted decode rate | Longest finished generation |
|---|---:|---:|---:|---:|---:|
| Earlier Talus run | 6,144 | 39,302 | 18m03s | 36.3 tok/s | 5,646 |
| Paired Talus run | 6,209 | 122,916 | 58m09s | 35.2 tok/s | 32,768 |

These counts come from completed native timing lines, including any auxiliary requests logged by the engine. The coding table uses OpenCode’s recorded output. The two counters cover different events. The earlier Talus run made its first source edit after 9m03s. It used automatic prefill chunks up to 16,384 tokens, while the paired trial used 4,096 to match Strata. The frontend, seed and prefill settings changed together, so this comparison cannot attribute a different tool choice to any one of them.

### Second implementation task in WrenLore

Given the shared editor utility and React hook from the parent of WrenLore PR #154, the repaired engine scored **11/13** on the independent clipboard grader and failed a separate TypeScript contract check. The unmodified parent scored **6/13** and the shipped code scored **13/13** with a clean type probe. The agent made its first edit after 10m31s and recorded 31,938 output tokens before the 20-minute cutoff. Its patch handled denied writes and cleaned up the temporary textarea. Changing the public fallback from void to boolean broke the refusal contract, and an empty clipboard object bypassed the hook’s fallback. A fresh replay of all three snapshots reproduced the scores and type outcomes. No Flash-Next clipboard arm was run. [Prompt, patches and replay instructions](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff/blob/main/docs/titus-t2.md)

### Serving regression suite

The completed `python tools/check --only py-serve` run passed **2,714** tests in 15m06s, with **0 failures and 27 skips**. The custom-template fixture corrected at 1a0541b52 is included. All 28 focused rendering and HTTP checks had also passed separately. The [machine-readable receipt](../engine/tools/titus_gguf/gfx1151-reference-results.json) includes the reasons for the skipped tests.

The final docs check identified two Titus environment settings missing from the engine register. After adding their entries, all seven docs checks and all 17 register tests passed. The broader repository check had five failures also reproduced on its baseline. Three were light-theme tests, one covered HIP package selection and one covered the keep-symbols tool. In a separate attempt with PyTorch available, the optional group collected no runnable cases because the DFlash2 lab fixture was absent and the Trellis checks are standalone scripts.

### Production endpoint after testing

Tiercel is back on Qwen3.8 Flash-Next UD-Q4_K_XL. The v0.2.27 release binary loaded the Flash-Next checkpoint at 6dd1db3 with **T=2, core layers 16–31, eight coda layers and 210 active LoRA hooks**. The persistent service is enabled and uses a separate T2 spill directory. On 5 December at 22:14 UTC, the configured OpenCode provider on Kobe listed the single expected model, reported a 262,144-token context and returned HTTP 200 with the correct arithmetic answer. [Deployed binary and adapter hashes](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff/blob/main/results/titus-t2/production.json)
