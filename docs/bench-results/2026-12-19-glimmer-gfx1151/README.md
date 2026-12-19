# Muse Glimmer 1.5 on a single Strix Halo with Strata and DFlash-2

On 19 December 2026 we ran Meta’s packed INT4 30B model and its matching assistant through our Strata fork on a Ryzen AI Max+ 395 with Radeon 8060S. The worker runs HIP directly. We used the model implementation and kernels from [Francesco Moca’s Glimmer extension](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf). Strata owns the worker protocol, checkpoint loading, sampling, cache, HTTP interface and tool handling. See [the build and reproduction guide](../../MUSE_GLIMMER.md).

**Decision.** Keep this as an experimental third profile alongside the two Qwen builds. On the six direct-answer prompts, drafting preserved every output ID and accelerated generation. The gain varied sharply by prompt. The 19K follow-up exposed a separate cost. Glimmer reused all but 30 input tokens and still spent 43 seconds producing the requested word.

## Check the numbers without a GPU

From the repository root, run `python3 tools/tiercel/glimmer_report.py`. In an extracted preview, add `--package`. The latter also compares the included HIP worker with the digest in `BUILD.json` and the three native reports. The script reads only local files and uses the Python standard library. The recorded prompt and output digests let you check agreement across runs. To run fresh comparisons with your own weights and hardware, follow [the native and HTTP checks](../../MUSE_GLIMMER.md#how-to-check-it).

## Test conditions

- Linux x86-64, Ubuntu 26.04.1, kernel 7.0.0-48-generic, ROCm 7.14.1, gfx1151. Single serving slot, 131,072-token context allocation, 2,048-token prefill chunks, FP16 KV, four saved prompts, 4,096 MiB cache, GDSF on, 16,384 MiB host reserve.
- Based on Skeptikal Techie Strata v0.2.34 at `5f626d20f0fa`. The tested executable and server code are from `ca828e4a1792`. Two independent build directories produced the same binary, SHA-256 `abd2973a5a508db8e194fee9e293a0bb377df092d6663651d563e7426b2e28ac`. The final package adds the evidence and documentation.
- We verified the target and assistant against the pinned file manifest, 17,799,247,934 bytes including metadata. Weights stay outside the archive.
- **GPU load.** Qwen4 continued to serve live requests throughout much of the 400-token trial. It briefly went idle partway through the prose tests. The two sides of a pair can have different levels of contention. The two workers share compute and memory bandwidth. We sampled host counters and service CPU use every two seconds in [host.json](host.json). Treat the shared-GPU results separately from the shorter run with Qwen idle. The CPU activity count uses intervals with more than 200 ms of Qwen CPU time.

**Memory.** When the HTTP trial started, the host had about 100 MiB of swap in use. During the first image request this rose to 1.10 GiB. The running Qwen service accounted for about 1.00 GiB of that total at the time. This coincided with the first vision computation and overlapping Qwen traffic. The observation alone cannot isolate a cause or demonstrate a leak. The free-memory guard uses host MemAvailable, which remained above 32 GiB through this transition. The host returned to 56 GiB available after unloading Glimmer. Swap usage remained about 1.1 GiB then reached 1.25 GiB after two further model loads without any image requests. Those later loads also moved cold pages. Vision alone cannot explain all of this activity. It does not prevent Linux from moving cold pages to swap. Keep vision opt-in and avoid running two heavy inference workloads at the same time.

## With Qwen4 resident and idle

In a separate [short test](solo.json), Qwen4 used 0.014 CPU seconds in a minute of samples. We detected no concurrent Qwen requests. Each greedy prompt generated 128 IDs with drafting off and then on, reversing the order for maths. The assistant stayed loaded. **All 384 IDs matched** between the two runs of each prompt. The cold input prompts were 176, 199 and 172 tokens long respectively.

| Prompt | Draft off, tok/s | Draft on, tok/s | On / off |
| --- | ---: | ---: | ---: |
| Code | 13.76 | 40.13 | 2.92× |
| Maths | 14.17 | 69.73 | 4.92× |
| Prose | 14.09 | 22.58 | 1.60× |

We reused the direct-answer prompts from `glimmer_check.py` with temperature zero and disabled prompt reuse for all six requests. A separate 8,137-token prompt gave **531.39 fresh tokens/s**, including the cost of saving state. It used the same direct-answer wrapper around `"The code is ORANGE." + " Grey stone and a quiet sea." * 1138 + " What is the code? Just the word please."`. Its first token took 15.3131 seconds. An exact repeat reused every input token and delivered the first token in 0.0067 seconds. This is a synthetic native worker replay with a three-token completion. It excludes HTTP, the client and a normal reasoning turn.

## Does speculative decoding change the output under shared load?

We tested three paths. First we loaded only the target. Then we loaded the assistant, turned drafting off and on for each prompt, and reversed the order for the sampled runs. Every request started without prompt reuse. Each task ran greedy and again at temperature 0.8, seed 42, top-p 0.95 and top-k 64. We forced the direct answer header in these six pairs to isolate decoding. We compared the entire sequence of generated IDs including the stop token when present. We did not grade the answers in this speed check.

| Prompt | Temperature | IDs | Target alone, tok/s | Draft off, tok/s | Draft on, tok/s | On / off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 0 | 400 | 9.89 | 9.83 | 41.89 | 4.26× |
| Code | 0.8 | 400 | 10.31 | 9.85 | 44.85 | 4.55× |
| Maths | 0 | 400 | 10.02 | 10.12 | 56.68 | 5.60× |
| Maths | 0.8 | 400 | 10.06 | 9.86 | 48.48 | 4.92× |
| Prose | 0 | 253 | 10.05 | 10.23 | 22.41 | 2.19× |
| Prose | 0.8 | 151 | 10.63 | 14.10 | 20.28 | 1.44× |

All 2,004 IDs matched across the three paths. The code and maths cases reached their 400-token limit. The story ended earlier. The raw rows in [plain-only.json](plain-only.json) and [native.json](native.json) contain the prompt and output digests, stop reasons, accepted draft counts and timings. Decode rate divides the count of output tokens by the worker’s decode time.

### Numerical control

We also fixed the input to 256 tokens of Python from the checking script. Its little-endian uint32 token ID digest is `be8f7c1a3ebbbc95f40260fb931b6161a68cd2112a6b40d1f6df560d6b38b7c1`. We compared 202,048 FP32 vocabulary scores per position against single-token HIP execution without the assistant. Each of the nine other GPU paths matched all 51,724,288 scores bit for bit. We tested widths 1, 2, 5, 13 and 16 with and without the assistant. See [numerics.txt](numerics.txt).

The independent CPU calculation differed. It picked the same top token at 245/256 positions on that sample. Mean KL divergence was 0.02729 and perplexity was 3.7743 on CPU and 3.7077 on HIP. On [a separate 32-token input](reference.txt) the reference and HIP matched at 26/32 positions. These controls demonstrate agreement between the tested GPU execution paths. They cannot establish CPU equivalence, general reasoning quality or equality with another framework.

## Can it resume an agent conversation?

### Native worker

| Request | Fresh tokens | Cached tokens | First token, s | Fresh tok/s |
| --- | ---: | ---: | ---: | ---: |
| A from cold | 8,192 | 0 | 16.4769 | 497.2 |
| B with an early fact changed | 8,192 | 0 | 19.6243 | 417.5 |
| Return to A | 0 | 8,192 | 0.0250 | — |
| Cancel during prefill of C | 2,048 | 0 | Cancelled | — |
| A with follow-up after cancellation | 21 | 8,192 | 0.5592 | 37.6 |
| Same follow-up from cold | 8,213 | 0 | 19.1076 | 429.9 |
| Return to B | 0 | 8,192 | 0.0202 | — |

A and B started with different project codes. We verified each returned sequence against its cold output. Cancelling C before its first output left A available. We asked for the code backwards on the follow-up, checked the answer and compared every generated ID against an uncached control.

### HTTP service

We used the packaged server over authenticated loopback. Missing credentials were refused on the model list. The [request log](http.json) contains usage counters and times. The packaged Python check completed all 16 requests and saved its passing result. I edited a separate local shell wrapper while it was running, so that shell reported a syntax error after the check had finished. The packaged checker ran unchanged. The [eight text-only checks](text-check.json) then passed again with the standard text-only launcher while Qwen was idle, with a clean client exit. We checked streaming arithmetic, automatic and named calls with an integer argument, two different tool results, automatic and required selection between read and edit, Anthropic Messages and three still images. The red and blue cards had the same geometry and prompt token IDs. Changing the pixels forced a fresh read. Returning to red reused the saved prompt and produced the right colour.

| Prompt | Input | Cached | Generated | First visible text, s | Total, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 19,090 | 0 | 181 | 47.152 | 47.153 |
| B, different fact | 19,090 | 0 | 136 | 45.887 | 45.888 |
| A restored | 19,090 | 19,090 | 181 | 5.180 | 5.181 |
| A with new instruction | 19,120 | 19,090 | 1,034 | 43.111 | 43.244 |
| B restored | 19,090 | 19,090 | 136 | 3.918 | 3.920 |

Times to first visible text include reasoning. The long prompts contain repeated filler and a fact near the start. Only a new conversation or a changed fact was expected to read the entire prompt. A high reuse fraction leaves the cost of generating the next response untouched.

### OpenCode 1.19.6

The read exercise used a new inventory number. The client read `ticket.json` once and finished with `17-QK-9651-T 21`. It also sent a short progress message. The return turn reported 3,320 cached input tokens.

In the edit exercise, the original function passed 3/8 checks. Two fresh client sessions after the header fix both called `read` and `edit` and produced the same file. Each passed 8/8 checks and preserved the signature and docstring. One session tried to list the directory first. The client denied it, then the model read the requested file successfully. Elapsed times between client events were 11.76 and 13.48 seconds. These runs shared one warm server. They are separate sessions with the original file restored.

Earlier attempts exposed three problems. The first client run needed Strata to recover the tool name from the call ID. The initial edit permissions in our harness also rejected an absolute path, so we corrected the file rule. In a subsequent trial the model tried `read.read`, an undeclared tool, and stopped without fixing anything. A retry already passed before the constraint. We now constrain the generated recipient and invocation header together and reject undeclared calls in the parser. The two clean reruns show that a real tool workflow still works. They cannot establish a change in the model’s success rate.

The [two exercises](opencode/README.md) include their provider settings, input files, task wording and checks. We used isolated client homes with no access to the normal working repositories. The [client evidence](opencode.json) records actions and counters without tool payloads or generated reasoning. The elapsed time between the first and last OpenCode events excludes client startup. These are small integration checks. They do not predict the result of a larger coding benchmark.

## What we verified and what remains open

- All 11 Glimmer CTests passed on this machine. The sharded [Strata checks](checks.json) recorded 15,723 passes, zero failures and 297 skips. The 18 Glimmer server tests are part of that total. The eight Glimmer profile and download tests ran separately. The aggregate uses the final server rerun and earlier unchanged suites. We reran terminal-sensitive tests with a non-dumb TERM and a signal test in the foreground. Metal, CUDA and the optional external suite did not run.
- The tokenizer matched 33 fixtures, the chat template matched 13 and the image grid matched 403. The fixtures come from the pinned model implementation.
- This benchmark did not cover a long-running soak, simultaneous decoding, video, SSD persistence or live chat routing. The largest HTTP request in this run was 19,120 tokens. The configured context window is an allocation limit.
- For a sustained performance comparison, repeat the longer measurements with Glimmer alone, track host memory over time and grade a frozen coding task. A separate [local OpenClaw smoke check](openclaw.json) confirmed that an authenticated gateway request reached Glimmer and returned the expected arithmetic answer. It measures routing only. The private Discord router and credentials stay outside the release.
