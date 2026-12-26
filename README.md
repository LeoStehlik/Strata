# Skeptikal Strata for AMD Strix Halo

**v0.2.34 · Qwen4 and Flash-Next R2.2 · Glimmer R5.3 preview · Linux x86-64 · Radeon 8060S (gfx1151)**

[**Qwen downloads**](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-gfx1151-r2.2) · [**Glimmer R5.3**](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.3) · [Qwen setup](docs/SKEPTIKAL_TECHIE.md#runtime) · [Glimmer setup](docs/MUSE_GLIMMER.md#install-the-linux-binary)

I’m Leo, the Skeptikal Techie. I maintain this independent fork of [Niko Veit’s Strata](https://github.com/Niko1221/Strata) for the Radeon 8060S in AMD’s Strix Halo. I build and test it on Tiercel, my Ryzen AI Max+ 395 with 128 GB of unified memory.

I care about how long an agent takes to get the job done. That includes reading a long prompt, calling tools and picking up a conversation again. Below you’ll find the binaries I tested, the numbers and the checks you can run yourself.

**Choose one Linux build.** Qwen4 and Flash-Next are stable. Muse Glimmer 1.5 is a preview. Each archive has its own launch settings. You supply the weights and ROCm runtime.

| Linux download | Model | What's enabled |
| --- | --- | --- |
| [Qwen4 Q8_0 + BF16 R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/download/skeptikal-techie-v0.2.34-gfx1151-r2.2/skeptikal-strata-v0.2.34-gfx1151-r2.2-qwen4-q8-bf16.tar.gz) | Qwen4-35B-A3B, Q8_0 backbone and BF16 per-layer embeddings | One pass, MTP depth 3, verified HIP projections, 8 GiB conversation cache, GDSF eviction and short prefix checkpoints |
| [Flash-Next T2 R2.2](https://github.com/LeoStehlik/skeptikal-strata/releases/download/skeptikal-techie-v0.2.34-gfx1151-r2.2/skeptikal-strata-v0.2.34-gfx1151-r2.2-flash-next-t2.tar.gz) | Qwen3.8 Flash-Next UD-Q4_K_XL with Alexey Fateev’s loop adapter | Two passes with corrected GDN head order and DFlash2 up to eight tokens. Adaptive windows are opt-in with `--hybridspec`. |
| [Muse Glimmer 1.5 R5.3 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/download/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.3/skeptikal-strata-v0.2.34-gfx1151-glimmer-1.5-int4-r5.3.tar.gz) | Meta Muse Glimmer 1.5 30B INT4, packed safetensors | Native W4A8 for every prompt. 131,072 tokens, xhigh reasoning, optional DFlash-2. |

## December 26 · Qwen R2.2 and Glimmer R5.3

**I asked for a verdict of `merge` or `hold`. Our server accepted `{"outcome":3}`.** The installed Python environments lacked the schema validator. The new packages install it and refuse strict requests when it is missing. In the Responses API, text between tool calls also stays in order. Our replay went from **224/480 to 480/480** correctly ordered sequences in JSON mode.

Flash-Next now checks which image a draft row belongs to. Glimmer honours `cache_prompt: false`. Qwen4 and Glimmer keep their measured GPU workers. Install the new Python requirements even if you have the weights already.

[What we changed](docs/STRIX_MAINTENANCE.md) · [Test cases, raw measurements and verification](docs/bench-results/2026-12-26-strix-api/README.md)

## December 25 maintenance releases

**The first request came fifth.** While one job held the GPU, the next request sent a keepalive and lost its place in line. We fixed that in both servers. In a six-request replay the first request came first again. The downloads include [the replay and exact test conditions](docs/STRIX_MAINTENANCE.md).

**Qwen4 R2.1** keeps the R2 executable. It preserves XML inside file writes, including streamed tool arguments. **Glimmer R5.2** keeps the R5.1 server fixes for literal source markup and nullable strings in tool calls. Both releases finish HTTP/1.1 streams explicitly. Flash-Next stayed on R2 until the December 26 release.

## Qwen R2 on Strix Halo

**Flash-Next had 46 of 48 value heads in the wrong slots.** The two-pass adapter and the base model number them differently. R2 lines them up at load time. I checked all 17,918,976 adapter values on the GPU. Keep the weights and start a fresh session. The old and corrected layouts both scored 9/12 on a short reasoning check.

**Qwen4 saved 7.90 seconds across 15 requests.** I ran the packaged launcher four times, reversing the order for the second pair. Reading 304,135 cold source tokens and answering three follow-ups took 200.72 seconds with the older paths and 192.81 with R2. All 240 generated token IDs per run matched. On a cold 131,072-token read the median prefill went from 85.70 to 82.45 seconds.

Both profiles enable Wave32 INT8 attention and split selection across workgroups at long contexts. The new Qwen4 kernel checks its first result for each supported shape against rocBLAS before use.

[Get started](#qwen-quick-start-for-v0234-r2) · [Measurements and controls](docs/QWEN_R2.md) · [Raw results and verifier](docs/bench-results/2026-12-22-qwen-r2-gfx1151/README.md) · [Switches and rollback](docs/SKEPTIKAL_TECHIE.md#what-changed-in-qwen-r2)

## Muse Glimmer 1.5 on Strix Halo

**I took the faster prompt reader out.** On [72 synthetic questions with fixed tool results](docs/bench-results/2026-12-25-glimmer-r52-gfx1151/README.md), I forced Glimmer to answer immediately. Native got **60 right** and mixed got **53**. With the usual xhigh reasoning, both got **72/72**. Those are two ways of asking the same questions. Neither measures everyday chat quality.

**The cost at 65,536 tokens was 26.3 seconds.** In the [R5 source test](docs/bench-results/2026-12-22-glimmer-r5-gfx1151/README.md), native took 100.62 seconds and mixed took 74.32 seconds on average over two cold reads each. [R5.2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.2) ships just the R5 native worker, rebuilt byte for byte. It keeps the INT4 weights, eight-bit activations, packed global KV, DFlash-2 and ordinary RAM prefix reuse. The experimental edit checkpoints stay out.

**Already running [R5.1](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r5.1)?** Use `--precision native` for the same arithmetic or [install R5.3](docs/MUSE_GLIMMER.md#install-the-linux-binary) in a fresh directory. The old unsuffixed executable used mixed precision. Regenerate saved profiles after upgrading.

**R4 introduced packed snapshots.** With a deliberately tight 640 MiB cache, R3 missed all six returns across three 8,192-token conversations. R4 hit all six. This checkout keeps [Gufo 0.1.1](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/e88cc56961804482520df82a85ec7bebe83a6dea) and the [R4 numerical safeguards](docs/bench-results/2026-12-21-glimmer-r4-gfx1151/README.md).

### Earlier R3 preview

**Another 31 seconds off the same 65,536 tokens of source code.** R2 took 108.88 seconds to read them. R3 took 77.60. Both numbers are averages of two uncached reads on my Ryzen AI Max+ 395. The clock stops before generation.

| Fresh source tokens | R2 tok/s | R3 mixed tok/s | Seconds saved | Reads R2 / R3 |
| --- | ---: | ---: | ---: | ---: |
| 8,192, first request after loading | 717.39 | 973.53 | 3.00 | 2 / 1 |
| 8,192, worker already warm | 710.14 | **1,013.08** | 3.45 | 3 / 3 |
| 32,768 | 660.89 | 944.52 | 14.89 | 2 / 2 |
| 65,536 | 601.93 | **844.50** | **31.27** | 2 / 2 |

The weights are the same. We changed how the Radeon 8060S handles attention and how many bits it uses while reading a long prompt. [The GPU work and timing records](docs/bench-results/2026-12-20-glimmer-split-gfx1151/wave/README.md) include all three builds and the cost of loading them.

**R3 introduced a choice.** The R3 preview started in mixed precision. That can change the answer even with sampling off. On 24 short questions it got one more right and one more wrong than R2. Both scored 14/24. For native activation precision, add `--precision native`. That worker matched all 4,839 generated token IDs in 65 R2 comparisons. [See the answers and limits](docs/bench-results/2026-12-20-glimmer-split-gfx1151/precision/README.md).

**A real task.** I gave Glimmer a blind code review in OpenCode. It said **do not merge** in 12m41s. The December 19 preview took 21m14s. The new run used 22 fewer model calls, found one of four target issues and reproduced an extra bug. Both missed two deadlocks. [What the model checked and where the 513 seconds went](docs/bench-results/2026-12-20-glimmer-split-gfx1151/review/README.md).

[Download R3](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3) · [Setup and source builds](docs/MUSE_GLIMMER.md) · [R2 vs the first preview](docs/bench-results/2026-12-20-glimmer-prefill-gfx1151/README.md) · [Original Glimmer kernels by Francesco Moca](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf)

### Generation with DFlash-2 on the original preview

I asked Glimmer to work out when two trains would meet, implement a cache in Python and write a story about a lighthouse keeper who finds a sealed letter on the beach. I ran [each prompt](tools/tiercel/glimmer_check.py#L27-L32) twice with the DFlash-2 assistant loaded, once with drafting on and once with it off.

| Tokens/sec | Off | On |
| --- | ---: | ---: |
| Two trains | 14.17 | **69.73** |
| Python cache | 13.76 | **40.13** |
| Lighthouse | 14.09 | **22.58** |

With DFlash-2, generation ran 4.92× as fast for maths, 2.92× for Python and 1.60× for prose. **All 384 output token IDs matched** across the three pairs.

Each run generated 128 tokens in direct-answer mode, at temperature zero with prompt reuse off. Qwen4 was loaded and idle.

<details>
<summary>Why was the maths problem so much faster than the story?</summary>

The assistant proposes a sequence of tokens. Glimmer checks them and keeps the ones it would have generated itself. In the maths run, 106 of the 128 output tokens came from accepted drafts. In the story, only 60 did.

The [decoding loop](engine/src/muse_glimmer/decode.hpp#L57-L99) emits one token of its own each round, plus any accepted drafts. That gives 22 rounds for maths, 37 for Python and 68 for prose. Dividing the [recorded decode time](docs/bench-results/2026-12-19-glimmer-gfx1151/solo.json) by those counts gives a similar **83–86 ms per round** across all three runs. What changed was how many tokens each round produced.

</details>

The [original preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151) measured generation separately from prompt processing. In a [separate HTTP test](docs/bench-results/2026-12-19-glimmer-gfx1151/README.md#http-service), Glimmer reused 19,090 of 19,120 input tokens and still took 43.11 seconds to show the answer. That turn included reasoning.

[Install Glimmer](docs/MUSE_GLIMMER.md#install-the-linux-binary) · [Rebuild it](docs/MUSE_GLIMMER.md#build-from-source) · [First preview data](docs/bench-results/2026-12-19-glimmer-gfx1151/README.md) · [Try the two OpenCode exercises](docs/bench-results/2026-12-19-glimmer-gfx1151/opencode/README.md)

## What changed in the v0.2.34 Qwen builds

These earlier results describe the original v0.2.34 release. R2 keeps its conversation cache features.

I started a 37,463-token Qwen4 conversation and ran five small jobs. By the time I came back, the prompt had grown to 37,532 tokens. With four parking slots, the oldest-first policy threw out the most expensive conversation to rebuild. GDSF kept it. **The complete return took 0.66 s instead of 23.70 s.** In reverse order it took 0.71 s instead of 23.53 s. The answer matched each time. This was a synthetic, sequential HTTP test with GDSF as the only switch changed.

Short checkpoints solve a different problem. When we edited the preceding assistant message, reuse went from 0/15 to 15/15 returns. Editing the final user turn already worked. Splitting a prompt can affect rounding and sometimes the answer. [The comparison, limits and switches](docs/SKEPTIKAL_TECHIE.md#qwen4-measurements-on-tiercel) include a code example where an answer changed.

**A separate live check.** In a Discord conversation through OpenClaw, the last model call reused 133,202 of 133,465 input tokens. Reading the remaining 263 took **400 ms**. Generating 4,738 tokens took another **64.88 s**. [Four calls with their timings](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-v0.2.34-2026-12-19#live-openclaw-conversation).

Cold throughput was essentially unchanged across the three test lengths. Both engines use [upstream v0.2.34](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22) and report `0.1.84`. [Five integrated changes](docs/SKEPTIKAL_TECHIE.md#changes-in-this-build) · [Why Flash-Next keeps the standard window controller](docs/SKEPTIKAL_TECHIE.md#flash-next-window-comparison)

[Qwen measurements and verifier](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-v0.2.34-2026-12-19) · [Build Qwen from source](docs/SKEPTIKAL_TECHIE.md#build-from-source)

<a id="qwen-quick-start-for-v0234"></a>

<a id="qwen-quick-start-for-v0234-r2"></a>

## Qwen quick start for R2.2

Use a fresh directory. You'll need **glibc 2.43**, libstdc++ with `GLIBCXX_3.4.32` and OpenSSL 3. Each archive contains the engine, matching Control code, launch profile, instructions and checksums. Supply the [HIP runtime and model files](docs/SKEPTIKAL_TECHIE.md#runtime) separately.

```bash
set -eo pipefail
release=https://github.com/LeoStehlik/skeptikal-strata/releases/download/skeptikal-techie-v0.2.34-gfx1151-r2.2
pkg=skeptikal-strata-v0.2.34-gfx1151-r2.2-qwen4-q8-bf16
# For Flash-Next, uncomment the following line.
# pkg=skeptikal-strata-v0.2.34-gfx1151-r2.2-flash-next-t2
curl -fLO "$release/$pkg.tar.gz"
curl -fLO "$release/SHA256SUMS"
grep -F "  $pkg.tar.gz" SHA256SUMS | sha256sum --check -
tar -xzf "$pkg.tar.gz"
cd "$pkg"
sha256sum --check --quiet SHA256SUMS
python3 start.py --help
```

Follow [the Qwen4 recipe](docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16) or [the Flash-Next recipe](docs/SKEPTIKAL_TECHIE.md#flash-next-t2). The launcher serves one authenticated text slot on loopback. Keep the models in separate state directories and run one at a time. The desktop installers further down this page follow the upstream release channel.

**Comparing versions.** Use `--no-gdsf` or `--no-short-prefix` to isolate the two Qwen4 changes. Check the resolved settings with `--check`. The launcher clears inherited `STRATA_*` tuning variables. Qwen4 keeps parked conversations in RAM by default. Disk persistence is opt-in. To go back to [v0.2.33 R2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151-r2), stop the new worker and use the prior archive, matching Control and its own state directory.

## Previous builds on Tiercel

### v0.2.33 R2

A 180K snapshot needed 2,659 MiB. Raising the cache budget from 2 to 8 GiB let it fit. Alternating with a 44K conversation took the mean time to first visible content on the two long returns from **119.478 s to 0.447 s**. [Six requests, both settings](docs/QWEN4_TIERCEL_CACHE.md#coming-back-to-a-long-conversation) · [R2 data and offline checks](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/qwen4-conversation-cache-2026-12-18)

**Qwen4 v0.2.33 R2.** The RAM budget covers up to four parked conversations if they fit. The engine checks for 16 GiB free when saving one. On an opt-in SSD test after a clean restart, the first visible content came back in **0.889 s** on the 180K thread, plus about 17 seconds to restart the service. Disk images can reveal conversation contents. [Enable persistence in a private directory](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.33-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md#switching-conversations).

The [wave32 expert router](https://github.com/Niko1221/Strata/pull/8346) improved aggregate generation rate by **0.39%** in 31 matched calls. All 6,099 generated IDs matched. I kept the MTP threshold at 0.5. Trying 0.3 gave about 1.2% more throughput but only 11 of 24 answers matched. [Router, threshold sweep and restart checks](docs/QWEN4_TIERCEL_CACHE.md).

### Original v0.2.33

**Both models.** If the model writes `True` in a tool call and the client sends `true` back, that one spelling change can cost a full prompt read. [#9857](https://github.com/Niko1221/Strata/pull/9857) remembers how a matching call was written. [#10013](https://github.com/Niko1221/Strata/pull/10013) gives the model one step past an early stop during thinking. [#9998](https://github.com/Niko1221/Strata/pull/9998) fixes the fallback when the reply contains an unmatched backtick. [Settings and limits](docs/SKEPTIKAL_TECHIE.md#agent-turns) · [Measurements and replay](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-v0.2.33-2026-12-17)

**What we actually measured.** On a 5,863-token Qwen4 follow-up after a streamed tool call, preserving the arguments increased cache reuse from 182 to 5,821 tokens. The reply took **0.383 s instead of 3.779 s** on average. Two runs each way, same answer. That saving applies when the original tool call would have broken the prefix. The eight-request engine test took 34.606 s on v0.2.32 R2 and 34.600 s on the original v0.2.33 build.

**Why MTP depth three?** All 3,795 generated IDs matched v0.2.32 R2 across 31 matched Qwen4 requests. DFlash2 at window five finished the short suite about 4% sooner, but changed all four 256-token answers. We haven't established which answers are better. Flash-Next keeps its own DFlash2 window of eight.

### Earlier results

**Qwen4 v0.2.32 R2.** A narrow HIP kernel computes four hyper-connection values per token in the same summation order as the tested rocBLAS library. Cold 16K prefill went from 1,533 to **1,675 tok/s** with the same 256-token answer. The guard checks the first eligible call and each change of chunk length or stride. A mismatch falls back to the library. [Tests and limitations](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/qwen4-exact-injection-2026-12-16) · [Kernel](engine/src/prefill/halo_inject.inc) · [GPU parity test](engine/tests/hip/halo_inject_parity.cpp)

**What matched.** We compared 40,654,080 FP32 projection values in diagnostic mode. In normal fast mode all 3,925 generated token IDs matched across 44 requests. This compares the new calculation against the old one in the same fast profile. Earlier tuning of the whole profile did change some answers relative to the conservative preset.

**Earlier Qwen4 tuning.** I applied ppkrol’s [HIP INT8 attention change](https://github.com/Niko1221/Strata/pull/9012) and [optional Q8_0 packing](https://github.com/Niko1221/Strata/pull/9013) on top of our common base. The big prefill improvement came from the Halo fast matrix kernels. I disabled fused prompt experts to keep the native INT8 path on all 40 layers. The selected profile leaves in-place packing unset. `q4_lite` names the geometry. These weights are Q8_0 with a separate BF16 table.

**Flash-Next.** The [change log and test results](docs/TIERCEL_FLASH_NEXT.md) cover the eight earlier changes carried forward, the HIP loop port, prefix reuse across tool turns, cache pressure and SSD spill. The [four-preset picker](docs/LOOPED_ADAPTER.md#select-a-pass-count-by-api-model-id-on-tiercel) stays optional. Alternating pass counts forced [four reloads of 101–144 seconds](https://github.com/LeoStehlik/qwen-strix-halo/blob/main/experiments/strata-flash-next-loop/interleaved-clients-2026-12-02.md). This package holds two passes steady.

**Before v0.2.32 R2.** On the same cold 16,384-token input plus 256 generated tokens, the two tuned Qwen4 runs averaged **14.73 s** versus **17.71 s** for the earlier patched llama.cpp Vulkan repeat. Vulkan generated faster at 68.3 tokens/s. The engines used different KV precision, drafts and transports. Both tuned runs agreed on all 1,045 generated token IDs, yet all four free-text openings differed from the Strata reference. [Reproduce the measurement and see the limits](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/strata-gfx1151-2026-12-16). We have no new coding score for the tuned build.

**On a live OpenClaw tool turn before v0.2.32 R2**, the first call read 143,066 tokens in 102.19 s. The next reused 144,034 of 144,437 tokens. Processing the 403 new tokens took 0.522 s. The second call still took 25.11 s to generate its answer. [Client and engine counters](https://github.com/LeoStehlik/openclaw-local-inference-research/blob/main/docs/findings/2026-12-16-strata-qwen4.md)

## Earlier work

- [Original v0.2.33](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151) and [its setup guide](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.33-gfx1151/docs/SKEPTIKAL_TECHIE.md) keep the previous 2 GiB Qwen4 profile available for comparison.

- [v0.2.32 R2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.32-gfx1151-r2) and its [matching setup guide](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.32-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md) remain available for rollback.

- [Qwen4 UD-Q4_K_XL with Jason Titus’s two-pass adapter](https://github.com/LeoStehlik/skeptikal-strata/tree/tiercel/qwen4-titus-gguf-hip#readme) was a separate experiment. The Q8 + BF16 build here runs without Titus.
- [v0.2.27 Flash-Next baseline and loop binaries](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/tiercel-flash-next-v0.2.27) · [v0.2.27 guide](docs/TIERCEL_FLASH_NEXT_0.2.27.md) · [v0.2.23 HIP loop](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/tiercel-loop-gfx1151-v1) · [v0.2.23 picker](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/tiercel-loop-picker-v1)

Thanks to [Niko1221 and the Strata contributors](https://github.com/Niko1221/Strata), [Alexey Fateev](https://github.com/alesha-pro/Strata), ppkrol and the other patch authors linked in the build notes. This fork publishes the exact configurations I use, under its own release names.

## Upstream Strata guide

The desktop and terminal installers below follow the upstream release channel.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.34-windows-x64-setup.exe` · `Strata-0.2.34-linux-x86_64.AppImage` · `Strata-0.2.34-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

