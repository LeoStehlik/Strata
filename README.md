# Qwen4 on AMD Strix Halo — Skeptikal Techie (Leo) Strata build

This is my experimental Strata v0.2.27 port of **Jason Titus’s two-pass loop adapter for Qwen4-35B-A3B**. I tested it on Tiercel, a Linux machine with a Ryzen AI Max+ 395, Radeon 8060S (`gfx1151`) and 128 GB of unified memory. The native HIP engine reads the two Unsloth UD-Q4_K_XL GGUF shards and Titus’s `alesha-v3` checkpoint with its matching JSON sidecar. [Titus’s implementation](https://github.com/jasontitus/loopedqwen/tree/33bc0dacf2509f761767db10661c7701b78a5907/vllm_looped_qwen38) · [Pinned adapter weights](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6)

## Build Qwen4 with the Titus adapter

```sh
git clone --single-branch --branch tiercel/qwen4-titus-gguf-hip https://github.com/LeoStehlik/Strata.git
cd Strata
```

Build the `q4_lite` HIP target from this checkout. The guide covers GGUF preparation, the adapter checksum and a two-pass verification prompt. An active T2 run reports `activation=bfloat16 sampling=temperature-first` at startup. [Build and run guide](docs/QWEN4_TITUS_GGUF_HIP.md)

## What changed and how it tested

The port repeats Qwen4 layers 12–27 and applies the four trained mixers on the GGUF path. The repairs corrected recurrent normalization, restored the trained BF16 rounding boundaries and aligned prompt tokenization and sampler order with the reference. The server also recognizes a real tool-call opener during reasoning and respects the client’s thinking budget. [Implementation and replay evidence](docs/QWEN4_TITUS_T2_RESULTS.md)

| OpenCode implementation task | Repaired Qwen4 T2 | Controls |
| --- | --- | --- |
| SQLite mixed-column upserts | 8/14 at the 60-minute cutoff. All six misses were on legacy upserts. | Original port 1/14 and stock Qwen4 14/14 on the same seed schedule. |
| WrenLore clipboard fallback | 11/13 at the 20-minute cutoff. The public TypeScript contract also failed. | Original code 6/13. Shipped fix 13/13 with a passing contract. |

The Radeon passed all 72 adapter checks in each of FP32 and BF16. Substituting the reference operators into the same backbone preserved the next token on 10/10 prefixes. Stock and T2 both exceeded the strict whole-model error threshold against an independent FP32 GGUF forward. Direct parity with the author’s H100 run remains unverified. [Numerical results](engine/tools/titus_gguf/gfx1151-reference-results.json) · [Coding patches and reproducible graders](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff/blob/99f85e74e07bf76ffc7b7f48536dc34c35748796/docs/titus-t2.md)

## Qwen3.8 Flash-Next builds

| Build | Purpose and verification |
| --- | --- |
| [v0.2.27 Flash-Next binaries and optional picker](https://github.com/LeoStehlik/Strata/releases/tag/tiercel-flash-next-v0.2.27) | The loop binary serves Tiercel’s Qwen3.8 production endpoint at two passes (verified 5 December 2026). The archive also includes the single-pass baseline. Both carry the pinned-cache and direct-to-SSD fixes. [Build, runtime and verification](docs/TIERCEL_FLASH_NEXT.md) · [Deployed binary and adapter hashes](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff/blob/99f85e74e07bf76ffc7b7f48536dc34c35748796/results/titus-t2/production.json) |
| [v0.2.23 cache-patched baseline, `eee57f1`](https://github.com/LeoStehlik/Strata/commit/eee57f12d1f37891a5ffc85bb5d36c4b1c8fa5ac) | Historical single-pass service with both cache patches and direct SSD spill enabled. |
| [v0.2.23 HIP loop engine release](https://github.com/LeoStehlik/Strata/releases/tag/tiercel-loop-gfx1151-v1) | The Linux x86-64 binary used for the isolated two-pass OpenCode coding comparison. It ran the Unsloth UD-Q4_K_XL base with DFlash2. |
| [v0.2.23 engine and optional picker release](https://github.com/LeoStehlik/Strata/releases/tag/tiercel-loop-picker-v1) | The same engine plus the Control 0.1.70 server changes for choosing a preset by API model ID. |

The executable inside the v0.2.23 loop release matched the two-pass benchmark binary byte for byte. Its SHA-256 starts with `569f565783cc`. The cache-patched single-pass service ran a different executable, `787516f29488`. [Full executable hashes and restore checks](https://github.com/LeoStehlik/qwen3.8-strix-halo/tree/main/experiments/strata-flash-next-loop)

## What I adapted for Flash-Next

- **Conversation caching.** I carried two upstream patches onto v0.2.23 and v0.2.27. The first lets new conversations park when pinned entries fill the cache. The second can stream a conversation directly to SSD when RAM cannot take it, using `STRATA_SPILL_STREAM=1`. Both changes are in the baseline and the loop build. [Pinned-cache fix, #7382](https://github.com/Niko1221/Strata/pull/7382) · [Direct SSD spill, #7346](https://github.com/Niko1221/Strata/pull/7346)
- **AMD loop support.** I ported Fateev’s adapter path to HIP on gfx1151. The port maps FP32 matrix multiplication to hipBLAS and reads the released adapter’s nested configuration. Two passes run core layers 16–31 twice using the same base weights. Saved conversation state records the adapter fingerprint, pass count and LoopCD weight, so incompatible runs reject each other’s checkpoints. [Original HIP port](https://github.com/LeoStehlik/Strata/commit/6f09a626f1d067096a88e3c590e04ba2238918da)
- **API picker.** Quick Fast uses one pass with thinking off. Quick Normal uses one pass with xhigh thinking. Coding uses two passes with xhigh, and Experimental uses three with xhigh. The two Quick modes share a running engine. Changing pass count waits for the current request, reloads the engine and uses a separate spill directory. When Discord and OpenCode alternated pass counts on Tiercel, four reloads took 101–144 seconds each. All four first requests after a reload had zero prompt reuse. [Picker configuration](docs/LOOPED_ADAPTER.md#select-a-pass-count-by-api-model-id-on-tiercel) · [Measured impact with two clients](https://github.com/LeoStehlik/qwen3.8-strix-halo/blob/main/experiments/strata-flash-next-loop/interleaved-clients-2026-12-02.md)

**To run the v0.2.27 Flash-Next loop build**, use the loop binary and runtime in the [Tiercel build guide](docs/TIERCEL_FLASH_NEXT.md). Download Fateev’s `ckpt_final.safetensors` and matching `ckpt_final.json` into the same directory. The base weights, drafter and matching HIP runtime are separate downloads. The build guide pins each dependency and includes checksum verification. [Pinned adapter files](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/6dd1db3e9e66ae80e29cfc816f604cc0960e0cec) · [Build and installation guide](https://github.com/LeoStehlik/qwen3.8-strix-halo/tree/main/experiments/strata-flash-next-loop) · [Two-pass coding benchmark](https://github.com/LeoStehlik/qwen4-vs-qwen3.8-flash-next-coding-bakeoff)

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
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Sizes and setup](docs/MODELS.md#ornith-15-35b-a3b).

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

<sub>Files: `Strata-0.2.27-windows-x64-setup.exe` · `Strata-0.2.27-linux-x86_64.AppImage` · `Strata-0.2.27-macos-arm64.dmg`</sub>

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

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

