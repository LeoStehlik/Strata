# Looped Qwen3.8-Flash-Next Adapter (`--loop-adapter`)

Opt-in support for running **Looped `Qwen3.8-Flash-Next` (125B-A6B MoE + 51.2B PLE N-gram, `qwen4_exp`)** adapters directly inside Strata's RAM-offloaded CUDA engine.

When `--loop-adapter` is omitted, Strata runs the stock 48-layer forward path.

## AMD Strix Halo build

LeoStehlik's `tiercel/flash-next-loop-hip` branch adds gfx1151 HIP support on Strata
v0.2.23 with the two conversation-cache patches from PRs 7382 and 7346. With this
build, a disk checkpoint is bound to the adapter contents, pass count and
LoopCD weight. Use a separate spill directory when trying a different model
identity. A baseline run omits all loop options. A two-pass run adds
`--loop-adapter /path/to/ckpt_final.safetensors --loop-passes 2` and uses the
matching `ckpt_final.json` in the same directory.

The [Halo experiment](https://github.com/LeoStehlik/qwen3.8-strix-halo/tree/main/experiments/strata-flash-next-loop)
contains the build recipe, exact runtime and weights, comparison driver and
measured results on one Radeon 8060S.

## CLI Options

- `--loop-adapter FILE`: path to the Looped adapter `.safetensors` checkpoint (reads optional sibling `.json` metadata for `core_start`, `core_end`, `coda_lora_layers`, `lora_alpha`, `t_max`, `mode`).
- `--loop-passes N`: number of recurrent passes `T` over the core layers `[core_start, core_end)` (default `2` when `--loop-adapter` is set; supports `2..8`).
- `--loop-cd-omega F`: optional ratio-preserving LoopCD-Hidden weight applied after the final recurrent pass (default `0.0`).

## Architecture & Memory

- **Zero weight duplication:** extra core passes (`p = 1 .. T-1` over layers `16..31`) reuse the exact same quantized dense weights, VRAM expert cache, and RAM-offloaded MoE experts as pass `0`.
- **Per-pass isolated state:** `SessionState` allocates distinct GDN recurrent/conv states (`+(T-1) * 12`) and QSA KV/indexer states (`+(T-1) * 4`) for extra core passes so recurrent refinement never aliases pass `0` memory.
- **Bit-exact FP32 recurrence & LoRA math:**
  - `HCWorkspaceEntry`: 4-stream grouped RMSNorm (`eps = 1e-6`), per-stream RMS-matched anchor interpolation, and pre-folded `(p_idx, rem_idx)` low-rank entry gate.
  - `HCCrossPassMixer`: per-step 4-stream grouped RMSNorm + low-rank cross-pass delta with pre-folded `gamma` and `delta_kappa`.
  - Pre-folded per-pass LoRAs on all core projections (GDN `qkv/z/a/b/out`, QSA `q/k/v/o`, MoE router `gate`, shared expert `gate/up/down`) plus coda LoRAs on layers `32..39`.
  - Adapter VRAM footprint: `~268 MiB` FP32 for `T = 2`.
- **Both paths covered:** chunked prompt prefill (`Prefill`, cuBLAS-accelerated LoRA/Mixer/WorkspaceEntry GEMMs) and CUDA-graph decode (`Verifier`).
- **Cyclic multi-GPU splits:** with `--layer-split`, a cut may land anywhere, including inside the recurrent core `(core_start, core_end)`. The core's extra passes then hop between GPUs: each decode window and each prompt chunk visits the stages in turn, and only the stages that own core layers are visited again on each extra pass. The rows (plus the `m_prev` checkpoint the next pass needs) cross over pinned host memory. Every pass keeps its own isolated GDN/QSA state, so a GPU never reads another pass's memory. `--layer-split auto` knows the core layers cost `T` times a plain layer and places the cut to balance that, e.g. `K=25` on two equal RTX 3090s with `T=2`.
- **Full Strata stack compatibility:** works seamlessly with Strata's 8-channel resident RAM expert arena, `--ple-io ram|direct`, `--expert-cache auto`, `--kv int8`, `DFlash2` speculative drafting (`--draft dflash2 --spec 4`), and multi-GPU `--layer-split` (manual cuts and `auto`, with cuts inside or outside the core; measured on 2 GPUs).

## Example (Single GPU + RAM Expert Arena + DFlash2)

```bash
STRATA_HC_Q8=1 STRATA_ROUTE_TAIL_SKIP=0 STRATA_NO_LARGEPAGES=1 \
./strata \
  --pack /path/to/packs/ud-iq4_xs \
  --native /path/to/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
  --ple-gguf /path/to/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf \
  --expert-profile terminal/data/expert-profile.bin \
  --expert-cache auto \
  --prefill auto \
  --max-context 32768 \
  --kv int8 \
  --mtp /path/to/mtp/rt \
  --draft dflash2 \
  --draft-model /path/to/qwen3.8-flash-next-dflash2.q4_0-selq4.pack \
  --mtp-draft-vocab /path/to/draft_vocab.bin \
  --spec 4 \
  --draft-conf 0.5 \
  --gpu 0 \
  --loop-adapter /path/to/ckpt_final.safetensors \
  --loop-passes 2 \
  --tokens-file prompt_tokens.txt \
  --max-new 512
```

## Multi-GPU (cyclic layer split)

For multi-GPU OpenAI-compatible serving (`--serve` / `serve.server`), list the GPUs and let the split balance the recurrent core:

```bash
  --gpu 0,2 --layer-split auto
```

Any free GPUs can be listed (`--gpu 0,1`, `--gpu 0,2`, ...). With `--loop-adapter` active, `auto` weighs the core layers `[core_start, core_end)` by `T` and cuts where the per-decode-window time balances. On two equal cards that is near the middle of the core: `K=25` on two RTX 3090s with `T=2`. A manual `--layer-split K` is accepted too, including values inside the core. The itinerary is built for 3 and 4 GPUs as well, but only 2 GPUs have been measured. When free VRAM is short, `auto` first shares the layers by free memory and skips this search.

With `--loop-adapter`, `--batch` stops at start and `--pipeline-windows` is turned off, wherever the cut is. A cut inside the core also cannot be used with `--split-device 0` (stops at start with a message) or `STRATA_SPLIT_OVERLAP` (turned off).

Measured on 2× RTX 3090 (GPU 0 and 2), IQ4_XS + RAM expert arena + DFlash2, `--loop-passes 2`, a 17.3K-token prompt, 512 new tokens:

| Setup | Prompt (tok/s) | Decode (tok/s) |
|---|---|---|
| One GPU | 2125-2155 | 79-80 |
| `--layer-split 32` (core on one card, previous build) | 1936-1941 | 87-92 |
| `--layer-split 24` (cyclic) | 2089-2125 | 98-101 |
| `--layer-split auto` (picked `K=25`, cyclic) | 2128-2149 | 98-100 |

Decode gains about a quarter over one card. Prompt reading is at one card's speed: an earlier stage can start chunk c+1 while the last stage finishes chunk c, but the core's repeated visits on each GPU still make the stages mostly take turns.

On RAM-offloaded MoE, one large chunk per visit beats smaller chunks with more overlap: each visit streams its layers' missing experts once per chunk, and that streaming sets most of a chunk's cost. A deeper overlap of the two cards' visits was tried and kept the output byte for byte, but it read the 17.3K-token prompt at 1843-2069 tok/s against 2077-2149 tok/s for the default (2× RTX 3090, GPU 2 and 3, `--layer-split 24`, `T=2`, other jobs on the host), and 4352-token chunks fell to about 1500-1640 tok/s (GPU 0 and 2), so neither ships. Decode stays at 98-101 tok/s (the table above).

## Credits

- Recurrent core architecture inspired by [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT).
- Engine based on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT).

## Select a pass count by API model ID on Tiercel

The Tiercel Control fork exposes four entries through the same OpenAI-compatible URL.
The default model ID continues to select two passes. Add this object to the two-pass
server profile and use the fork's `terminal/serve/server.py` and `loop_modes.py`
together with the published gfx1151 engine. Its launch arguments must set the adapter,
two passes and an explicit spill directory. One generation slot is required.

```json
{
  "loop_pass_models": {
    "qwen3.8-flash-next-quick-fast": {"passes": 1, "thinking": "off"},
    "qwen3.8-flash-next-quick-normal": {"passes": 1, "thinking": "xhigh"},
    "qwen3.8-flash-next-unsloth-ud-q4_k_xl": {"passes": 2, "thinking": "xhigh"},
    "qwen3.8-flash-next-3p": {"passes": 3, "thinking": "xhigh"}
  }
}
```

The HTTP server stays up during a change. After earlier work completes it unloads the
engine, changes its startup arguments, and loads the requested mode. Each pass count
uses a separate spill directory. A change costs a cold engine load and can require
re-prefilling the conversation. The two quick presets share a process and differ in
how the chat template renders the reasoning prompt. The selected preset overrides a
contrary client reasoning setting. The number of passes in the resident engine is
available as `loop_passes` on `/health`. The catalog at `/v1/models` also reports
each entry's pass count and residency.
