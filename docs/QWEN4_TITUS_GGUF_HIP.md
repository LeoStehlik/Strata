# Jason Titus’s Qwen4 loop adapter on Strix Halo

This experimental branch of Leo’s Strata v0.2.27 fork runs Jason Titus’s alesha-v3 checkpoint on the two Unsloth Qwen4-35B-A3B UD-Q4_K_XL GGUF shards. The engine is the GGUF executable `strata` built for `q4_lite`. Shard 1 supplies the transformer and experts. Shard 2 supplies the PLE lookup table. Strata prepares a local 40-layer trunk view and its usual GGUF data directory.

The GPU projections and per-stream RMS combination come from the AMD compact-pack implementation. They now participate in the GGUF engine’s prompt and decode schedules. The adapter repeats layers 12 through 27, reads the previous pass’s core exit and mixes at layers 15, 19, 23 and 27. The published checkpoint has 202 zero LoRA B tensors. The loader checks for trained LoRAs, required tensor shapes, mixer placement and a matching sidecar before enabling the adapter. The ordinary Strata Control Loop selector uses a separate dual-coda checkpoint. Select Titus explicitly when starting this engine. [AMD implementation used for the port](https://github.com/aiordanescu/Strata/blob/34c1dd2a0233d3e78bb8b43d34ed505dd2228b86/engine/src/q4lite/q4_loop.cu) · [Titus checkpoint](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6)

## Build and run

In a shell with the ROCm compiler, HIP and hipBLAS available, build from the repository root. Set `ROCM_PATH` to the SDK root.

```sh
cmake -S engine -B build-q4-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON
cmake --build build-q4-hip --target strata -j5
```

Prepare the trunk and pack with the two commands in the GGUF guide, using your UD-Q4_K_XL shard 1. Put the Titus safetensors file and its identically named JSON sidecar in the same directory. Check the SHA-256 of `ckpt_best_alesha_v3.safetensors` against `cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494`. [GGUF preparation guide](QWEN4_35B.md)

On the HIP GGUF engine, an active Qwen4 Titus pass uses BF16 boundaries at its five trained operators and applies temperature before top-p. The startup line reports `activation=bfloat16 sampling=temperature-first`. A T1 request uses the stock sampling order. To run the FP32 operator control, set `STRATA_TITUS_ACTIVATION_DTYPE=float32`. To run the prior filter order at T2, set `STRATA_TITUS_VLLM_SAMPLING=0`. These settings refer specifically to Jason Titus's Qwen4 checkpoint. [Reference comparisons and OpenCode results](QWEN4_TITUS_T2_RESULTS.md)

For a small local verification run, set `TRUNK`, `PACK`, `PLE` and `ADAPTER` to the prepared trunk file, pack directory, second GGUF shard and Titus safetensors file respectively. Generate the uniform expert profile once. The engine below communicates over stdin and stdout.

```sh
PYTHONPATH=terminal python3 -c 'from pathlib import Path; from strata_control.qwen4_family import write_uniform_profile; write_uniform_profile(Path("qwen4-profile.bin"))'
build-q4-hip/strata --serve --pack "$PACK" --native "$TRUNK" --native-dense-gguf "$TRUNK" \
  --ple-gguf "$PLE" --expert-profile qwen4-profile.bin --expert-cache 64 --mmap-experts \
  --ple-io mmap --kv int8 --max-context 512 --prefill 64 --spec 2 --suffix-draft 0 \
  --loop-adapter "$ADAPTER" --loop-passes 2
```

After `READY`, enter `GEN 8 loop_passes=2 logprobs=10 760,6511,314,9338,369`. Send `QUIT` to exit. An engine launched at T2 accepts T1 bypass and T2. Launch with `--loop-passes 3` for T1 bypass and T3. The 64-slot expert cache deliberately keeps the proof small enough to run alongside Tiercel’s live service.

## Initial port verification on Tiercel, 5 December 2026

The control was a separately built GGUF binary from commit `70d5db3a2` before the port. Both binaries ran on the same Radeon 8060S (`gfx1151`), with the same weights, expert placement, int8 KV, greedy decoding and prompts.

| Check | Result |
| --- | --- |
| T1 with the adapter loaded at T2 and T3 | Both matched stock on all 16 generated token IDs and all 16 reported top-10 log-probability rows (six decimal places) across two prompts. |
| T2 and T3 inference | Both completed both prompts. The greedy tokens stayed the same while the distributions changed. On “The capital of France is”, the first chosen token’s log probability was −1.073309 at T1, −1.174068 at T2 and −1.239882 at T3. |
| Entry and mixer math | 36 independent NumPy comparisons using the actual checkpoint, 1 and 17 token rows, both T3 extra passes, all four trained mixers and a skipped mixer. Maximum absolute FP32 error was 2.3841858e−7. Skipped-mixer output matched input exactly. |
| Flash-Next regression | The existing Qwen3.8 workspace-entry and mixer probe at T2 and T3 matched the pre-port output byte for byte, SHA-256 `a88b27945bc747eea774e5593db151e52ef2e38fde14acc427de96cde89ce53f`. |

The loader rejected three negative controls on Tiercel: a missing sidecar, a different mixer layout and a nonzero LoRA B tensor. The existing loop and cache-isolation suite passed all 362 checks. [Raw token IDs and top-10 log probabilities](../engine/tools/titus_gguf/gfx1151-parity.json)

To repeat the end-to-end check, point `STOCK` at the pre-port control. The script runs the three engines sequentially, then writes the token and probability records to stdout. Diagnostics go to stderr. Allow enough time for expert streaming.

```sh
python3 engine/tools/titus_gguf/serve_parity.py --stock "$STOCK" --candidate ./build-q4-hip/strata \
  --pack "$PACK" --trunk "$TRUNK" --ple "$PLE" --profile qwen4-profile.bin --adapter "$ADAPTER"
```

The numerical probe links the same kernels as the GGUF engine. Run the independent comparison using Python with NumPy installed.

```sh
c++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -Iengine/include -I"$ROCM_PATH/include" \
  engine/tools/titus_gguf/probe.cpp -Lbuild-q4-hip -Wl,--start-group \
  -lstrata_kernels -lstrata_core -lstrata_kernels_cpu -lstrata_quant -Wl,--end-group \
  -fopenmp -L"$ROCM_PATH/lib" -Wl,-rpath-link,"$ROCM_PATH/lib" -lhipblas -lamdhip64 -lpthread -o titus-probe
./titus-probe "$ADAPTER" titus-probe.f32
python3 engine/tools/titus_gguf/reference.py "$ADAPTER" titus-probe.f32
```

### Matching the released Titus serving plugin

The model card names the `vllm_looped_qwen38` plugin in `jasontitus/loopedqwen`. Its four-stream workspace entry computes `s_hat = norm_s(previous) * rms(anchor)` per stream. The learned gain is already part of `norm_s`. An earlier GGUF kernel divided this result by `rms(norm_s(previous))` as well. Talus and our first NumPy check used the same extra division. The separately published training implementation has a selectable state-normalization formula. The target for this build is the plugin used to serve the released checkpoint. [Model card](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/blob/7b08957d6bf36562a825e3c248285c37f6c361b6/README.md) · [Titus serving operator](https://github.com/jasontitus/loopedqwen/blob/33bc0dacf2509f761767db10661c7701b78a5907/vllm_looped_qwen38/vllm_looped_qwen38/layers.py#L171) · [Training operator](https://github.com/jasontitus/loopedqwen-next/blob/8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe/src/looped_qwen_next/loop_math.py#L296)

To compare the GPU outputs directly to Titus’s implementation, install CPU PyTorch, NumPy and safetensors in a test environment and use the pinned checkout below. The same binary fixture works with the NumPy check above. The probe covers T2 and T3, all four mixer layers, a skipped mixer, a low-amplitude stream, and batches of up to 257 rows.

```sh
git clone https://github.com/jasontitus/loopedqwen
git -C loopedqwen checkout --detach 33bc0dacf2509f761767db10661c7701b78a5907
python3 engine/tools/titus_gguf/reference.py "$ADAPTER" titus-probe.f32 --upstream loopedqwen
STRATA_TITUS_ACTIVATION_DTYPE=float32 ./titus-probe "$ADAPTER" titus-fp32.f32
python3 engine/tools/titus_gguf/reference.py "$ADAPTER" titus-fp32.f32 --upstream loopedqwen --activation-dtype float32
```

On gfx1151 the earlier binary failed the upstream comparison. Both precision modes now pass all 72 comparisons with the upstream PyTorch operators and NumPy. Maximum absolute error was 2.3842 × 10⁻⁷ in FP32. At BF16 boundaries the HIP outputs agreed exactly with PyTorch on 34,037,676 of 34,037,760 fixture elements. The other 84 differed by one BF16 representable step.


To run the same upstream operators on a supported ROCm GPU, use a ROCm PyTorch environment and add `--torch-device cuda`. PyTorch uses the device name `cuda` on ROCm. Reuse the two files from the native probe above.

```sh
python3 engine/tools/titus_gguf/reference.py "$ADAPTER" titus-probe.f32 --upstream loopedqwen --torch-device cuda
python3 engine/tools/titus_gguf/reference.py "$ADAPTER" titus-fp32.f32 --activation-dtype float32 --upstream loopedqwen --torch-device cuda
```

On Tiercel’s Radeon 8060S both precisions passed all 72 checks against the upstream operators running on the same GPU. In BF16, 34,037,431 of 34,037,760 active output values agreed exactly. In FP32 the largest absolute difference was 2.3842 × 10⁻⁷. The whole-model and coding comparisons use separate measurements. [Tiercel results](QWEN4_TITUS_T2_RESULTS.md)

### Qwen4 tool-history tokenization

On nine successive requests captured from an OpenCode coding session, the compatibility Jinja template produced the correct visible text. Tokenizing the whole string merged a trailing newline in tool output with the protocol newline before its closing role marker. The reference tokenizer encodes these as separate segments. The first request matched and each later request differed by one to five IDs in length.

The Qwen4 frontend now feeds the already-vendored Qwen chat encoder's segments to the pack tokenizer. Only protocol segments can produce control IDs. Entire shared segments can be reused between turns, including for token counting. This path is selected for the standard Qwen4 template. The nine captured requests matched the Hugging Face tokenizer at every ID after the change (6,209 through 20,902 input tokens). The recordings contained private working context and are excluded from this repository. A synthetic OpenCode-style regression exercises tool-result newlines and a quoted control tag through the HTTP server. [Qwen reference tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/tokenization_qwen4.py) · [HTTP regression](../terminal/serve/test_qwen4_serve_e2e.py)

```sh
python -m pytest -q terminal/serve/test_qwen4_render.py terminal/serve/test_qwen4_serve_e2e.py terminal/serve/test_qwen4_dialect.py
```

### Comparing filter order and reasoning/tool boundaries

Build `sampler_parity` to run the synthetic pre-filtering comparison with fixed RNG seeds. The default split, one-block and legacy GPU samplers all include the same regression. The reference flag applies temperature and min-p before computing top-p mass within the supported top-k list.

```sh
cmake --build build-q4-hip --target sampler_parity
build-q4-hip/sampler_parity --selftest
STRATA_SAMPLER_ONE_BLOCK=1 build-q4-hip/sampler_parity --selftest
STRATA_OLD_SAMPLER=1 build-q4-hip/sampler_parity --selftest
```

For a captured first-token distribution, the standalone `sampler_probe.cpp` uses the same HIP link command as `probe.cpp`. Its arguments are `raw.f32 filtered.f32 temperature top_k top_p min_p`. Supply raw native logits and a same-size float32 file after independent reference temperature scaling and filtering, with rejected entries at negative infinity. It compares 128 seeded draws against the independently filtered input and reports how often the old filter order selected a different token.

On an active Titus pass the HTTP server uses the requested total output limit. The released vLLM client protocol leaves the separate thinking budget unset unless the caller supplies one. A Strata run config with `"answer_room": true` explicitly enables the earlier automatic reservation. A client can supply `thinking_token_budget` for the individual request. The GGUF engine advertises `loop_titus=1` on its native INFO line so single-pass requests and other adapters retain their existing defaults.

The HTTP tests exercise a genuine tool delimiter inside reasoning and the identical text encoded as ordinary BPE pieces. They check both the completed API call and streamed argument deltas. Only declared tools, or tools permitted by the endpoint's existing policy, become calls.

### Independent forward pass on the same weights

The CPU reference streams the selected experts and PLE rows out of the prepared GGUF. It runs the Transformers decoder, both passes through layers 12–27, the released Titus PyTorch layers and the full output head. It writes one FP32 logit for each of the 248,320 vocabulary entries for the next token in both stock and T2 mode. FP32 CPU execution provides a shared numerical reference for the GGUF. GPU accumulation, mixed-precision KV and a different base quantization can each change the results.

The tested environment used CPU PyTorch 2.15.0, Transformers 5.26.0, gguf 0.19.0, NumPy 2.5.5 and safetensors 0.8.0. Use the Qwen4 model's original Hugging Face config and the prepared trunk and PLE files that the serving command opens. The pre-conversion download combines some of the projection tensors. [Qwen4 config](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/config.json)

```sh
printf '[760,6511,314,9338,369]\n' > france.ids.json
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python3 engine/tools/titus_gguf/model_reference.py \
  --gguf "$TRUNK" --gguf "$PLE" --config config.json --upstream loopedqwen \
  --adapter "$ADAPTER" --ids france.ids.json --output france-reference
```

On Tiercel this produced identical stock and T2 files, respectively, when repeated using the equivalent merged Talus GGUF. The SHA-256 of `stock-logits.npy` was `6559cf71658cad4c7e8af60851f2ad2b2285c1ee44b11297275154b66d7f874a`. For `t2-logits.npy` it was `2014fabf2574ec0e84e9bb1209191c551948e63cf5b885789e629c3f86a81f36`.

Use `--last-positions N` to collect the last N next-token distributions in a single teacher-forced forward pass. To check a six-token native decode, append its first five generated IDs to the original input and request six positions. At each position, compare the native prediction with the CPU distribution conditioned on exactly the same earlier IDs.

The CPU decoder defaults to FP32. Add `--dtype bfloat16` to test BF16 residuals, weights and adapter boundaries on the same GGUF. Both modes save the output logits as FP32 arrays.
