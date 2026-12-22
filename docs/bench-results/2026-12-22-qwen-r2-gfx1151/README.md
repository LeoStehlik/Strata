# Qwen R2 on gfx1151

22 December 2026. Linux on a Ryzen AI Max+ 395 with Radeon 8060S. See the [measurements and reproduction steps](../../QWEN_R2.md) and [offline verifier](../../../tools/tiercel/qwen_r2_report.py).

| File | Contents | Units |
|---|---|---|
| [gpu.json](gpu.json) | Pinned engines, layout checks, layer 16 reference, full top-k and attention grids, projection pair checks and timings | Relative L2 ratio, µs for decode operations, ms for a projection pair |
| [replay.json](replay.json) | Saved inputs and returns, head-order controls, first-use fallback checks and cold Flash-Next control | Token counts, token IDs, SHA-256 and FP32 element counts |
| [cold.json](cold.json) | Qwen4 source reads and follow-ups, in control / candidate / candidate / control order | Prefill and decode in ms, wall time in seconds |
| [launcher.json](launcher.json) | Same source reads and follow-ups through packaged `start.py --stdio` without the lab memory setting | Prefill and decode in ms, wall time in seconds |
| [windows.json](windows.json) | Extra sweep at query widths 1–10, per-arm times and frequencies from traces | µs per GPU operation, counts of launches |
| [checks.json](checks.json) | Launch counts, the independent projection repeat and the short two-pass probes | Launches, ms per pair and answer text |

The records contain synthetic and source-code inputs. No private prompts, credentials, weights or session files are required to inspect the results. Input and output digests hash the UTF-8 bytes of Python's decimal list representation of the token IDs. The longer reasoning control keeps its digest only. The [input generator](../../../tools/tiercel/qwen_r2_inputs.py) checks the source, short probes and long contexts before emitting commands.
