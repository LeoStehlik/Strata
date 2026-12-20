# Tiercel Flash-Next build for Strata v0.2.27

Skeptikal Techie (Leo) maintains these Linux x86-64 builds for a Ryzen AI Max+ 395 with Radeon 8060S (`gfx1151`). The upstream Strata release is v0.2.27, and the engine reports `strata 0.1.74.2`. The branch is `tiercel/flash-next-loop-hip-v0.2.27`. [Upstream source at 117c554](https://github.com/Niko1221/Strata/tree/117c554a849ee34b46be7055de552d32fb1aa2b1) · [Fork binaries and SHA256SUMS](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/tiercel-flash-next-v0.2.27)

| Binary | When to use it |
| --- | --- |
| `baseline/strata` | Original single-pass Flash-Next behavior with both cache patches. The loop code is compiled out. |
| `loop/strata` | Flash-Next with the native HIP adapter. Set `--loop-adapter PATH --loop-passes 2` or `3`. Omitting the adapter runs the single-pass path. |

Both builds carry [#7382](https://github.com/Niko1221/Strata/pull/7382) for admitting conversations when the cache is full of pinned entries, and [#7346](https://github.com/Niko1221/Strata/pull/7346) for direct SSD spill under memory pressure. Direct spill remains opt-in via `STRATA_SPILL_STREAM=1`. The rebase preserves the loop key when streaming, writing the persistent index and retrying a RAM lookup after eviction. A stock and a looped entry can hold the same prompt independently.

The loop build enables Flash-Next in the v0.2.27 geometry switch, maps FP32 GEMM to hipBLAS, reads the released checkpoint's nested configuration, and fingerprints its weights and sidecar for disk sessions. It retains the upstream Qwen4 Lite code. The optional Control overlay supplies the four familiar API presets and their separate spill directories. [Picker settings and switching behavior](LOOPED_ADAPTER.md#select-a-pass-count-by-api-model-id-on-tiercel)

## Runtime and weights

1. Download the fork archive and `SHA256SUMS` from the release. Verify the archive using `sha256sum --check SHA256SUMS` in the download directory and extract it.
2. Extract the upstream Flash-Next HIP Halo runtime into a separate directory. Its archive SHA-256 is `0f23bf7e320f691dd4f4ddeaebee827f9d7fa456da57318da94502a2ebb18454`. Set `LD_LIBRARY_PATH` to the extracted directory containing `libhipblas.so.3` when running either binary. Keep the adjacent ROCm libraries and rocBLAS data together. [Upstream Halo runtime](https://github.com/Niko1221/Strata/releases/download/v0.2.25/strata-engine-0.1.73-linux-x86_64-hip-halo.tar.gz)
3. Use your Flash-Next base and drafter packs. For a loop run, put both adapter files below in the same directory. Give the candidate its own spill root. Strata can clean other model identities under a shared persistent directory.
4. To use the optional picker, apply the included `terminal/serve` files to a separate Control 0.1.74.2 checkout and use the single-slot configuration in the picker guide.

| Adapter file | SHA-256 |
| --- | --- |
| `ckpt_final.safetensors` | `021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602` |
| `ckpt_final.json` | `18abd13b055cfa771783d9141380b9f27cd800b1da2613f620a1fd86eacaf8b7` |

The Flash-Next checkpoint remains at `6dd1db3`. Fateev's Flash-Next branch at `aebf1cf` added a standalone vLLM plugin and documentation after the native code already integrated here. The Strata HIP binary continues to use the native adapter. [Pinned weights](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/6dd1db3e9e66ae80e29cfc816f604cc0960e0cec) · [Fateev's intervening commits](https://github.com/alesha-pro/Strata/compare/110d2e4c1...aebf1cfa9b408e11e967a2c99fe2da5440665908)

## Rebuild and verify

The builds used ROCm 7.14.1, Ninja and Release mode. Set `ROCM_PATH` to the SDK root, then run the following from the source checkout. Set `build=build-baseline` and `loop=OFF` for the baseline.

```sh
build=build-loop
loop=ON
cmake -S engine -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_FLASH_NEXT_HIP_LOOP="$loop" -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=ON \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH"
cmake --build "$build" --target strata conversation_cache_test conversation_spill_test -j4
ctest --test-dir "$build" --output-on-failure -R '^(conversation_cache_test|conversation_spill_test)$'
```

On Tiercel, the same checkpoint loaded with core layers 16–31 and eight coda layers on both v0.2.23 and v0.2.27. Two passes registered 210 hooks and three passes registered 350. We ran the workspace entry and first cross-pass mixer on fixed FP32 inputs, for every extra pass, with one and sixteen rows to exercise the small-row and hipBLAS paths. All 4,177,920 output bytes matched across versions (SHA-256 `a88b27945bc747eea774e5593db151e52ef2e38fde14acc427de96cde89ce53f`). This check covers the adapter kernels. Full-model generation, throughput and coding quality on v0.2.27 remain to be measured.
