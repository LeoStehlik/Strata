# Which positions and layers need extra precision?

**Historical experiment.** Use the [R3 checkout](https://github.com/LeoStehlik/skeptikal-strata/tree/skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151-r3) to reproduce the mixed worker. R5.2 retired that build target.

The first all-four-bit prototype changed 64 of 256 top predictions. The [split worker](../README.md#what-about-the-64-changed-predictions) cut that to 21. We tried two ways to reduce the remaining drift while keeping the speed. These tests use the split worker **before** the wave32 attention change. Each variant reruns the same input tokens against a native W4A8 control in the same process.

The tables report agreement with the reference at the final 256 positions of each of eight inputs. A confident match means that the reference assigned more than 80% probability to its first choice and the candidate picked the same token. KL measures how much the complete probability distributions changed. Smaller is closer. These tests have no free-running generation and say little about the quality of an entire answer.

## Does a longer native suffix help?

Eight 8,192-token inputs cover four WikiText-2 excerpts and four source or documentation excerpts. All seven configurations use the native final layer. The first and last columns of tokens below keep 8-bit activations across the other layers as well.

| Native prefix | Native suffix | Top choices matched / 2,048 | Confident matched / 1,253 | Mean KL in nats | Mean diagnostic time |
|---:|---:|---:|---:|---:|---:|
| 0 | 256 | 1,955 | 1,253 | 0.024026 | 8.330 s |
| 0 | 512 | 1,942 | 1,252 | 0.023383 | 8.380 s |
| 0 | 1,024 | 1,949 | 1,252 | 0.026350 | 8.551 s |
| 0 | 1,536 | 1,945 | 1,251 | 0.024152 | 8.860 s |
| 0 | 2,048 | 1,956 | 1,252 | 0.022906 | 9.068 s |
| 128 | 256 | 1,930 | 1,253 | 0.026356 | 8.404 s |
| 128 | 1,024 | 1,946 | 1,252 | 0.023154 | 8.638 s |

A full 2,048-token native suffix had the lowest average KL divergence. It gained one net top match, lost one confident match and took 739 ms more per input than a 256-token suffix. A longer suffix did not consistently improve agreement. We kept the 256-token minimum. Rounding the mixed prefix down to whole 128-token tiles makes the actual native suffix 256–383 tokens for prompts of 512 tokens or more.

## Is one layer responsible?

We used a different group of eight 1,024-token code and documentation excerpts to try 22 choices of layer and matrix precision. The five rows below show why we kept the general profile for now.

| ID | Change from the split worker | Top choices matched / 2,048 | Confident matched / 1,106 | Mean KL in nats | Mean diagnostic time |
|---:|---|---:|---:|---:|---:|
| 0 | Standard split | 1,903 | 1,106 | 0.034959 | 1.082 s |
| 1 | Native query, key and value projections | 1,908 | 1,106 | 0.032755 | 1.109 s |
| 6 | Split only the gate and up projections | 1,910 | 1,106 | 0.028611 | 1.197 s |
| 11 | Native full-attention layers | 1,909 | 1,106 | 0.032744 | 1.142 s |
| 17 | Native layers 9 through 16, counted from zero | 1,922 | 1,106 | 0.035322 | 1.118 s |

Protecting layers 9–16 recovered the most top choices. It increased mean KL and sampled suffix perplexity on these inputs. The gate-only variant reduced KL most and took 10.6% longer per test. Neither result identifies a single bad layer. With 22 variants on eight inputs, selecting by one metric would be especially prone to overfitting. A useful next test would compare gate-only and the standard split on **unseen** agent tasks at a fixed generation limit.

The [layer trials](sensitivity.tsv) and [prefix trials](tails.tsv) contain a variant ID, elapsed milliseconds and a JSON record on every line. The [layer patch](sensitivity.diff) defines all 22 masks. The [prefix patch](tails.diff) defines the seven position ranges. Both tests ran in fixed order with one measurement per input and variant. Times include resetting the cache and collecting 256 rows of full-vocabulary logits. Do not mix them with the worker prefill rates.

## Reproduce the 232 comparisons

Run `python3 tools/tiercel/glimmer_a4_report.py` to check the stored inputs, common reference hashes, count ranges and pairings and recompute every row in the `sweep` section. The [manifest](manifest.json) stores token counts and hashes. The text corpus and weights stay outside the repository.

To rebuild the actual test programs, use the [same environment and test.txt](../README.md#reproduce). Start at the repository root with this experiment checked out and committed. The source copy below lives in a temporary directory. The programs use the ordinary attention schedule and have no serving entry point.

```bash
set -eu
D=docs/bench-results/2026-12-20-glimmer-split-gfx1151/sweep
scratch=$(mktemp -d)
git archive HEAD engine tools/tiercel/build-glimmer.sh | tar xf - -C "$scratch"
src="$scratch/engine/src/muse_glimmer/a4"
for name in sensitivity tails; do
  patch --batch --fuzz=0 -o "$src/$name.cpp" "$src/compare.cpp" < "$D/$name.diff"
  printf '\nmuse_lab_target(%s %s.cpp)\ntarget_link_libraries(%s PRIVATE OpenMP::OpenMP_CXX)\n' \
    "$name" "$name" "$name" >> "$src/CMakeLists.txt"
done
build="$scratch/build"
BUILD_DIR="$build" bash "$scratch/tools/tiercel/build-glimmer.sh" \
  -DSTRATA_MUSE_GFX1151_TAIL=ON -DSTRATA_MUSE_A4_LAB=ON
cmake --build "$build" --parallel 3 --target sensitivity tails
sha256sum "$build"/{sensitivity,tails}
python3 tools/tiercel/glimmer_a4_check.py --mode sweep-fixtures --model "$WEIGHTS/INT4" \
  --wiki-text test.txt --out "$scratch/inputs"
cmp "$scratch/inputs/manifest.json" "$D/manifest.json"
export OMP_NUM_THREADS=3
"$build/sensitivity" "$WEIGHTS/INT4" "$WEIGHTS/INT4-assistant" all \
  "$scratch"/inputs/layer-*.ids > "$scratch/sensitivity.tsv"
"$build/tails" "$WEIGHTS/INT4" "$WEIGHTS/INT4-assistant" all \
  "$scratch"/inputs/tail-*.ids > "$scratch/tails.tsv"
```

With the original toolchain, both reconstructed executables matched the binaries used for these trials byte for byte. All 16 token files matched too. The two executable SHA-256 digests are recorded below.

```text
6f500634d9df539e7446cf2d70b950cdcce9d8a3684ad2c1113388e6c278fe7b  sensitivity
e68d819a6bf657040bce9280372b2b6cd2e14a6925c47c17a90c07039bdeba8b  tails
```
