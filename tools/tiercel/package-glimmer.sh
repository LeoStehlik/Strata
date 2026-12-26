#!/usr/bin/env bash
# Build the independent experimental Glimmer archive. Never includes model data.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
build=$(realpath "${1:-build-glimmer}")
out=$(realpath -m "${2:-dist}")
rev=$(git rev-parse HEAD)
short=$(git rev-parse --short=12 HEAD)
name="skeptikal-techie-strata-glimmer-1.5-gfx1151-$short"
# Reserve the R5.3 filename for the verified native worker.
checked=false
case "${3:-}" in
    --release) checked=true; name="skeptikal-strata-v0.2.34-gfx1151-glimmer-1.5-int4-r5.3" ;;
    "") ;;
    *) echo "Use package-glimmer.sh [build-dir] [out-dir] [--release]" >&2; exit 2 ;;
esac
mkdir -p "$out"
if [[ -e "$out/$name.tar.gz" || -e "$out/$name.tar.gz.sha256" ]]; then
    echo "Archive already exists at $out/$name.tar.gz" >&2
    exit 1
fi
proof=docs/bench-results/2026-12-19-glimmer-gfx1151
pre=docs/bench-results/2026-12-20-glimmer-prefill-gfx1151
split=docs/bench-results/2026-12-20-glimmer-split-gfx1151
r4=docs/bench-results/2026-12-21-glimmer-r4-gfx1151
r5=docs/bench-results/2026-12-22-glimmer-r5-gfx1151
r52=docs/bench-results/2026-12-25-glimmer-r52-gfx1151
git diff --exit-code "$rev" -- engine terminal tools/tiercel docs/MUSE_GLIMMER.md docs/STRIX_MAINTENANCE.md "$proof" "$pre" "$split" "$r4" "$r5" "$r52"
enabled() { grep -Fxq "STRATA_MUSE_$1:BOOL=ON" "$build/CMakeCache.txt"; }
prefill=original
if enabled GFX1151_PREFILL || enabled GFX1151_TAIL || enabled GFX1151_WAVE; then
    prefill=custom-native
fi
if enabled GFX1151_PREFILL && enabled GFX1151_WAVE && enabled GFX1151_TAIL && enabled GFX1151_STAGE && ! enabled LONG_SEGMENTS; then
    prefill=gfx1151-r5-native
fi
if $checked; then
    git diff --exit-code 3dd34d9d1d9389c81460211bc4edb6700811d42b 483ec223db2e9d01476873f40cd1fb4979241864 -- engine
    # Flash-Next changed its own DFlash-2 code. Glimmer is built independently.
    git diff --exit-code 483ec223db2e9d01476873f40cd1fb4979241864 "$rev" -- engine/CMakeLists.txt engine/cmake engine/src/muse_glimmer
    git diff --exit-code d643f3e485723edc14c16d8d53af200aedc077af "$rev" -- engine
    if [[ $prefill != gfx1151-r5-native ]] || enabled A4_LAB || enabled GFX1151_SPLIT; then
        echo "Use the native R5.3 build in docs/MUSE_GLIMMER.md and a clean CMake directory." >&2
        exit 1
    fi
fi
segments=256
if enabled LONG_SEGMENTS || ! enabled GFX1151_PREFILL; then segments=1024; fi
grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$root/engine" "$build/CMakeCache.txt"
grep -Fxq "STRATA_MUSE_GLIMMER:BOOL=ON" "$build/CMakeCache.txt"
grep -Fxq "BUILD_TESTING:BOOL=ON" "$build/CMakeCache.txt"
cmake --build "$build" --parallel 4
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
ctest --test-dir "$build" --no-tests=error --output-on-failure --timeout 120 --output-junit "$stage/tests.xml"
if $checked; then
    python3 -ISB - "$stage/tests.xml" <<'PY'
from xml.etree import ElementTree
import sys
tests = ElementTree.parse(sys.argv[1]).getroot().findall("testcase")
sys.path.insert(0, "tools/tiercel")
from glimmer_r5_report import NATIVE_TESTS

if (len(tests) != len(NATIVE_TESTS) or {t.get("name") for t in tests} != NATIVE_TESTS
        or any(t.get("status") != "run" or any(t.find(tag) is not None for tag in ("skipped", "failure", "error"))
               for t in tests)):
    sys.exit("The release requires all native checks, including the HIP cases.")
PY
fi
pkg="$stage/$name"
cmake --install "$build" --prefix "$pkg"
# Keep Strata's server, CLI and helpers. Other families' draft vocabularies,
# expert profiles, projected GGUF weights and image fixtures have no role here.
git archive "$rev" LICENSE terminal/strata.py terminal/setup.py terminal/requirements.txt \
    terminal/serve terminal/strata_cli terminal/strata_control 'terminal/data/*.json' 'terminal/tools/*.py' \
    ':(exclude,glob)terminal/**/test_*.py' ':(exclude,glob)terminal/**/tests/**' \
    ':(exclude,glob)terminal/serve/fixtures/**' \
    tools/tiercel/glimmer.py tools/tiercel/glimmer_prefill_check.py tools/tiercel/glimmer_check.py tools/tiercel/glimmer_http_check.py \
    tools/tiercel/glimmer_weights.py tools/tiercel/glimmer_weights.json tools/tiercel/glimmer_report.py \
    tools/tiercel/glimmer_a4_report.py tools/tiercel/glimmer_r3_report.py tools/tiercel/glimmer_a4_check.py \
    tools/tiercel/glimmer_trace.py tools/tiercel/glimmer_replay_check.py tools/tiercel/glimmer_r4_report.py tools/tiercel/glimmer_r5_report.py \
    tools/tiercel/glimmer_tool_check.py tools/tiercel/glimmer_text_check.py tools/tiercel/glimmer_repeat.py tools/tiercel/glimmer_kernel_audit.py \
    tools/tiercel/glimmer_precision.py tools/tiercel/maintenance_check.py tools/tiercel/api_check.py docs/STRIX_MAINTENANCE.md docs/MUSE_GLIMMER.md engine/src/muse_glimmer \
    "$proof" "$pre" "$split" "$r4" "$r5" "$r52" 'engine/third_party/*/LICENSE' 'engine/third_party/*/NOTICE.md' | tar --no-same-permissions -xf - -C "$pkg"
(
    cd "$pkg"
    if find . -type f \( -name '*.bin' -o -name '*.gguf' -o -name '*.safetensors' \) -print -quit | grep -q .; then
        echo "Unexpected model or fixture data in Glimmer archive" >&2
        exit 1
    fi
    sed -e 's@](bench-results/@](docs/bench-results/@g' -e 's@](STRIX_MAINTENANCE.md@](docs/STRIX_MAINTENANCE.md@g' -e 's@]([.][.]/tools/@](tools/@g' docs/MUSE_GLIMMER.md > README.md
    python3 -ISB - "$rev" "$prefill" "$segments" "$checked" <<'PY'
import hashlib, json, pathlib, subprocess, sys
exe = pathlib.Path("bin/strata-muse-glimmer")
identity = subprocess.check_output([exe, "--version"], text=True).strip()
if not identity.startswith("strata-muse-glimmer 1.5 HIP gfx1151 model sources "):
    sys.exit("unexpected binary")
print(identity)
build = {"source": sys.argv[1], "binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
         "arch": "muse_glimmer", "backend": "hip", "gpu": "gfx1151",
         "model_source": identity.split()[-1], "status": "experimental", "prefill": sys.argv[2],
         "checkpoints": "tools/tiercel/glimmer_weights.json", "kv_dtype": "int4_global_f16_window",
         "long_segment_keys": int(sys.argv[3]), "prompt_lookup_default": False,
         "default_precision": "native", "native_worker": str(exe)}
if build["prefill"] == "gfx1151-r5-native":
    build.update(stage_global_kv=True, packed_split=False)
if sys.argv[4] == "true":
    build.update(revision="r5.3", control_source=build["source"],
                 engine_source="3dd34d9d1d9389c81460211bc4edb6700811d42b")
pathlib.Path("BUILD.json").write_text(json.dumps(build, indent=2) + "\n")
PY
    if $checked; then
        python3 -ISB tools/tiercel/glimmer_report.py --package
        python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only --expected-source "$rev"
    fi
    find . -type d -exec chmod 0755 {} +
    find . -type f -perm /111 -exec chmod 0755 {} +
    find . -type f ! -perm /111 -exec chmod 0644 {} +
    find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    chmod 0644 SHA256SUMS
    sha256sum --quiet --check SHA256SUMS
)
tar --sort=name --format=gnu --owner=0 --group=0 --numeric-owner --mtime=@0 \
    -C "$stage" -cf - "$name" | gzip -n -6 > "$out/$name.tar.gz"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256" && sha256sum --check "$name.tar.gz.sha256")
