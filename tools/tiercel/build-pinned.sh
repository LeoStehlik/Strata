#!/usr/bin/env bash
# Build the engine pinned in the selected Skeptikal Techie package.
set -euo pipefail
if [[ $# -lt 2 || ( $1 != qwen4-q8-bf16 && $1 != flash-next-t2 ) ]]; then
    echo "Usage: $0 qwen4-q8-bf16|flash-next-t2 NEW_BUILD_DIR [additional CMake options ...]" >&2
    exit 2
fi
: "${ROCM_PATH:?set ROCM_PATH to the ROCm SDK root}"
root=$(cd "$(dirname "$0")/../.." && pwd)
name=$1
rev=$(python3 -ISB - "$root" "$name" <<'PYMETA'
from pathlib import Path
import sys
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "tools/tiercel"))
from maintenance_check import FLASH_SOURCE, Q_SOURCE
print(FLASH_SOURCE if sys.argv[2] == "flash-next-t2" else Q_SOURCE)
PYMETA
)
git -C "$root" cat-file -e "$rev^{commit}" || { echo "Fetch the tag with full history first." >&2; exit 1; }
mkdir -p "$(dirname "$2")"
mkdir "$2" || { echo "Choose a new build directory." >&2; exit 1; }
build=$(cd "$2" && pwd)
shift 2
mkdir "$build/src"
git -C "$root" archive "$rev" | tar -xf - -C "$build/src"
printf '%s\n' "$rev" > "$build/engine-source.txt"
# q36_engine.cu uses __FILE__ in HIP errors. Keep the build host's absolute
# checkout path out of those strings, including in otherwise identical rebuilds.
hip_flags="--rocm-path=$ROCM_PATH -ffile-prefix-map=$build/src/=./"
launcher="python3;-ISB;$root/tools/tiercel/hip_cuid.py;$build"
if [[ $name == flash-next-t2 ]]; then
    exec bash "$build/src/tools/tiercel/build-hip.sh" loop "$build/out" -DCMAKE_HIP_FLAGS="$hip_flags" -DCMAKE_HIP_COMPILER_LAUNCHER="$launcher" "$@"
fi
cmake -S "$build/src/engine" -B "$build/out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_HALO_Q4_BUILD=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_FLASH_NEXT_HIP_LOOP=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_FLAGS="$hip_flags" -DCMAKE_HIP_COMPILER_LAUNCHER="$launcher" "$@"
for flag in STRATA_SESSION_SHA256 STRATA_SESSION_URING; do
    grep -q -- "-D$flag" "$build/out/build.ninja" || { echo "Missing $flag. Check liburing and OpenSSL development files." >&2; exit 1; }
done
cmake --build "$build/out" -j "${JOBS:-3}" --target strata hip_halo_inject_parity hip_halo_down_parity hip_select_long_parity hip_attn_v3_parity
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-$ROCM_PATH/lib}"
"$build/out/strata" --version
test "$("$build/out/strata" --geometry)" = q4_lite
ctest --test-dir "$build/out" --output-on-failure --timeout 120 --no-tests=error \
  -R '^hip_(halo_(down|inject)_(parity|verify)|attn_v3_parity_[01]|select_long_parity(_n3)?)$'
