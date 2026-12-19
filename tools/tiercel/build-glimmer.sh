#!/usr/bin/env bash
# Standalone HIP geometry, independent of the two Qwen builds.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
build=$(realpath -m "${BUILD_DIR:-$root/build-glimmer}")
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export HIP_PATH="$ROCM_PATH"
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -G Ninja -S "$root/engine" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_MUSE_GLIMMER=ON -DBUILD_TESTING=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
    -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH" \
    "$@"
cmake --build "$build" --parallel "${JOBS:-4}"
ctest --test-dir "$build" --no-tests=error --output-on-failure --timeout 120
