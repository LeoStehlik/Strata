#!/usr/bin/env bash
# Build the Flash-Next engine for a single gfx1151 host and run the focused suite.
set -euo pipefail
: "${ROCM_PATH:?set ROCM_PATH to the ROCm SDK}"
if [[ $# -lt 2 || ( $1 != loop && $1 != baseline ) ]]; then
    echo "Usage: $0 loop|baseline BUILD_DIR [extra CMake options ...]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
loop=OFF
[[ $1 == loop ]] && loop=ON
build=$2
shift 2
cmake -S "$root/engine" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_FLASH_NEXT_HIP_LOOP="$loop" -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=ON \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH" "$@"
for flag in STRATA_SESSION_SHA256 STRATA_SESSION_URING; do
    if ! grep -q -- "-D$flag" "$build/build.ninja"; then
        echo "Missing $flag. Check the OpenSSL and liburing development packages." >&2
        exit 1
    fi
done
tests=(hip_attn_v3_parity hip_select_long_parity conversation_cache_test conversation_cache_publication_test conversation_segment_pool_test
       conversation_buffer_pool_test park_pool_policy_test conversation_spill_test prompt_checkpoint_grid_test
       conversation_split_failure_test conversation_memory_test conversation_file_test session_save_reclaim_test
       file_expert_source_test conversation_snapshot_test conversation_ckpt_race_test conversation_validation_test
       conversation_copy_streams_test auto_cache_test conv_cache_test)
[[ $loop == ON ]] && tests+=(loop_adapter_test)
cmake --build "$build" -j "${JOBS:-2}" --target strata "${tests[@]}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-$ROCM_PATH/lib}"
"$build/strata" --version
"$build/strata" --help >"$build/strata-help.txt" 2>&1
grep -Fq "Decode about 3% slower" "$build/strata-help.txt"
ctest --test-dir "$build" --output-on-failure --timeout 120 --no-tests=error \
    -R '^(hip_attn_v3_parity_[01]|hip_select_long_parity(_n3)?|conversation_[a-z_]+|park_pool_policy_test|prompt_checkpoint_grid_test|session_save_reclaim_test|loop_adapter_test|file_expert_source_test|auto_cache_test|conv_cache_test)$'
