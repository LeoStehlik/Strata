#!/usr/bin/env bash
# Verify Tiercel's fixed-input HIP results with the Flash-Next 6dd1db3 adapter.
set -euo pipefail
: "${ROCM_PATH:?set ROCM_PATH to the ROCm SDK}"
if [[ $# != 2 ]]; then
    echo "Usage: $0 LOOP_BUILD_DIR PATH_TO_CKPT_FINAL_SAFETENSORS" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
build=$(realpath "$1")
adapter=$(realpath "$2")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-$ROCM_PATH/lib}"
for p in probe hook-probe order-probe; do
    "${CXX:-g++}" -DSTRATA_USE_HIP -DSTRATA_WITH_LOOP -D__HIP_PLATFORM_AMD__ \
        -I"$ROCM_PATH/include" -I"$root/engine/include" -std=c++20 -O2 "$root/tools/tiercel/$p.cpp" \
        -L"$build" -lstrata_kernels -lstrata_core -lstrata_kernels_cpu -lstrata_quant \
        -L"$ROCM_PATH/lib" -lhipblas -lamdhip64 -o "$work/$p"
    if [[ $p == order-probe ]]; then
        "$work/$p" "$adapter"
        continue
    fi
    # Verify the default in a clean environment and preserve a separate control.
    (unset STRATA_LOOP_VHEAD_ORDER; "$work/$p" "$adapter" "$work/$p.f32")
    STRATA_LOOP_VHEAD_ORDER=asis "$work/$p" "$adapter" "$work/$p-asis.f32"
    STRATA_LOOP_VHEAD_ORDER=tiled "$work/$p" "$adapter" "$work/$p-tiled.f32"
    cmp "$work/$p.f32" "$work/$p-tiled.f32"
done
cd "$work"
sha256sum --check <<'HASHES'
a88b27945bc747eea774e5593db151e52ef2e38fde14acc427de96cde89ce53f  probe.f32
a88b27945bc747eea774e5593db151e52ef2e38fde14acc427de96cde89ce53f  probe-asis.f32
4465fc6617bbce5cbae0144df4d8ea7c2d99653a58f2fe42561ec1e7e53b8587  hook-probe.f32
c8de2450248ed155131badac4028e1b441cc535354e883b8d9cd5f1b5b70e7b8  hook-probe-asis.f32
HASHES
