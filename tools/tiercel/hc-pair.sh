#!/usr/bin/env bash
# The Q8_0 backbone stays on disk. Only the HC tensors enter this test.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 QWEN4_BUILD_DIR Q8_0_BACKBONE.gguf" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
build=$(realpath -e "$1")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-$ROCM_PATH/lib}"
"${CXX:-g++}" -std=c++20 -O3 -Wall -Wextra -DSTRATA_USE_HIP -DSTRATA_HALO_Q4_BUILD -D__HIP_PLATFORM_AMD__ \
    -isystem "$ROCM_PATH/include" -I"$root/engine/include" "$root/tools/tiercel/hc-pair.cpp" \
    -L"$build" -Wl,--start-group -lstrata_prefill -lstrata_engine -lstrata_kernels -lstrata_core \
    -lstrata_kernels_cpu -lstrata_zstd_dec -lstrata_pf_own -lstrata_quant -Wl,--end-group \
    -L"$ROCM_PATH/lib" -lhipblas -lrocblas -lhipblaslt -lamdhip64 -lcrypto -ldl -o "$work/pair"
for n in 4096 4089 1024; do
    for mode in check time; do
        python3 -B "$root/tools/tiercel/hc-weights.py" "$2" "$mode" | \
            STRATA_HALO_Q4=1 STRATA_HALO_Q4_INJECT_EXACT=1 STRATA_HALO_Q4_DOWN_EXACT=1 "$work/pair" "$n" "$mode"
    done
done
