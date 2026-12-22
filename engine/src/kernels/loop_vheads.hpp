// The Flash-Next LoRA is trained with key-major value heads. The GGUF and
// GDN kernels visit the same heads in tiles (see docs/GDN_CONTRACT.md).
// Based on Strata 0.2.37, engine/src/kernels/cuda/loop_adapter.cu.
#pragma once

#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::kernels {

// A GDN LoRA changes either B's output rows or (out_proj) A's input columns.
// qkv contains two untouched key-sized blocks before its value rows. Work on
// the small factors at load time, never on a full projection or in decode.
inline bool loop_tile_vheads(LoopTarget target, int64_t keys, int64_t values, int64_t dim, int64_t key_dim,
                             int rank, int in, int out, const std::vector<float>& a, std::vector<float>& b,
                             std::vector<float>& tiled_a) {
    const bool output = target == LoopTarget::kGdnOut;
    const bool gate = target == LoopTarget::kGdnA || target == LoopTarget::kGdnB;
    const bool qkv = target == LoopTarget::kGdnQkv;
    if (!output && !gate && !qkv && target != LoopTarget::kGdnZ) return true;
    if (keys <= 0 || values < keys || values % keys || dim <= 0 || key_dim <= 0 || rank <= 0 ||
        in <= 0 || out <= 0 || a.size() != size_t(rank) * in || b.size() != size_t(rank) * out) return false;
    const int64_t ratio = values / keys;
    const int64_t width = gate ? 1 : dim;
    const int64_t offset = qkv ? 2 * keys * key_dim : 0;
    if ((output ? in : out) != offset + values * width) return false;
    if (ratio == 1) return true;

    std::vector<float> original_b;
    if (output) tiled_a.resize(a.size());
    else original_b = b;
    for (int64_t v = 0; v < values; ++v) {
        const int64_t t = (v % ratio) * keys + v / ratio;
        if (output) {
            for (int r = 0; r < rank; ++r)
                std::copy_n(a.data() + size_t(r) * in + v * width, width,
                            tiled_a.data() + size_t(r) * in + t * width);
        } else {
            std::copy_n(original_b.data() + (offset + v * width) * rank, width * rank,
                        b.data() + (offset + t * width) * rank);
        }
    }
    return true;
}

}  // namespace strata::kernels
