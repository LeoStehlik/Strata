// Verify `QsaIndexer::Omit` shrinks `idx_pooled` to 2 rows across non-ring QSA state layouts (resident KV,
// ring = -1 fallback, and non-streamed window) while keeping main QSA layers (`QsaIndexer::Keep`) unchanged.
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/slot_kv_vmm.hpp"
#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

using namespace strata::core;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
}  // namespace

int main() {
    const ModelGeometry g;
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    qsa_set_kv_int8(true);

    // 1. Resident mode (`kv_resident == 0`): ring = 0, ring = -1, and ring > 0 all stay mode 0.
    //    `QsaIndexer::Omit` must save exactly (max_cells / idx_block) * idx_dim * sizeof(float) bytes.
    qsa_set_kv_resident(0);
    for (const int64_t max_cells : {int64_t{131072}, int64_t{262144}, int64_t{1048576}}) {
        const uint64_t expected_saved = (uint64_t) (max_cells / s.idx_block) * (uint64_t) s.idx_dim * sizeof(float);
        for (const int64_t ring : {int64_t{0}, int64_t{-1}, int64_t{4096}}) {
            const uint64_t with_idx = qsa_state_bytes(g, max_cells, false, ring, false, true, false, QsaIndexer::Keep);
            const uint64_t no_idx = qsa_state_bytes(g, max_cells, false, ring, false, true, false, QsaIndexer::Omit);
            CHECK(with_idx == qsa_state_bytes(g, max_cells, false, ring));
            CHECK(with_idx > no_idx);
            CHECK(with_idx - no_idx == expected_saved);
        }
    }

    // 2. Streaming mode (`kv_resident > 0`):
    //    - `ring = -1` (pinned-RAM fallback) stays mode 0 and must save the full `idx_pooled` table.
    //    - `ring = 0` (non-ring) must save the full `idx_pooled` table when `QsaIndexer::Omit`.
    //    - `ring = 4096` (mode-2 ring) already used 2 rows, so delta is 0.
    qsa_set_kv_resident(32768);
    {
        const int64_t max_cells = 262144;
        const uint64_t expected_saved = (uint64_t) (max_cells / s.idx_block) * (uint64_t) s.idx_dim * sizeof(float);
        for (const int64_t ring : {int64_t{-1}, int64_t{0}}) {
            const uint64_t with_idx = qsa_state_bytes(g, max_cells, false, ring, false, true, false, QsaIndexer::Keep);
            const uint64_t no_idx = qsa_state_bytes(g, max_cells, false, ring, false, true, false, QsaIndexer::Omit);
            CHECK(with_idx - no_idx == expected_saved);
        }
        const uint64_t ring_with_idx = qsa_state_bytes(g, max_cells, false, 4096, false, true, false, QsaIndexer::Keep);
        const uint64_t ring_no_idx = qsa_state_bytes(g, max_cells, false, 4096, false, true, false, QsaIndexer::Omit);
        CHECK(ring_with_idx == ring_no_idx);
    }

    // 3. The shared-pool flag must never silently select the indexer mode.
    qsa_set_kv_resident(0);
    {
        const int64_t n = 262144;
        auto size = [&](bool ext, QsaIndexer indexer) {
            return qsa_state_bytes(g, n, false, -1, true, true, ext, indexer);
        };
        CHECK(size(false, QsaIndexer::Keep) > size(false, QsaIndexer::Omit));
        CHECK(size(true, QsaIndexer::Omit) == size(false, QsaIndexer::Omit));
        CHECK(size(true, QsaIndexer::Keep) < size(false, QsaIndexer::Keep));
    }

    // 4. GPU initialization and zeroing on CUDA or HIP.
    qsa_set_kv_resident(0);
    if (cudaFree(nullptr) == cudaSuccess) {
        const int64_t max_cells = 262144;
        const uint64_t sb_idx = qsa_state_bytes(g, max_cells, false, 0, false, true, false, QsaIndexer::Keep);
        const uint64_t sb_no_idx = qsa_state_bytes(g, max_cells, false, 0, false, true, false, QsaIndexer::Omit);
        void* base = nullptr;
        CHECK(cudaMalloc(&base, sb_no_idx) == cudaSuccess);
        QsaState shared_rope{};
        QsaState st;
        const uint64_t used = qsa_state_init(g, max_cells, base, st, &shared_rope, 0, nullptr, nullptr, -1, QsaIndexer::Omit);
        CHECK(used > 0 && used <= sb_no_idx);
        CHECK(st.kv_mode == 0);
        CHECK(st.idx_pooled != nullptr);
        CHECK(st.idx_pooled_rows == 2);
        CHECK(st.idx_pooled_allocation_bytes == (size_t) (2 * s.idx_dim * sizeof(float)));
        if (vmm_available()) {
            CHECK(!slot_kv_idx_uses_vmm(st.idx_pooled_rows, s.idx_dim, vmm_granularity()));
        }
        qsa_state_zero(st, g, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        if (st.host_step) CHECK(cudaFreeHost(st.host_step) == cudaSuccess);
        if (st.host_pos) CHECK(cudaFreeHost(st.host_pos) == cudaSuccess);
        CHECK(cudaFree(base) == cudaSuccess);
        std::printf("qsa_state_no_indexer_test: 256K non-ring saved %.1f MiB (used=%llu / %llu, rows=%lld)\n",
                    (double) (sb_idx - sb_no_idx) / 1048576.0,
                    (unsigned long long) used, (unsigned long long) sb_no_idx,
                    (long long) st.idx_pooled_rows);
    } else {
        std::printf("qsa_state_no_indexer_test: sizing checks passed (no CUDA device for init check)\n");
    }

    std::printf("qsa_state_no_indexer_test: %s (%d failures)\n", failed == 0 ? "PASS" : "FAIL", failed);
    return failed == 0 ? 0 : 1;
}
