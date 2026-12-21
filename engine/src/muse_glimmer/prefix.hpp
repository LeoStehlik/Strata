#pragma once

#include "engine.hpp"
#include "hip/state_copy.hpp"
#include "strata/core/conversation_cache.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace strata::muse {
namespace mg = gufo::models::muse_glimmer;
using Ids = std::vector<std::int32_t>;
using Images = std::vector<core::ConversationImageKey>;
constexpr std::size_t MiB = 1024 * 1024;

inline std::size_t available_ram() {
    std::ifstream mem("/proc/meminfo");
    std::string line;
    while (std::getline(mem, line))
        if (line.starts_with("MemAvailable:")) return std::stoull(line.substr(13)) * 1024;
    return 0;
}

inline void check_hip(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

// A prompt ends at a real prefill boundary. Its post-normalization logits
// allow an exact replay. Only the current window of sliding and draft K/V
// is needed. The global layers must retain every key and value.
class PrefixCache {
    struct Slice {
        mg::rocm::StateRows view{};
        std::uint32_t first = 0, count = 0;
        // The global slice uses the Gufo StateKernel layout: one word
        // per eight codes plus one scale/offset word per quantization group.
        // Sliding and draft slices remain FP16. Use the same stride for
        // sizing, staging, saving and restoring a parked prompt.
        std::size_t row_bytes() const {
            if (!view.count || !view.layers[0].packed) return view.RowBytes();
            constexpr auto words = mg::rocm::kHeadDim / 8 + mg::rocm::kKvGroups;
            return std::size_t{view.count} * 2 * view.kv_heads * words * sizeof(std::uint32_t);
        }
        void add(const mg::rocm::KvView &kv) {
            if (view.count == mg::rocm::kMaxStateLayers ||
                (view.count && kv.packed != view.layers[0].packed))
                throw std::logic_error("inconsistent Muse KV slice");
            view.layers[view.count++] = kv;
        }
        std::size_t bytes() const { return row_bytes() * count; }
    };
    const mg::Engine &engine_;
    core::ConversationCache cache_;
    std::size_t floor_, budget_;
    static constexpr std::size_t staging = 16 * MiB;
    void *scratch_ = nullptr;
    hipStream_t stream_ = nullptr;

    std::array<Slice, 3> slices(const mg::Session &session, std::uint32_t n) const {
        std::array<Slice, 3> parts{};
        const auto &c = engine_.config();
        auto &[global, local, draft] = parts;
        global.count = n;
        // The experimental worker may move the boundary between mixed and
        // native precision on extension. Save enough history to re-evaluate
        // the old tail without reading overwritten slots. The regular worker
        // keeps the original window and byte accounting.
#ifdef STRATA_MUSE_A4_LAB
        constexpr std::uint32_t rewind = 384;
        local.count = std::min(n, c.sliding_window + rewind);
#else
        local.count = std::min(n, c.sliding_window);
#endif
        local.first = n - local.count;
        global.view.kv_heads = local.view.kv_heads = c.num_kv_heads;
        for (std::uint32_t i = 0; i < c.num_layers; ++i) {
            auto &part = c.IsSliding(i) ? local : global;
            part.add(session.cache->layers.at(i));
        }
        if (const auto *d = engine_.draft_config()) {
#ifdef STRATA_MUSE_A4_LAB
            draft.count = std::min(n, d->sliding_window + rewind);
#else
            draft.count = std::min(n, d->sliding_window);
#endif
            draft.first = n - draft.count;
            draft.view.kv_heads = d->num_kv_heads;
            for (const auto &kv : session.cache->draft) draft.add(kv);
        }
        return parts;
    }

    std::size_t length(const mg::Session &session, std::uint32_t n) const {
        std::size_t bytes = engine_.config().vocab_size * sizeof(float);
        for (const auto &part : slices(session, n)) bytes += part.bytes();
        return bytes;
    }

    // One small device staging allocation, independent of prompt size.
    // The snapshots belong to Strata's RAM cache. No GPU copy survives a switch.
    template<bool restore>
    void transfer(mg::Session &session, std::uint32_t n, std::uint8_t *bytes) {
        const auto logits_size = session.logits.size() * sizeof(float);
        if constexpr (restore) std::memcpy(session.logits.data(), bytes, logits_size);
        else std::memcpy(bytes, session.logits.data(), logits_size);
        bytes += logits_size;
        for (const auto &part : slices(session, n)) {
            if (!part.count || !part.view.count) continue;
            const auto row = part.row_bytes();
            for (std::uint32_t pos = 0; pos < part.count;) {
                const auto num = std::min<std::uint32_t>(part.count - pos, staging / row);
                if (!num) throw std::logic_error("oversized Glimmer cache row");
                if constexpr (restore) {
                    check_hip(hipMemcpyAsync(scratch_, bytes, row * num, hipMemcpyHostToDevice, stream_));
                    mg::rocm::CopyStateIn(part.view, part.first + pos, num, scratch_, stream_);
                } else {
                    mg::rocm::CopyStateOut(part.view, part.first + pos, num, scratch_, stream_);
                    check_hip(hipMemcpyAsync(bytes, scratch_, row * num, hipMemcpyDeviceToHost, stream_));
                }
                check_hip(hipStreamSynchronize(stream_));
                bytes += row * num;
                pos += num;
            }
        }
    }

public:
    PrefixCache(const mg::Engine &engine, std::size_t budget, std::size_t slots,
                std::size_t min_tokens, std::size_t floor)
        : engine_(engine), cache_(budget, slots, min_tokens), floor_(floor), budget_(budget) {
        if (cache_.enabled()) check_hip(hipMalloc(&scratch_, staging));
    }
    PrefixCache(const PrefixCache &) = delete;
    PrefixCache &operator=(const PrefixCache &) = delete;
    ~PrefixCache() { if (scratch_) (void)hipFree(scratch_); }
    std::size_t bytes() const { return cache_.bytes(); }
    std::size_t count() const { return cache_.size(); }
    std::size_t evictions() const { return cache_.evictions(); }
    bool gdsf() const { return cache_.gdsf_enabled(); }
    void clear() { cache_.clear(); }

    // Restoring into an already live session is safe: the old rings are
    // overwritten for precisely the positions the next forward may read.
    std::size_t restore(mg::Session &session, const Ids &ids, const Images &images) {
        session.position = session.written = 0;
        session.logits.clear();
        if (!cache_.size()) return 0;
        // The standard Strata cache requires at least one token after the saved
        // prefix. We also retain the logits, so an exact prompt qualifies too.
        Ids query(ids);
        query.push_back(-1);
        const auto match = cache_.best(query, images, false);
        if (!match.tokens) return 0;
        auto hit = cache_.take(match.index);
        const auto n = static_cast<std::uint32_t>(match.tokens);
        if (!match.live || hit.live.ids.size() != n || hit.live.tails.size() != length(session, n))
            throw std::logic_error("inconsistent Muse conversation image");
        session.logits.resize(engine_.config().vocab_size);
        transfer<true>(session, n, hit.live.tails.data());
        session.position = session.written = n;
        // A cancelled or failed extension must leave the last good prefix intact.
        cache_.put(std::move(hit));
        return n;
    }

    bool save(mg::Session &session, const Ids &ids, const Images &images) {
        if (!cache_.enabled() || !cache_.wants(ids.size())) return false;
        if (session.position != ids.size() || session.logits.size() != engine_.config().vocab_size)
            throw std::logic_error("cannot save unfinished prompt");
        const auto bytes = length(session, session.position);
        core::SavedConversation shot;
        shot.cvec = false;
        shot.live.ids = ids;
        shot.live.imgs = images;
        const auto needed = bytes + shot.bytes();
        if (needed > budget_) return false;
        if (available_ram() < floor_ + needed) {
            std::cerr << "muse: skipping checkpoint to preserve free RAM\n";
            return false;
        }
        // Only drop a superseded copy after the new prompt was fully evaluated.
        // Match against the same image identities as the restore path.
        cache_.drop_superseded(ids, images, {}, false);
        if (!cache_.make_room(needed)) return false;
        shot.live.tails.resize(bytes);
        transfer<false>(session, session.position, shot.live.tails.data());
        return cache_.put(std::move(shot));
    }
};
} // namespace strata::muse
