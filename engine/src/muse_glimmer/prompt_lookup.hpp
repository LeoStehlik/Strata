#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strata::muse {

// Like Gufo E24, propose a continuation of an exact match before running
// DFlash-2. The index belongs to one request and uses only its committed IDs.
// Rebuild it on every request, including a full cache hit or a branch.
class PromptLookup {
    using Id = std::int32_t;
    using Tokens = std::span<const Id>;
    std::vector<std::uint32_t> after_;
    const std::size_t width_;
    std::size_t indexed_ = 0;

    // Use all IDs. In source files the distinguishing variable or number
    // may be anywhere in a nearly repeated line. Always check the IDs too.
    std::size_t bucket(Tokens prefix, Id last) const {
        std::uint32_t key = 0;
        for (auto v : prefix) key = key * 16777619u ^ static_cast<std::uint32_t>(v);
        key = key * 16777619u ^ static_cast<std::uint32_t>(last);
        return (key ^ (key >> 16)) & (after_.size() - 1);
    }

    // Only ordinary vocabulary can participate. Exclude message framing,
    // tool and image markers, and all reserved IDs in this tokenizer.
    static bool control(Id id) { return static_cast<unsigned>(id) >= 200000; }

public:
    explicit PromptLookup(bool sampled, bool has_assistant)
        : width_(sampled || has_assistant ? 24 : 12) {}

    Tokens propose(Tokens history, Id anchor, std::size_t room) {
        if (!room || history.size() <= width_ || control(anchor)) return {};
        if (after_.empty()) {
            const auto buckets = std::clamp<std::size_t>(2 * std::bit_ceil(history.size()), 4096, 524288);
            after_.resize(buckets);
            indexed_ = width_;
        }
        // Each entry points just past a complete older match, with at least
        // one following token available. Never speculate from a future KV row.
        for (; indexed_ < history.size(); ++indexed_) {
            const auto older = history.subspan(indexed_ - width_, width_);
            after_[bucket(older.first(width_ - 1), older.back())] = static_cast<std::uint32_t>(indexed_);
        }
        const auto suffix = history.last(width_ - 1);
        const auto pos = after_[bucket(suffix, anchor)];
        if (!pos || pos >= history.size() || history[pos - 1] != anchor ||
            !std::equal(suffix.begin(), suffix.end(), history.begin() + (pos - width_)) ||
            std::any_of(suffix.begin(), suffix.end(), control))
            return {};
        const auto copied = history.subspan(pos, std::min(room, history.size() - pos));
        // Do not cross a role or emit a control token, even in a draft.
        return copied.first(std::find_if(copied.begin(), copied.end(), control) - copied.begin());
    }
};
} // namespace strata::muse
