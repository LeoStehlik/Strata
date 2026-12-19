#pragma once

#include <gufo/ext/sampling.hpp>
#include <algorithm>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

namespace strata::muse {

// The chat template writes both an assistant recipient and an ATEM function
// name. For tool requests, generate those two names along a single path. Never
// translate an undeclared name into a real call after generation. Control IDs
// are fixed by the tokenizer whose digest the frontend checks.
class HeaderChoices {
    using Id = std::int32_t;
    static constexpr Id start = 200022;
    static constexpr std::size_t inactive = ~std::size_t{0};
    struct Node {
        std::map<Id, std::size_t> next;
        bool end = false;
    };
    std::vector<Node> nodes_;
    std::size_t at_ = inactive;
    std::vector<float> logits_;

public:
    HeaderChoices(const std::vector<std::vector<Id>> &headers, std::span<const Id> prompt) {
        if (headers.empty()) return;
        nodes_.emplace_back();
        for (const auto &path : headers) {
            std::size_t node = 0;
            if (path.empty()) throw std::invalid_argument("empty header");
            for (auto id : path) {
                if (id == start || nodes_[node].end) throw std::invalid_argument("invalid header path");
                auto [it, inserted] = nodes_[node].next.emplace(id, nodes_.size());
                node = it->second;
                if (inserted) nodes_.emplace_back();
            }
            if (!nodes_[node].next.empty()) throw std::invalid_argument("ambiguous header path");
            nodes_[node].end = true;
        }
        // A forced call can already include some or all of a header.
        const auto last = std::find(prompt.rbegin(), prompt.rend(), start);
        if (last == prompt.rend()) return;
        at_ = 0;
        for (auto it = last.base(); it != prompt.end() && active(); ++it) advance(*it);
    }

    bool active() const { return at_ != inactive; }

    void advance(Id token) {
        if (nodes_.empty()) return;
        if (token == start) { at_ = 0; return; }
        if (!active()) return;
        const auto &edges = nodes_[at_].next;
        const auto it = edges.find(token);
        at_ = it == edges.end() || nodes_[it->second].end ? inactive : it->second;
    }

    Id sample(std::span<const float> scores, gufo::sampling::SamplerState &sampler) {
        if (!active()) return sampler.Sample(scores);
        // Keep the original token ID tie order. Taking one target draw per
        // actual token preserves the sampler stream used by DFlash-2.
        const auto &edges = nodes_[at_].next;
        logits_.clear();
        for (const auto &[id, _] : edges) {
            if (std::size_t(id) >= scores.size()) throw std::invalid_argument("bad header token");
            logits_.push_back(scores[id]);
        }
        return std::next(edges.begin(), sampler.Sample(logits_))->first;
    }
};
} // namespace strata::muse
