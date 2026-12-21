#pragma once

#include "prefix.hpp"
#include "protocol.hpp"
#include "prompt_lookup.hpp"
#include "headers.hpp"
#include "draft_policy.hpp"
#include <optional>
#include <unordered_map>

namespace strata::muse {

struct Decoded {
    std::size_t count = 0, accepted = 0, offered = 0;
    std::size_t lookup_accepted = 0, lookup_offered = 0;
    const char *finish = "length";
};

class Decoder {
    mg::DraftCalibration greedy_{false}, sampled_{true};
    std::vector<float> adjusted_;

    // Target sampling is authoritative for every emitted token. The draft
    // policy can ignore penalties without changing results, only acceptance.
    std::int32_t sample(const Request &r, const Ids &history, std::span<const float> logits,
                        gufo::sampling::SamplerState &sampler, HeaderChoices &headers) {
        if (r.repeat == 1 && r.presence == 0 && r.frequency == 0) return headers.sample(logits, sampler);
        adjusted_.assign(logits.begin(), logits.end());
        std::unordered_map<std::int32_t, int> counts;
        const auto start = history.size() - std::min(history.size(), r.penalty_window);
        for (auto i = start; i < history.size(); ++i) ++counts[history[i]];
        for (auto [id, count] : counts) {
            float &v = adjusted_.at(id);
            v = (v < 0 ? v * r.repeat : v / r.repeat) - r.presence - count * r.frequency;
        }
        return headers.sample(adjusted_, sampler);
    }

public:
    Decoded run(mg::Engine &engine, mg::Session &s, const Request &r, Commands &commands, Ids &history,
                bool prompt_lookup = false) {
        auto cfg = r.sampling;
        if (!r.has_seed && cfg.temperature > 0) cfg.seed = std::random_device{}();
        gufo::sampling::SamplerState sampler(cfg);
        auto &calibration = cfg.temperature > 0 ? sampled_ : greedy_;
        mg::DraftBackoff backoff;
        std::optional<PromptLookup> lookup;
        if (prompt_lookup && r.draft && r.images.empty())
            lookup.emplace(cfg.temperature > 0, engine.has_drafter());
        Decoded stats;
        HeaderChoices headers(r.headers, history);
        auto emit = [&](std::int32_t token) {
            headers.advance(token);
            std::cout << "T " << token << '\n' << std::flush;
            ++stats.count;
            if (token == 200001 || token == 200008) {
                stats.finish = "eos";
                return false;
            }
            return stats.count < r.max_new;
        };
        std::optional<std::int32_t> pending;
        while (stats.count < r.max_new) {
            if (commands.cancelled()) { stats.finish = "stop"; break; }
            const auto anchor = pending ? *pending : sample(r, history, s.logits, sampler, headers);
            pending.reset();
            if (!emit(anchor)) break;
            const auto room = std::min<std::size_t>(mg::Engine::kMaxDrafts, r.max_new - stats.count);
            std::vector<std::int32_t> batch{anchor};
            mg::DraftChain chain;
            if (lookup && !headers.active()) {
                const auto copy = lookup->propose(history, anchor, room);
                if (!copy.empty()) batch.insert(batch.end(), copy.begin(), copy.end());
                stats.lookup_offered += copy.size();
            }
            const bool copying = batch.size() > 1;
            const bool drafting = !copying && r.draft && engine.has_drafter() && room && backoff.Draft();
            if (drafting) {
                const mg::Engine::DraftRequest request{&s, anchor};
                engine.Draft(std::span(&request, 1));
                const auto lattice = engine.Lattice(0);
                constexpr std::size_t k = mg::rocm::kCandidates;
                chain = mg::WalkLattice({lattice.candidates, room * k}, {lattice.scores, room * k * k},
                                        room, k, sampler);
                const auto width = mg::ChooseWidths(std::span(&chain, 1), calibration,
                                                    mg::Engine::kMaxVerifyRows).front();
                batch.insert(batch.end(), chain.tokens.begin(), chain.tokens.begin() + width);
            }
            stats.offered += batch.size() - 1;
            // Verify leaves the cursor still. Commit only the longest accepted
            // prefix. A mismatching target draw becomes the *next* anchor, so
            // neither the random stream nor the cache advances twice.
            mg::Engine::Sequence seq{&s, batch};
            engine.Verify(std::span(&seq, 1));
            // The verification buffer remains live until the next forward.
            // Read its rows directly, as in Gufo E19. Only the last committed
            // row is needed when resuming this prefix on the next step.
            bool done = false;
            history.push_back(anchor);
            std::size_t kept = 1;
            for (std::size_t i = 1; i < batch.size(); ++i) {
                const auto token = sample(r, history, engine.VerifiedLogits(i - 1), sampler, headers);
                const bool ok = token == batch[i];
                if (drafting) calibration.Observe(chain.confidence[i - 1], ok);
                if (!ok) { pending = token; break; }
                ++stats.accepted;
                if (copying) ++stats.lookup_accepted;
                // The terminal token is sent but has not entered the KV cache,
                // just like the last anchor in target-only decoding.
                if (!emit(token)) { done = true; break; }
                ++kept;
                history.push_back(token);
            }
            engine.Accept(s, kept - 1);
            s.position += static_cast<std::uint32_t>(kept - 1);
            if (done) return stats;
            if (drafting) backoff.Observe(kept, 1, batch.size());
        }
        return stats;
    }
};
} // namespace strata::muse
