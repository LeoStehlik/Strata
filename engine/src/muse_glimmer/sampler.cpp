#include <gufo/ext/sampling.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace gufo::sampling {
std::int32_t SamplerState::Sample(std::span<const float> logits) {
    // Match Strata's 64-candidate cap. Rank ties by token id, including
    // greedy inference. Reject a bad row before updating the cache.
    struct Pick { float logit; std::int32_t id; };
    const auto better = [](Pick a, Pick b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    };
    if (logits.empty()) throw std::runtime_error("no logits");
    const int k = options_.temperature <= 0 ? 1 : std::clamp(options_.top_k, 1, 64);
    std::array<Pick, 64> best;
    int n = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        Pick p{logits[i], static_cast<std::int32_t>(i)};
        if (!std::isfinite(p.logit)) throw std::runtime_error("nonfinite target logits");
        if (n < k) {
            best[n++] = p;
        } else {
            if (!better(p, best[0])) continue;
            std::pop_heap(best.begin(), best.begin() + n, better);
            best[n - 1] = p;
        }
        std::push_heap(best.begin(), best.begin() + n, better);
    }
    if (k == 1) return best[0].id;
    std::sort_heap(best.begin(), best.begin() + n, better);
    std::array<double, 64> prob;
    double sum = 0;
    for (int i = 0; i < n; ++i)
        sum += prob[i] = std::exp((best[i].logit - double(best[0].logit)) / options_.temperature);
    double kept = prob[0];
    int count = 1;
    while (count < n && kept < options_.top_p * sum && prob[count] >= options_.min_p)
        kept += prob[count++];
    double draw = Uniform() * kept;
    for (int i = 0; i + 1 < count; ++i) {
        if (draw < prob[i]) return best[i].id;
        draw -= prob[i];
    }
    return best[count - 1].id;
}
} // namespace gufo::sampling
