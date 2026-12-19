#pragma once
#include <cstdint>
#include <random>
#include <span>

namespace gufo::sampling {
struct SamplingConfig {
    float temperature = 0;
    float top_p = 1;
    float min_p = 0;
    int top_k = 64;
    std::uint64_t seed = 0;
};
// WalkLattice copies this state to predict future uniforms. Only target
// draws advance the real stream, including when a draft is rejected.
class SamplerState {
    SamplingConfig options_;
    std::mt19937_64 random_;
public:
    explicit SamplerState(SamplingConfig options) : options_(options), random_(options.seed) {}
    const SamplingConfig &config() const { return options_; }
    double Uniform() { return static_cast<double>(random_() >> 11) * 0x1.0p-53; }
    std::int32_t Sample(std::span<const float> logits);
};
} // namespace gufo::sampling
